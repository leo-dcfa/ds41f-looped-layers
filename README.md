# Looped layers for DeepSeek V4.1 Flash: a measured negative result

Can a looped transformer at inference make DeepSeek V4.1 Flash better? The test was to run a block of
decoder layers twice per forward, with no retraining. The checkpoint was not trained for it, and the
answer was no: no measurable quality gain, and 29 % slower decode. **Not adopted.**

This repo keeps the patch, the arm config, the quality battery and every raw result so the measurement can
be repeated or extended.

## What was tested

- **Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017` at commit `1bae0e10…`. It has 40 layers.
- **Serving:** vLLM in the [spark-ds41f](https://github.com/christopherowen/spark-ds41f) kit by
  christopherowen (release 1120, image `spark-ds41f:1120`) on four GB10 nodes with TP4, with DSpark
  speculative decoding on. The patch changes that kit's file, which is Apache-2.0.
- **Change:** `SPARK_DS41F_LOOP_LAYERS=24:32:2`. Layers 24..31 run twice in every forward, so each
  forward makes 48 layer passes instead of 40. That is about 20 % more layer work.

## Results

Both arms used the same client, the same inputs, temperature 0 and seed 0, with 8 requests at a time. All
781 requests the server finished in each run were the battery's own.

| | Baseline | Loop 24:32:2 | Paired change |
| --- | --- | --- | --- |
| GSM8K test[0:250], thinking off | 246/250 (98.4 %) | 245/250 (98.0 %) | +1 / −2 |
| HumanEval+ base, high thinking | 159/164 | 162/164 | |
| HumanEval+ plus, high thinking | 154/164 | 156/164 | +5 / −3 |
| HumanEval+ answers at the 32,768-token cap | 5 | 1 | |
| Perplexity, HumanEval+ canonical programs | 1.7904 | 1.8167 | worse on 103/164 |
| Perplexity, GSM8K test[250:450] solutions | 3.1181 | 3.0674 | better on 133/200 |
| Tool-call probes | 3/3 | 3/3 | |
| DSpark draft acceptance | 78.5 % | 69.2 % | |
| HumanEval+ completion tokens | 302,798 | 261,483 | |
| Decode per stream, 8 streams | 43.9 tok/s | 31.2 tok/s | **−29 %** |

- **No quality change beyond noise.** On HumanEval+ the loop arm gained 5 tasks and lost 3, which is
  noise at 164 tasks, and part of the +2 comes from fewer answers hitting the token cap. GSM8K moved by
  one answer. Perplexity went the opposite way on the two corpora.
- **The loop changes the model's computation everywhere.** Only 5 of 250 GSM8K outputs and 10 of 164
  HumanEval+ outputs were identical to the baseline's. The model still works, but it is not better.
- **The cost is clear.** On top of the extra layer work, DSpark's drafter reads hidden states that the
  loop changes, so draft acceptance fell 9 points. Together they make decode 29 % slower.
- **Limit:** each arm ran once, with no repeat to measure run-to-run noise. Nothing measured comes close to
  paying for the slowdown.

[results/compare.txt](results/compare.txt) is the full output of `compare.py`. The raw per-item records
are in [results/](results/).

## The patch

[patch/looped-layers.diff](patch/looped-layers.diff) applies to the kit's
`vllm/models/deepseek_v4_1/nvidia/model.py` with `patch -p1`. The source file has sha256 `4abdac7b…`, and
the patched file has sha256 `c34371ea…`, which is the overlay that was measured.

- **Turning it on:** `SPARK_DS41F_LOOP_LAYERS=first:end:passes` sets the loop. Leave it unset for the
  image's original layer order.
- **How it works:** the forward walks an `(index, layer)` schedule that is computed once at load, instead
  of `islice(self.layers, ...)`. The layer carry (`x`, the residual and the hyper-connection mixes)
  describes itself, so jumping back to an earlier layer gives that layer valid inputs.
- **Caches:** a looped layer may own only its sliding-window cache. Each pass rewrites the same window
  slots, so the cache keeps the last pass's KV and needs no extra memory.
- **Refused at load:**
  - loops at or before the CED boundary (layer 20)
  - layers that own KV, index-K or a compressor
  - Engram layers (1 and 14)
  - any DSpark auxiliary layer (37..39) inside the loop

  That leaves layers 21..36 as the usable range.
- **Known perf leak:** the L2 prefetch of the loop's last layer fetches layer 32, not 24, on the jump back.

[patch/test_schedule.py](patch/test_schedule.py) checks the parser and the schedule, including every
refusal, against the DS4.1 layer layout. Run it on the patched file:

```sh
python3 patch/test_schedule.py path/to/patched/model.py
```

[arm/tp4-loop-24-32x2.json](arm/tp4-loop-24-32x2.json) is the kit overlay that served the loop arm. It
extends the kit's live `tp4-ring` profile, mounts the patched file over the image's copy and sets the
variable. Nothing is rebuilt. It expects the patched file at
`experiments/2026-12-03-looped-layers/overlay/vllm/vllm/models/deepseek_v4_1/nvidia/model.py` in the kit
checkout.

## The quality battery

The battery uses only the Python standard library.

- [quality/battery.py](quality/battery.py) runs four tests against an OpenAI-compatible server:
  - HumanEval+ v0.1.10, with the kit's instruction prefix, the lane's default high thinking and a cap
    of 32,768 tokens
  - GSM8K test[0:250], thinking off, with a `#### <number>` answer line
  - prompt log-likelihood of fixed text, using vLLM's `prompt_logprobs`
  - three tool-call probes

  It also records deltas of the server's counters. It never runs model-written code.
- [quality/grade.py](quality/grade.py) grades HumanEval+ on the base and plus inputs. It compares each
  answer's outputs with the canonical solution's outputs:
  - Floats match within the task's `atol`.
  - `find_zero` is checked by its residual.

  Run it in a container with no network, a read-only filesystem and no privileges. On the canonical
  solutions it scores 164/164 on both base and plus.
- [quality/compare.py](quality/compare.py) prints both arms and the paired wins and losses against the
  first one.

The data files are not included. Put them in one directory:

| File | sha256 | Source |
| --- | --- | --- |
| `HumanEvalPlus.jsonl.gz` | `272720b9…` | EvalPlus release v0.1.10 |
| `gsm8k-test.jsonl` | `3730d312…` | GSM8K main test split, 1,319 lines |

Then run, from the repo root:

```sh
python3 quality/battery.py --base http://HOST:PORT/v1 --model deepseek-v4.1-flash \
    --data DATA --out runs/ARM --workers 8
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
    --user 1001:1001 --memory 4g --cpus 2 --pids-limit 256 --tmpfs /tmp:size=256m \
    -v "$PWD/quality/grade.py:/data/grade.py:ro" \
    -v "$DATA/HumanEvalPlus.jsonl.gz:/data/HumanEvalPlus.jsonl.gz:ro" \
    -v "$PWD/runs/ARM/humaneval.jsonl:/in/responses.jsonl:ro" \
    --entrypoint python3 IMAGE_WITH_PYTHON /data/grade.py /data /in/responses.jsonl > runs/ARM/grade.jsonl
python3 quality/compare.py runs/BASELINE runs/ARM
```

## Licence

Apache-2.0, the same as the vLLM and kit code the patch applies to.
