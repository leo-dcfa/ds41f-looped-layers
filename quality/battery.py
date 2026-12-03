#!/usr/bin/env python3
"""Quality battery for one serving arm of DS4.1 Flash (stdlib only).

Runs against a live OpenAI-compatible server and writes raw records to OUT:
  humaneval.jsonl   164 HumanEval+ tasks, high thinking (the lane's default), temp 0, seed 0
  gsm8k.jsonl       GSM8K test[0:250], thinking off, temp 0, seed 0
  ppl.jsonl         prompt log-likelihood of fixed text: GSM8K test[250:450] solutions and the
                    HumanEval+ canonical programs
  tools.jsonl       three tool-call probes
  metrics.json      server counter deltas (finished requests, spec-decode drafts and accepts)
Grading of the programs is a separate sandboxed step (grade.py); nothing here runs model code.
"""
import argparse
import concurrent.futures as cf
import gzip
import json
import re
import time
import urllib.request
from pathlib import Path

HE_PREFIX = (
    "Please provide a self-contained Python script that solves the following problem "
    "in a markdown code block:"
)
GSM_SUFFIX = (
    "\n\nSolve the problem step by step. End with a final line of the form "
    "'#### <number>' giving only the numeric answer."
)
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather forecast for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "array", "items": {"type": "integer"},
                         "description": "Day offsets from today, 0 = today."},
            },
            "required": ["city", "days"],
        },
    },
}]
TOOL_PROMPTS = [
    ("brisbane", "What's the weather in Brisbane today and tomorrow?", "Brisbane"),
    ("oslo", "Will I need an umbrella in Oslo the day after tomorrow?", "Oslo"),
    ("lima", "Give me the forecast for Lima for the next three days.", "Lima"),
]


def post(base, path, body, timeout):
    req = urllib.request.Request(
        base + path, json.dumps(body).encode(), {"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def metrics(base):
    text = urllib.request.urlopen(base.removesuffix("/v1") + "/metrics", timeout=30).read().decode()
    out = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"^(vllm:(?:request_success_total|generation_tokens_total|prompt_tokens_total"
                     r"|spec_decode_num_drafts_total|spec_decode_num_draft_tokens_total"
                     r"|spec_decode_num_accepted_tokens_total))(\{[^}]*\})? ([0-9.e+-]+)$", line)
        if m:
            key = m.group(1) + (m.group(2) or "")
            out[key] = out.get(key, 0.0) + float(m.group(3))
    return out


def chat(base, model, messages, timeout, **extra):
    body = {"model": model, "messages": messages, "temperature": 0, "seed": 0, **extra}
    t0 = time.monotonic()
    try:
        r = post(base, "/chat/completions", body, timeout)
    except Exception as exc:  # recorded, scored as a failure
        return {"error": repr(exc), "seconds": time.monotonic() - t0}
    c = r["choices"][0]
    msg = c["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning_chars": len(msg.get("reasoning_content") or msg.get("reasoning") or ""),
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": c.get("finish_reason"),
        "usage": r.get("usage", {}),
        "seconds": time.monotonic() - t0,
    }


def run_pool(fn, items, workers):
    with cf.ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="humaneval,gsm8k,ppl,tools")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(","))
    he = [json.loads(l) for l in gzip.open(args.data / "HumanEvalPlus.jsonl.gz", "rt")]
    gsm = [json.loads(l) for l in open(args.data / "gsm8k-test.jsonl")]
    before = metrics(args.base)
    t_start = time.time()

    def write(name, rows):
        with open(args.out / name, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    if "tools" in only:
        def tool(p):
            key, text, city = p
            r = chat(args.base, args.model, [{"role": "user", "content": text}], 600,
                     tools=TOOLS, max_tokens=4096)
            ok = False
            for call in r.get("tool_calls", []):
                try:
                    a = json.loads(call["function"]["arguments"])
                    ok = (call["function"]["name"] == "get_weather"
                          and city.lower() in a.get("city", "").lower()
                          and isinstance(a.get("days"), list))
                except Exception:
                    pass
            return {"id": key, "ok": ok, **r}
        write("tools.jsonl", run_pool(tool, TOOL_PROMPTS, 3))
        print("tools done", flush=True)

    if "gsm8k" in only:
        def g(i):
            q = gsm[i]
            r = chat(args.base, args.model, [{"role": "user", "content": q["question"] + GSM_SUFFIX}],
                     900, max_tokens=4096, chat_template_kwargs={"thinking": False})
            return {"id": i, "gold": q["answer"].split("####")[-1].strip().replace(",", ""), **r}
        write("gsm8k.jsonl", run_pool(g, range(250), args.workers))
        print("gsm8k done", flush=True)

    if "ppl" in only:
        docs = [("gsm8k", i, gsm[i]["question"] + "\n" + gsm[i]["answer"]) for i in range(250, 450)]
        docs += [("code", t["task_id"], t["prompt"] + t["canonical_solution"]) for t in he]

        def p(doc):
            kind, key, text = doc
            r = post(args.base, "/completions", {"model": args.model, "prompt": text, "max_tokens": 1,
                                                 "temperature": 0, "prompt_logprobs": 0}, 600)
            lps = [next(iter(d.values()))["logprob"] for d in r["choices"][0]["prompt_logprobs"][1:]]
            return {"kind": kind, "id": key, "tokens": len(lps), "nll": -sum(lps)}
        write("ppl.jsonl", run_pool(p, docs, args.workers))
        print("ppl done", flush=True)

    if "humaneval" in only:
        def h(t):
            text = f"{HE_PREFIX}\n```\n{t['prompt'].strip()}\n```"
            r = chat(args.base, args.model, [{"role": "user", "content": text}], 1800,
                     max_tokens=32768)
            return {"id": t["task_id"], **r}
        write("humaneval.jsonl", run_pool(h, he, args.workers))
        print("humaneval done", flush=True)

    after = metrics(args.base)
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in set(before) | set(after)}
    json.dump({"started": t_start, "seconds": time.time() - t_start, "delta": delta},
              open(args.out / "metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
