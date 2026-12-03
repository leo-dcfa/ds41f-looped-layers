#!/usr/bin/env python3
"""Compare quality-battery runs: compare.py RUN_DIR [RUN_DIR ...] (the first is the reference).

Per run: GSM8K accuracy, HumanEval+ base/plus pass, perplexity per corpus, tool probes, DSpark
acceptance, tokens. Against the reference: paired wins/losses and identical final answers.
"""
import json
import math
import re
import sys
from pathlib import Path

NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def rows(path):
    return {r["id"]: r for r in map(json.loads, open(path))} if path.exists() else {}


def gsm_answer(content):
    tail = content.split("####")[-1] if "####" in content else content
    nums = NUM.findall(tail.replace("$", ""))
    if not nums:
        return None
    v = nums[-1 if "####" not in content else 0].replace(",", "").rstrip(".")
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return None


def load(run):
    run = Path(run)
    gsm = rows(run / "gsm8k.jsonl")
    gsm_ok = {k: gsm_answer(r.get("content", "")) == str(int(float(r["gold"]))) for k, r in gsm.items()}
    grade = rows(run / "grade.jsonl")
    ppl = {}
    for r in map(json.loads, open(run / "ppl.jsonl")):
        ppl.setdefault(r["kind"], {})[r["id"]] = (r["nll"], r["tokens"])
    tools = rows(run / "tools.jsonl")
    he = rows(run / "humaneval.jsonl")
    m = json.load(open(run / "metrics.json"))["delta"]
    drafts = sum(v for k, v in m.items() if k.startswith("vllm:spec_decode_num_draft_tokens_total"))
    acc = sum(v for k, v in m.items() if k.startswith("vllm:spec_decode_num_accepted_tokens_total"))
    return dict(name=run.name, gsm=gsm, gsm_ok=gsm_ok, grade=grade, ppl=ppl, tools=tools, he=he,
                acceptance=acc / drafts if drafts else float("nan"),
                finished=sum(v for k, v in m.items() if k.startswith("vllm:request_success_total")))


def tok_s(recs):
    toks = sum(r.get("usage", {}).get("completion_tokens", 0) for r in recs.values())
    secs = sum(r.get("seconds", 0) for r in recs.values())
    return toks / secs if secs else float("nan"), toks


def main():
    runs = [load(r) for r in sys.argv[1:]]
    ref = runs[0]
    for r in runs:
        print(f"== {r['name']}")
        n = len(r["gsm_ok"])
        print(f"  GSM8K (thinking off)  {sum(r['gsm_ok'].values())}/{n}"
              f"  = {100 * sum(r['gsm_ok'].values()) / max(n, 1):.1f}%")
        if r["grade"]:
            g = r["grade"].values()
            print(f"  HumanEval+ (high)     base {sum(x['base'] for x in g)}/{len(g)}"
                  f"  plus {sum(x['plus'] for x in g)}/{len(g)}"
                  f"  truncated {sum(1 for x in r['he'].values() if x.get('finish_reason') == 'length')}"
                  f"  errors {sum(1 for x in r['he'].values() if x.get('error'))}")
        for kind, d in sorted(r["ppl"].items()):
            nll, tokens = sum(v[0] for v in d.values()), sum(v[1] for v in d.values())
            print(f"  perplexity {kind:6}     {math.exp(nll / tokens):.4f}  ({tokens} tokens, {len(d)} docs)")
        print(f"  tool probes           {sum(t['ok'] for t in r['tools'].values())}/{len(r['tools'])}")
        print(f"  DSpark acceptance     {100 * r['acceptance']:.1f}% of draft tokens")
        rate, toks = tok_s(r["he"])
        reason = sum(x.get("usage", {}).get("completion_tokens_details", {}).get("reasoning_tokens") or 0
                     for x in r["he"].values())
        print(f"  HumanEval+ tokens     {toks} completion ({reason} reasoning),"
              f" {rate:.1f} tok/s per stream at c8")
        print(f"  finished requests     {r['finished']:.0f} (expect {3 + 250 + 364 + 164} from the battery)")
        if r is ref:
            continue
        w = sum(1 for k in r["gsm_ok"] if r["gsm_ok"][k] and not ref["gsm_ok"].get(k))
        l = sum(1 for k in r["gsm_ok"] if ref["gsm_ok"].get(k) and not r["gsm_ok"][k])
        same = sum(1 for k in r["gsm"] if r["gsm"][k].get("content") == ref["gsm"].get(k, {}).get("content"))
        print(f"  vs {ref['name']}: GSM8K +{w} / -{l} answers, {same}/{len(r['gsm'])} identical outputs")
        if r["grade"] and ref["grade"]:
            w = sum(1 for k in r["grade"] if r["grade"][k]["plus"] and not ref["grade"][k]["plus"])
            l = sum(1 for k in r["grade"] if ref["grade"][k]["plus"] and not r["grade"][k]["plus"])
            same = sum(1 for k in r["he"] if r["he"][k].get("content") == ref["he"].get(k, {}).get("content"))
            print(f"  vs {ref['name']}: HumanEval+ plus +{w} / -{l}, {same}/{len(r['he'])} identical outputs")
        for kind, d in sorted(r["ppl"].items()):
            diffs = [(d[k][0] - ref["ppl"][kind][k][0]) / d[k][1] for k in d if k in ref["ppl"][kind]]
            worse = sum(1 for x in diffs if x > 0)
            print(f"  vs {ref['name']}: {kind} NLL/token {sum(diffs) / len(diffs):+.4f} mean,"
                  f" worse on {worse}/{len(diffs)} docs")


if __name__ == "__main__":
    main()
