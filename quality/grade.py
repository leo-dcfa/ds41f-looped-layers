#!/usr/bin/env python3
"""Grade HumanEval+ responses: base and plus inputs, outputs compared with the canonical
solution's (EvalPlus semantics: exact, floats within atol (default 1e-6) + 1e-7 relative,
find_zero by its residual). Meant to run inside a no-network, read-only, unprivileged container;
each task runs in its own child process with a time limit.

usage: grade.py DATA_DIR RESPONSES.jsonl > grade.jsonl
"""
import copy
import gzip
import json
import math
import re
import signal
import subprocess
import sys

FENCE = re.compile(r"```[ \t]*(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)


def extract(content: str, entry: str) -> str:
    blocks = FENCE.findall(content)
    with_entry = [b for b in blocks if f"def {entry}" in b]
    if with_entry:
        return with_entry[-1]
    if blocks:
        return blocks[0]
    return content


def close(out, exp, atol):
    if isinstance(exp, float) or isinstance(out, float):
        try:
            return math.isclose(out, exp, rel_tol=1e-7, abs_tol=atol) or out == exp
        except TypeError:
            return False
    if isinstance(exp, (list, tuple)) and isinstance(out, (list, tuple)):
        return len(out) == len(exp) and all(close(o, e, atol) for o, e in zip(out, exp))
    return out == exp


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


def one(task, code):
    """Run in a child: returns {base: [passed, n], plus: [passed, n], error}."""
    signal.signal(signal.SIGALRM, _alarm)
    entry = task["entry_point"]
    ref_ns, cand_ns = {}, {}
    exec(task["prompt"] + task["canonical_solution"], ref_ns)
    res = {"base": [0, len(task["base_input"])], "plus": [0, len(task["plus_input"])], "error": None}
    try:
        signal.alarm(10)
        exec(code, cand_ns)
        signal.alarm(0)
        cand = cand_ns[entry]
    except BaseException as exc:
        res["error"] = f"load: {type(exc).__name__}"
        return res
    ref = ref_ns[entry]
    atol = task.get("atol") or 1e-6
    for split in ("base", "plus"):
        for inp in task[f"{split}_input"]:
            try:
                exp = ref(*copy.deepcopy(inp))
                signal.alarm(5)
                out = cand(*copy.deepcopy(inp))
                signal.alarm(0)
            except BaseException as exc:
                signal.alarm(0)
                res["error"] = res["error"] or f"{split}: {type(exc).__name__}"
                break
            if entry == "find_zero":
                # A root by residual, or the canonical solution's own root.
                ok = isinstance(out, (int, float)) and (
                    abs(ref_ns["poly"](inp[0], out)) <= atol or close(out, exp, atol)
                )
            else:
                ok = close(out, exp, atol)
            if not ok:
                res["error"] = res["error"] or f"{split}: wrong"
                break
            res[split][0] += 1
    return res


def main():
    if sys.argv[1] == "--one":
        task = json.loads(sys.stdin.readline())
        code = json.loads(sys.stdin.readline())
        print(json.dumps(one(task, code)))
        return
    data, responses = sys.argv[1], sys.argv[2]
    tasks = {t["task_id"]: t for t in map(json.loads, gzip.open(f"{data}/HumanEvalPlus.jsonl.gz", "rt"))}
    for line in open(responses):
        r = json.loads(line)
        task = tasks[r["id"]]
        row = {"id": r["id"], "finish_reason": r.get("finish_reason")}
        if r.get("error") or not r.get("content"):
            row.update(base=False, plus=False, error="no answer")
        else:
            code = extract(r["content"], task["entry_point"])
            try:
                p = subprocess.run([sys.executable, __file__, "--one"], capture_output=True, text=True,
                                   timeout=300, input=json.dumps(task) + "\n" + json.dumps(code) + "\n")
                res = json.loads(p.stdout.strip().splitlines()[-1])
            except Exception as exc:
                res = {"base": [0, 1], "plus": [0, 1], "error": f"grader: {type(exc).__name__}"}
            row.update(base=res["base"][0] == res["base"][1],
                       plus=res["base"][0] == res["base"][1] and res["plus"][0] == res["plus"][1],
                       error=res["error"])
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
