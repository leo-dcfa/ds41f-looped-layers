import ast, sys, types, logging
src = open(sys.argv[1]).read()
tree = ast.parse(src)
keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ("parse_loop_layers", "loop_schedule")) or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "LOOP_ENV")]
mod = ast.Module(body=keep, type_ignores=[])
ns = {"nn": types.SimpleNamespace(Module=object), "logger": logging.getLogger("t")}
exec(compile(mod, "x", "exec"), ns)
parse, sched = ns["parse_loop_layers"], ns["loop_schedule"]
# DS4.1 layout: kv sources 2,8,14,20; index sources 2,8,14,20,24,28,32,36; engram 1,14
kv = {2, 8, 14, 20}; idx = {2, 8, 14, 20, 24, 28, 32, 36}; eng = {1, 14}
def L(i):
    attn = types.SimpleNamespace(is_kv_source=i in kv, compressor=object() if i in kv else None,
        indexer=types.SimpleNamespace(owns_k=i in kv) if i in idx else None)
    return types.SimpleNamespace(attn=attn, engram=object() if i in eng else None)
layers = [L(i) for i in range(40)]
assert parse("") is None and parse("  ") is None
assert parse("24:32:2") == (24, 32, 2)
for bad in ("24:32", "a:b:c", "32:24:2", "24:32:0", "24:32:-1"):
    try: parse(bad); raise SystemExit(f"accepted {bad}")
    except ValueError: pass
order = [i for i, _ in sched(layers, 0, 40, None, 20)]
assert order == list(range(40))
assert [i for i, _ in sched(layers, 0, 40, (24, 32, 1), 20)] == list(range(40))
o = [i for i, _ in sched(layers, 0, 40, (24, 32, 2), 20)]
assert o == list(range(24)) + list(range(24, 32)) * 2 + list(range(32, 40)) and len(o) == 48
assert all(l is layers[i] for i, l in sched(layers, 0, 40, (24, 32, 3), 20))
for bad in ((20, 24, 2), (18, 24, 2), (14, 16, 2), (30, 41, 2)):
    try: sched(layers, 0, 40, bad, 20); raise SystemExit(f"accepted {bad}")
    except ValueError as e: print("refused", bad, "-", e)
print("schedule tests pass")
