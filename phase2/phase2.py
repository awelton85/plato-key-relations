"""plato-key-relations phase 2: put the rotated donor key INTO the recipient and see what it says.

Steps (run_phase2.ps1 calls them in order, per direction A -> B):
  python phase2.py prep-sweep A B   jobs to choose the patch depth on validation facts
  python phase2.py score-sweep A B  picks the depth (written to <A>_to_<B>_depth.json)
  python phase2.py prep-test A B    test jobs at that depth
  python phase2.py score-test A B   results/<A>_to_<B>_phase2.md
key-swap.exe runs the jobs in between.

Design (fixed before data; see ../NOTES.md "Phase 2"):
  For target fact X (relation r, object o_X), take a CARRIER prompt: a different fact C of the same relation
  with a different object, from the recipient's fit set (so the recipient knows C). Same 3-shot prefix.
  At the last subject token of C, at recipient layer lb, overwrite the residual stream with:
    base     : nothing (sanity: recipient should still answer o_C)
    self     : the recipient's own key for X (from X's own prompt)          -> the paper's self-swap analogue
    transfer : the donor's key for X, rotated + scaled into the recipient   -> the paper's transfer
    control  : the donor's rotated key for a third fact Z (o_Z != o_X, o_C) -> how often o_X comes out by chance
    identity : the recipient's own key for C put back into C's prompt       -> must reproduce base (checks the patching)
  Success = the greedy completion starts with o_X (same scorer as known_check.py).
  Dark facts: donor knows X, recipient does not (outside fit/val). transfer and control only.
"""
import csv, json, os, re, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
exp = os.path.dirname(here)
cmd, A, B = sys.argv[1], sys.argv[2], sys.argv[3]
tag = f"{A}_to_{B}"
DEPTHS = [0.15, 0.25, 0.35, 0.45, 0.55]
OPEN, CLOSE = "⟦", "⟧"

# ---------------------------------------------------------------- shared data (split identical to analyze.py)
with open(os.path.join(exp, "facts.tsv"), encoding="utf-8") as f:
    facts = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
N = len(facts)
rel = np.array([r["relation"] for r in facts]); obj = np.array([r["object"] for r in facts])
rels = sorted(set(rel))
with open(os.path.join(exp, "texts_extract.txt"), encoding="utf-8") as f:
    marked = [l.rstrip("\n") for l in f if l.strip() and not l.startswith("#")]
assert len(marked) == N

def known(t):
    k = np.zeros(N, bool)
    with open(os.path.join(exp, f"known_{t}.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            k[int(r["id"])] = r["correct"] == "1"
    return k
kA, kB = known(A), known(B)

rng = np.random.default_rng(0)
shared = np.where(kA & kB)[0]
train, val, test = [], [], []
for r in rels:
    idx = shared[rel[shared] == r]; idx = rng.permutation(idx)
    n_te = int(round(0.3 * len(idx))); n_va = int(round(0.15 * len(idx)))
    test += list(idx[:n_te]); val += list(idx[n_te:n_te + n_va]); train += list(idx[n_te + n_va:])
train, val, test = map(np.array, (train, val, test))
if len(train) > 5000:
    train = rng.choice(train, 5000, replace=False)
rng2 = np.random.default_rng(1)  # phase-2 choices use their own generator

XA = np.load(os.path.join(exp, "acts", f"{A}_last.npy"), mmap_mode="r")
XB = np.load(os.path.join(exp, "acts", f"{B}_last.npy"), mmap_mode="r")
LA, LB = XA.shape[1], XB.shape[1]

def layers_at(d):
    return int(round(d * (LA - 1))), int(round(d * (LB - 1)))

def fit(la, lb):
    a = np.asarray(XA[train, la, :], np.float64); b = np.asarray(XB[train, lb, :], np.float64)
    ma, mb = a.mean(0), b.mean(0)
    U, S, Vt = np.linalg.svd((a - ma).T @ (b - mb), full_matrices=False)
    R = U @ Vt; s = S.sum() / ((a - ma) ** 2).sum()
    return lambda x: (s * (np.asarray(x, np.float64) - ma) @ R + mb).astype(np.float32)

def norm(s):
    s = s.lower().strip()
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[\s.,;:!\"']+$", "", s)
    return re.sub(r"\s+", " ", s)

def score(out, o):
    first = norm(out.split("\n")[0]); o = norm(o)
    if not first: return 0
    return int(first.startswith(o) or (len(first) >= 4 and o.startswith(first)))

def pick(pool, avoid_objs, exclude):
    cand = [i for i in pool if obj[i] not in avoid_objs and i not in exclude]
    return int(rng2.choice(cand)) if cand else None

class Jobs:
    def __init__(self, name):
        self.name = name; self.rows = []; self.keys = []
    def key(self, v):
        self.keys.append(np.asarray(v, np.float32)); return len(self.keys) - 1
    def add(self, jid, layer, k, carrier, **meta):
        self.rows.append(dict(job_id=jid, layer=layer, key=k, carrier=int(carrier), **meta))
    def write(self):
        base = os.path.join(here, f"{tag}_{self.name}")
        with open(base + "_jobs.tsv", "w", encoding="utf-8", newline="\n") as f:
            f.write("job_id\tlayer\tkey_index\ttext\n")
            for r in self.rows:
                f.write(f"{r['job_id']}\t{r['layer']}\t{r['key']}\t{marked[r['carrier']]}\n")
        K = np.stack(self.keys) if self.keys else np.zeros((1, XB.shape[2]), np.float32)
        K.astype("<f4").tofile(base + "_keys.f32")
        with open(base + "_meta.json", "w") as f:
            json.dump(self.rows, f)
        print(f"{base}_jobs.tsv: {len(self.rows)} jobs, {len(self.keys)} keys")

def read_out(name):
    base = os.path.join(here, f"{tag}_{name}")
    meta = {r["job_id"]: r for r in json.load(open(base + "_meta.json"))}
    out = {}
    with open(base + "_out.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            out[r["job_id"]] = r["output"].replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")
    missing = set(meta) - set(out)
    if missing: sys.exit(f"{len(missing)} jobs have no output in {base}_out.tsv")
    return meta, out

def carrier_for(x):
    pool = train[rel[train] == rel[x]]
    return pick(pool, {obj[x]}, {x})

def identity_checks(J, lb, n, tagp):
    for i, c in enumerate(rng2.choice(train, n, replace=False)):
        J.add(f"{tagp}id{i}b", lb, -1, c, cond="identity_base")
        J.add(f"{tagp}id{i}p", lb, J.key(XB[c, lb, :]), c, cond="identity_patch")

def check_identity(meta, out):
    pairs = [(k[:-1]) for k in meta if meta[k]["cond"] == "identity_base"]
    same = sum(out[p + "b"].split("\n")[0].strip() == out[p + "p"].split("\n")[0].strip() for p in pairs)
    return same, len(pairs)

# ---------------------------------------------------------------- commands
if cmd == "prep-sweep":
    J = Jobs("sweep")
    vs = []
    for r in rels:
        v = val[rel[val] == r]
        vs += list(rng2.permutation(v)[: max(3, int(round(300 * len(v) / len(val))))])
    for d in DEPTHS:
        la, lb = layers_at(d); P = fit(la, lb)
        for x in vs:
            c = carrier_for(x)
            if c is None: continue
            J.add(f"d{d}_x{x}", lb, J.key(P(XA[x, la, :])), c, cond="transfer", depth=d, x=int(x))
        identity_checks(J, lb, 10, f"d{d}_")
    J.write()

elif cmd == "score-sweep":
    meta, out = read_out("sweep")
    same, n = check_identity(meta, out)
    print(f"identity check: {same}/{n} patched-with-own-key outputs equal the unpatched ones")
    if same < n * 0.9: sys.exit("IDENTITY CHECK FAILED: patching changes output even with the model's own vector. Stop and tell Claude.")
    res = {}
    for d in DEPTHS:
        js = [m for m in meta.values() if m.get("depth") == d and m["cond"] == "transfer"]
        res[d] = float(np.mean([score(out[m["job_id"]], obj[m["x"]]) for m in js]))
        print(f"  depth {d:.2f} (recipient layer {layers_at(d)[1]}): transfer success {res[d]:.1%} on {len(js)} val facts")
    best = max(res, key=res.get)
    json.dump({"depth": best, "sweep": res, "identity": [same, n]}, open(os.path.join(here, f"{tag}_depth.json"), "w"))
    print(f"chosen depth {best}")

elif cmd == "prep-test":
    d = json.load(open(os.path.join(here, f"{tag}_depth.json")))["depth"]
    la, lb = layers_at(d); P = fit(la, lb)
    J = Jobs("test")
    for x in test:
        c = carrier_for(x)
        if c is None: continue
        z = pick(train[rel[train] == rel[x]], {obj[x], obj[c]}, {x, c})
        J.add(f"x{x}_base", lb, -1, c, cond="base", x=int(x))
        J.add(f"x{x}_self", lb, J.key(XB[x, lb, :]), c, cond="self", x=int(x))
        J.add(f"x{x}_tr", lb, J.key(P(XA[x, la, :])), c, cond="transfer", x=int(x))
        if z is not None:
            J.add(f"x{x}_ctl", lb, J.key(P(XA[z, la, :])), c, cond="control", x=int(x), z=z)
    dark = np.where(kA & ~kB)[0]
    dark = rng2.permutation(dark)[:600]
    for x in dark:
        c = carrier_for(x)
        if c is None: continue
        z = pick(train[rel[train] == rel[x]], {obj[x], obj[c]}, {x, c})
        J.add(f"k{x}_tr", lb, J.key(P(XA[x, la, :])), c, cond="dark_transfer", x=int(x))
        if z is not None:
            J.add(f"k{x}_ctl", lb, J.key(P(XA[z, la, :])), c, cond="dark_control", x=int(x), z=z)
    identity_checks(J, lb, 50, "t_")
    J.write()

elif cmd == "score-test":
    info = json.load(open(os.path.join(here, f"{tag}_depth.json")))
    d = info["depth"]; la, lb = layers_at(d)
    meta, out = read_out("test")
    same, n = check_identity(meta, out)
    S = {}
    for m in meta.values():
        if "x" not in m: continue
        o = out[m["job_id"]]
        S.setdefault(m["cond"], {})[m["x"]] = (score(o, obj[m["x"]]), score(o, obj[m["carrier"]]),
                                              score(o, obj[m["z"]]) if "z" in m else 0)
    L = []
    L.append(f"# Phase 2: {A} -> {B} (rotated donor key patched into the recipient)\n")
    L.append(f"Depth {d} (donor layer {la}, recipient layer {lb}), chosen on validation: " +
             ", ".join(f"{k} {v:.1%}" for k, v in info["sweep"].items()))
    L.append(f"Identity check (own key put back): {same}/{n} outputs unchanged; sweep {info['identity'][0]}/{info['identity'][1]}.\n")
    def rate(c, xs, i=0):
        v = [S[c][x][i] for x in xs if x in S.get(c, {})]
        return (np.mean(v), len(v)) if v else (np.nan, 0)
    xs_all = sorted(S["base"])
    L.append("| condition | says X's object | keeps carrier's object | n |"); L.append("|---|---|---|---|")
    for c in ("base", "self", "transfer", "control"):
        L.append(f"| {c} | {rate(c, xs_all)[0]:.1%} | {rate(c, xs_all, 1)[0]:.1%} | {rate(c, xs_all)[1]} |")
    sf, tr, ct = rate("self", xs_all)[0], rate("transfer", xs_all)[0], rate("control", xs_all)[0]
    L.append(f"\ntransfer/self = {tr/sf:.2f} (paper, median over 20 pairs: 41% / 55% = 0.75). Control (chance floor) {ct:.1%}.")
    L.append(f"Control facts' own objects came out {rate('control', xs_all, 2)[0]:.1%} of the time (the rotated key carried Z's answer instead).\n")
    L.append("| relation | n | self | transfer | control | transfer/self | (transfer-control)/(self-control) |"); L.append("|---|---|---|---|---|---|---|")
    rows = []
    for r in rels:
        xs = [x for x in xs_all if rel[x] == r]
        if not xs: continue
        s_, t_, c_ = rate("self", xs)[0], rate("transfer", xs)[0], rate("control", xs)[0]
        adj = (t_ - c_) / (s_ - c_) if s_ - c_ > 0.05 else np.nan
        rows.append((r, len(xs), s_, t_, c_, t_ / s_ if s_ > 0 else np.nan, adj))
    for r, nx, s_, t_, c_, ratio, adj in sorted(rows, key=lambda x: -np.nan_to_num(x[5], nan=-1)):
        f = lambda v: "" if np.isnan(v) else f"{v:.2f}"
        L.append(f"| {r}{' (low n)' if nx < 20 else ''} | {nx} | {s_:.1%} | {t_:.1%} | {c_:.1%} | {f(ratio)} | {f(adj)} |")
    with open(os.path.join(here, f"{tag}_rows.tsv"), "w") as fo:
        fo.write("relation\tn\tself\ttransfer\tcontrol\tratio\tadjusted\n")
        for row in rows: fo.write("\t".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + "\n")
    dk = sorted(S.get("dark_transfer", {}))
    if dk:
        dt, dc = rate("dark_transfer", dk)[0], rate("dark_control", dk)[0]
        L.append(f"\nDark facts ({A} knows, {B} does not; n={len(dk)}): {B} says the right object with the rotated {A} key {dt:.1%}, control {dc:.1%}.")
        L.append("(Paper: rotated donor keys recovered 18% of a recipient's dark memories, no control above 1.1%.)")
        L.append("| relation | n | dark transfer | dark control |"); L.append("|---|---|---|---|")
        for r in rels:
            xs = [x for x in dk if rel[x] == r]
            if len(xs) >= 10:
                L.append(f"| {r} | {len(xs)} | {rate('dark_transfer', xs)[0]:.1%} | {rate('dark_control', xs)[0]:.1%} |")
    os.makedirs(os.path.join(exp, "results"), exist_ok=True)
    p = os.path.join(exp, "results", f"{tag}_phase2.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print(f"\nwrote {p}")
else:
    sys.exit("unknown command")
