"""plato-key-relations phase 3: is "one token, one layer" the bottleneck for name-type facts?

Phase 2 found that answers which are specific names (parents, CEOs, constellations) fail even when the
recipient's OWN key is transplanted. Two suspects:
  (1) the carrier's other subject tokens still say "carrier", outvoting the patched last token;
  (2) one layer is not enough: the last token's earlier layers still hold the carrier.
A literal token-by-token swap of the whole name is impossible across models (Llama and Qwen cut names
into different pieces), so phase 3 attacks both suspects separately:
  blank carrier : the subject is replaced by a meaningless placeholder ("Xyz"), so no competing name exists
  all layers    : the last subject token is patched at every layer from 0 to lb, each layer with its own
                  rotation (donor layer at the same relative depth)
Conditions per test fact X (depth lb from phase 2):
  R_self_all, R_tr_all          real carrier (as phase 2), all layers 0..lb
  B_base                        blank carrier, no patch (what the model guesses for "Xyz"; chance floor)
  B_self_1, B_tr_1, B_ctl_1     blank carrier, layer lb only
  B_self_all, B_tr_all, B_ctl_all  blank carrier, all layers 0..lb
  phase 2's R_self_1 / R_tr_1 / R_ctl_1 are read from phase2/ for the same facts.
Dark facts (donor knows, recipient doesn't, up to 600): B_tr_1, B_tr_all, B_ctl_all.
Identity: carrier's own keys put back at all layers 0..lb (must leave output unchanged).

usage: python phase3.py prep A B   |   python phase3.py score A B
"""
import csv, json, os, re, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
exp = os.path.dirname(here)
cmd, A, B = sys.argv[1], sys.argv[2], sys.argv[3]
tag = f"{A}_to_{B}"
OPEN, CLOSE = "⟦", "⟧"
PLACEHOLDER = "Xyz"

with open(os.path.join(exp, "facts.tsv"), encoding="utf-8") as f:
    facts = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
N = len(facts)
rel = np.array([r["relation"] for r in facts]); obj = np.array([r["object"] for r in facts])
rels = sorted(set(rel))
with open(os.path.join(exp, "texts_extract.txt"), encoding="utf-8") as f:
    marked = [l.rstrip("\n") for l in f if l.strip() and not l.startswith("#")]
assert len(marked) == N

def blank(i):
    m = marked[i]; a = m.index(OPEN) + len(OPEN); b = m.index(CLOSE)
    lead = " " if m[a:b].startswith(" ") else ""
    return m[:a] + lead + PLACEHOLDER + m[b:]

def known(t):
    k = np.zeros(N, bool)
    with open(os.path.join(exp, f"known_{t}.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            k[int(r["id"])] = r["correct"] == "1"
    return k
kA, kB = known(A), known(B)

# split: identical to analyze.py / phase2.py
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
rng3 = np.random.default_rng(3)

XA = np.load(os.path.join(exp, "acts", f"{A}_last.npy"), mmap_mode="r")
XB = np.load(os.path.join(exp, "acts", f"{B}_last.npy"), mmap_mode="r")
LA, LB = XA.shape[1], XB.shape[1]
depth = json.load(open(os.path.join(exp, "phase2", f"{tag}_depth.json")))["depth"]
lb = int(round(depth * (LB - 1)))
la_of = lambda l: int(round(l / (LB - 1) * (LA - 1)))
LAYERS = list(range(0, lb + 1))

def norm(s):
    s = s.lower().strip()
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[\s.,;:!\"']+$", "", s)
    return re.sub(r"\s+", " ", s)

def score(out, o):
    first = norm(out.split("\n")[0]); o = norm(o)
    if not first: return 0
    return int(first.startswith(o) or (len(first) >= 4 and o.startswith(first)))

if cmd == "prep":
    print(f"{tag}: depth {depth}, recipient layers 0..{lb}, fitting {len(LAYERS)} rotations")
    rots = {}
    for l in LAYERS:
        a = np.asarray(XA[train, la_of(l), :], np.float64); b = np.asarray(XB[train, l, :], np.float64)
        ma, mb = a.mean(0), b.mean(0)
        U, S, Vt = np.linalg.svd((a - ma).T @ (b - mb), full_matrices=False)
        rots[l] = (ma, mb, U @ Vt, S.sum() / ((a - ma) ** 2).sum())
        print(f"  layer {l} (donor {la_of(l)}) fitted", flush=True)
    def rot(i, l):
        ma, mb, R, s = rots[l]
        return (s * (np.asarray(XA[i, la_of(l), :], np.float64) - ma) @ R + mb).astype(np.float32)

    base = os.path.join(here, tag)
    fk = open(base + "_keys.f32", "wb"); nkeys = [0]
    def put(v):
        np.asarray(v, "<f4").tofile(fk); nkeys[0] += 1; return nkeys[0] - 1
    rows = []
    def job(jid, keyidx, text_of, cond, **m):
        layers = LAYERS if len(keyidx) > 1 else [lb]
        rows.append(dict(job_id=jid, layers=layers, keys=keyidx, text_of=text_of, cond=cond, **m))
    def self_keys(i): return [put(XB[i, l, :]) for l in LAYERS]
    def tr_keys(i): return [put(rot(i, l)) for l in LAYERS]
    def pick(pool, avoid, excl):
        c = [i for i in pool if obj[i] not in avoid and i not in excl]
        return int(rng3.choice(c)) if c else None

    for n_done, x in enumerate(test):
        pool = train[rel[train] == rel[x]]
        c = pick(pool, {obj[x]}, {x})
        if c is None: continue
        z = pick(pool, {obj[x], obj[c]}, {x, c})
        sk, tk = self_keys(x), tr_keys(x)
        job(f"x{x}_Rsa", sk, ("real", c), "R_self_all", x=int(x), carrier=c)
        job(f"x{x}_Rta", tk, ("real", c), "R_tr_all", x=int(x), carrier=c)
        job(f"x{x}_Bb", [-1], ("blank", int(x)), "B_base", x=int(x))
        job(f"x{x}_Bs1", [sk[-1]], ("blank", int(x)), "B_self_1", x=int(x))
        job(f"x{x}_Bt1", [tk[-1]], ("blank", int(x)), "B_tr_1", x=int(x))
        job(f"x{x}_Bsa", sk, ("blank", int(x)), "B_self_all", x=int(x))
        job(f"x{x}_Bta", tk, ("blank", int(x)), "B_tr_all", x=int(x))
        if z is not None:
            zk = tr_keys(z)
            job(f"x{x}_Bc1", [zk[-1]], ("blank", int(x)), "B_ctl_1", x=int(x), z=z)
            job(f"x{x}_Bca", zk, ("blank", int(x)), "B_ctl_all", x=int(x), z=z)
        if (n_done + 1) % 200 == 0: print(f"  {n_done+1}/{len(test)} test facts", flush=True)
    dark = rng3.permutation(np.where(kA & ~kB)[0])[:600]
    for x in dark:
        pool = train[rel[train] == rel[x]]
        z = pick(pool, {obj[x]}, {x})
        tk = tr_keys(x)
        job(f"k{x}_Bt1", [tk[-1]], ("blank", int(x)), "D_tr_1", x=int(x))
        job(f"k{x}_Bta", tk, ("blank", int(x)), "D_tr_all", x=int(x))
        if z is not None:
            job(f"k{x}_Bca", tr_keys(z), ("blank", int(x)), "D_ctl_all", x=int(x), z=z)
    for i, c in enumerate(rng3.choice(train, 50, replace=False)):
        job(f"id{i}b", [-1], ("real", int(c)), "identity_base")
        job(f"id{i}p", self_keys(c), ("real", int(c)), "identity_patch")
    fk.close()
    with open(base + "_jobs.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("job_id\tlayers\tkey_indices\ttext\n")
        for r in rows:
            kind, i = r["text_of"]
            text = marked[i] if kind == "real" else blank(i)
            if r["keys"] == [-1]:
                f.write(f"{r['job_id']}\t{lb}\t-1\t{text}\n")
            else:
                f.write(f"{r['job_id']}\t{','.join(map(str, r['layers']))}\t{','.join(map(str, r['keys']))}\t{text}\n")
    json.dump(rows, open(base + "_meta.json", "w"))
    print(f"{base}_jobs.tsv: {len(rows)} jobs, {nkeys[0]} keys ({nkeys[0]*XB.shape[2]*4/1e9:.2f} GB)")

elif cmd == "score":
    base = os.path.join(here, tag)
    meta = json.load(open(base + "_meta.json"))
    out = {}
    with open(base + "_out.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            out[r["job_id"]] = r["output"].replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")
    assert all(m["job_id"] in out for m in meta), "missing outputs"
    idp = [m["job_id"][:-1] for m in meta if m["cond"] == "identity_base"]
    same = sum(out[p + "b"].split("\n")[0].strip() == out[p + "p"].split("\n")[0].strip() for p in idp)
    S = {}
    for m in meta:
        if "x" in m:
            o = out[m["job_id"]]
            S.setdefault(m["cond"], {})[m["x"]] = (score(o, obj[m["x"]]), score(o, obj[m["z"]]) if "z" in m else 0)
    # phase 2, same facts
    p2m = json.load(open(os.path.join(exp, "phase2", f"{tag}_test_meta.json")))
    p2o = {}
    with open(os.path.join(exp, "phase2", f"{tag}_test_out.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            p2o[r["job_id"]] = r["output"].replace("\\n", "\n")
    for m in p2m:
        if m["cond"] in ("self", "transfer", "control") and "x" in m:
            S.setdefault({"self": "R_self_1", "transfer": "R_tr_1", "control": "R_ctl_1"}[m["cond"]], {})[m["x"]] = (score(p2o[m["job_id"]], obj[m["x"]]), 0)
    xs = sorted(S["B_base"])
    def rate(c, sub, i=0):
        v = [S[c][x][i] for x in sub if x in S.get(c, {})]
        return np.mean(v) if v else np.nan
    L = [f"# Phase 3: {A} -> {B}: blank carrier and all-layer patches\n",
         f"Depth {depth}: patch layers 0..{lb} of {B} (donor layers at the same relative depth). Placeholder subject: \"{PLACEHOLDER}\".",
         f"Identity check (carrier's own keys put back at all {lb+1} layers): {same}/{len(idp)} unchanged.\n",
         "| condition | says X's object |", "|---|---|"]
    names = [("R_self_1", "real carrier, own key, 1 layer (phase 2)"), ("R_tr_1", "real carrier, rotated key, 1 layer (phase 2)"),
             ("R_self_all", "real carrier, own key, all layers"), ("R_tr_all", "real carrier, rotated key, all layers"),
             ("B_base", "blank carrier, no patch (chance)"), ("B_self_1", "blank, own key, 1 layer"), ("B_tr_1", "blank, rotated key, 1 layer"),
             ("B_self_all", "blank, own key, all layers"), ("B_tr_all", "blank, rotated key, all layers"),
             ("B_ctl_1", "blank, unrelated rotated key, 1 layer"), ("B_ctl_all", "blank, unrelated rotated key, all layers")]
    for c, label in names:
        L.append(f"| {label} | {rate(c, xs):.1%} |")
    L.append(f"\nUnrelated key produced its own fact's answer: 1 layer {rate('B_ctl_1', xs, 1):.1%}, all layers {rate('B_ctl_all', xs, 1):.1%}.\n")
    cols = ["R_self_1", "R_tr_1", "R_self_all", "R_tr_all", "B_self_1", "B_tr_1", "B_self_all", "B_tr_all", "B_ctl_all"]
    L.append("| relation | n | " + " | ".join(cols) + " |"); L.append("|---" * (len(cols) + 2) + "|")
    for r in rels:
        sub = [x for x in xs if rel[x] == r]
        if len(sub) < 20: continue
        L.append(f"| {r} | {len(sub)} | " + " | ".join(f"{rate(c, sub):.0%}" for c in cols) + " |")
    cnt = {r: sum(1 for y in xs if rel[y] == r) for r in rels}
    small = [x for x in xs if cnt[rel[x]] < 20]
    if small:
        L.append(f"| (all low-n relations pooled) | {len(small)} | " + " | ".join(f"{rate(c, small):.0%}" for c in cols) + " |")
    dk = sorted(S.get("D_tr_1", {}))
    if dk:
        L.append(f"\nDark facts ({A} knows, {B} doesn't; n={len(dk)}), blank carrier: rotated key 1 layer {rate('D_tr_1', dk):.1%}, all layers {rate('D_tr_all', dk):.1%}, unrelated key all layers {rate('D_ctl_all', dk):.1%}.")
        L.append("| relation | n | 1 layer | all layers | control |"); L.append("|---|---|---|---|---|")
        for r in rels:
            sub = [x for x in dk if rel[x] == r]
            if len(sub) >= 10:
                L.append(f"| {r} | {len(sub)} | {rate('D_tr_1', sub):.0%} | {rate('D_tr_all', sub):.0%} | {rate('D_ctl_all', sub):.0%} |")
    p = os.path.join(exp, "results", f"{tag}_phase3.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print(f"\nwrote {p}")
else:
    sys.exit("unknown command")
