"""plato-key-relations phase 5: is the rotation data-starved? Grow the fit set and watch name answers.

Phase 4: halving the fit set (3,158 -> 1,519 random facts) cut name-answer transfer from 21% to 7% while
category answers barely moved. Reading (c): 3,158 pairs in 4,096 dimensions under-determine the rotation;
coarse directions are pinned down, the fine ones a specific name needs are not.
Phase 1 showed matching works whether or not either model knows the fact, so ANY fact can be a fitting pair.

Fit pool: every fact that is not evaluated here AND whose subject string does not appear in any evaluated
fact (so no person/company leaks in through another relation). Nested random subsets of the pool, sizes
1000, 2000, 3158, 5000 and the whole pool. Each size: one rotation + scale per layer 0..lb.
Evaluation: phase 4's facts (test + validation in the 7 target relations, both models know) and dark facts
(donor knows, recipient doesn't) in those relations. Blank "Xyz" carrier, last subject token patched at
layers 0..lb. self (recipient's own key) once; rotated donor key once per fit size.

usage: python phase5.py prep A B   |   python phase5.py score A B
"""
import csv, json, math, os, re, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
exp = os.path.dirname(here)
cmd, A, B = sys.argv[1], sys.argv[2], sys.argv[3]
tag = f"{A}_to_{B}"
OPEN, CLOSE = "⟦", "⟧"
PLACEHOLDER = "Xyz"
TARGETS = ["person_father", "person_mother", "company_ceo",
           "person_occupation", "person_native_language", "person_plays_instrument", "company_hq"]
NAME_ANSWERS = {"person_father", "person_mother", "company_ceo"}
kind_of = lambda r: "person" if r.startswith("person_") else "company" if r.startswith("company_") else None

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
    return m[:a] + (" " if m[a:b].startswith(" ") else "") + PLACEHOLDER + m[b:]

def known(t):
    k = np.zeros(N, bool)
    with open(os.path.join(exp, f"known_{t}.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            k[int(r["id"])] = r["correct"] == "1"
    return k
kA, kB = known(A), known(B)

rng = np.random.default_rng(0)            # split identical to analyze.py / phase2 / phase3
shared = np.where(kA & kB)[0]
train, val, test = [], [], []
for r in rels:
    idx = shared[rel[shared] == r]; idx = rng.permutation(idx)
    n_te = int(round(0.3 * len(idx))); n_va = int(round(0.15 * len(idx)))
    test += list(idx[:n_te]); val += list(idx[n_te:n_te + n_va]); train += list(idx[n_te + n_va:])
train, val, test = map(np.array, (train, val, test))
if len(train) > 5000:
    train = rng.choice(train, 5000, replace=False)
rng4 = np.random.default_rng(4)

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


SIZES = [1000, 2000, 3158, 5000, None]   # None = whole pool

def pools():
    evald = set(int(i) for i in np.concatenate([test, val]) if rel[i] in TARGETS)
    evald |= set(int(i) for i in np.where(kA & ~kB)[0] if rel[i] in TARGETS)
    subj = set(facts[i]["subject"] for i in evald)
    pool = np.array([i for i in range(N) if i not in evald and facts[i]["subject"] not in subj])
    pool = rng4.permutation(pool)
    return sorted(evald), pool

if cmd == "prep":
    evald, pool = pools()
    sizes = [s if s else len(pool) for s in SIZES]
    sizes = [s for s in sizes if s <= len(pool)]
    print(f"{tag}: pool {len(pool)} facts (known by both {int((kA & kB)[pool].sum())}, neither {int((~kA & ~kB)[pool].sum())}); sizes {sizes}")
    rots = {}
    for s in sizes:
        idx = pool[:s]
        for l in LAYERS:
            a = np.asarray(XA[idx, la_of(l), :], np.float64); b = np.asarray(XB[idx, l, :], np.float64)
            ma, mb = a.mean(0), b.mean(0)
            U, S, Vt = np.linalg.svd((a - ma).T @ (b - mb), full_matrices=False)
            rots[(s, l)] = (ma, mb, U @ Vt, S.sum() / ((a - ma) ** 2).sum())
        print(f"  size {s}: {len(LAYERS)} layers fitted", flush=True)
    def rot(s, i, l):
        ma, mb, R, sc = rots[(s, l)]
        return (sc * (np.asarray(XA[i, la_of(l), :], np.float64) - ma) @ R + mb).astype(np.float32)
    base = os.path.join(here, tag)
    fk = open(base + "_keys.f32", "wb"); nk = [0]
    def put(v):
        np.asarray(v, "<f4").tofile(fk); nk[0] += 1; return nk[0] - 1
    rows = []
    shared_x = [i for i in np.concatenate([test, val]) if rel[i] in TARGETS]
    dark_x = [i for i in np.where(kA & ~kB)[0] if rel[i] in TARGETS]
    for group, xs in (("shared", shared_x), ("dark", dark_x)):
        for x in xs:
            if group == "shared":
                rows.append(dict(job_id=f"{group}_x{x}_self", keys=[put(XB[x, l, :]) for l in LAYERS], text=blank(x), cond="self", group=group, x=int(x)))
            for s in sizes:
                rows.append(dict(job_id=f"{group}_x{x}_n{s}", keys=[put(rot(s, x, l)) for l in LAYERS], text=blank(x), cond=f"n{s}", group=group, x=int(x)))
    for i, c in enumerate(rng4.choice(pool, 30, replace=False)):
        rows.append(dict(job_id=f"id{i}b", keys=[-1], text=marked[c], cond="identity_base", group="id"))
        rows.append(dict(job_id=f"id{i}p", keys=[put(XB[c, l, :]) for l in LAYERS], text=marked[c], cond="identity_patch", group="id"))
    fk.close()
    with open(base + "_jobs.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("job_id\tlayers\tkey_indices\ttext\n")
        for r in rows:
            if r["keys"] == [-1]:
                f.write(f"{r['job_id']}\t{lb}\t-1\t{r['text']}\n")
            else:
                f.write(f"{r['job_id']}\t{','.join(map(str, LAYERS))}\t{','.join(map(str, r['keys']))}\t{r['text']}\n")
    json.dump([{k: v for k, v in r.items() if k not in ("keys", "text")} for r in rows], open(base + "_meta.json", "w"))
    json.dump({"sizes": sizes, "pool": len(pool)}, open(base + "_sizes.json", "w"))
    print(f"{base}_jobs.tsv: {len(rows)} jobs, {nk[0]} keys ({nk[0]*XB.shape[2]*4/1e9:.2f} GB)")

elif cmd == "score":
    base = os.path.join(here, tag)
    meta = json.load(open(base + "_meta.json")); info = json.load(open(base + "_sizes.json")); sizes = info["sizes"]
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
            S.setdefault((m["group"], m["cond"]), {})[m["x"]] = score(out[m["job_id"]], obj[m["x"]])
    def ci(k, n):
        if n == 0: return (np.nan, np.nan)
        p = k / n; z = 1.96; d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return (c - h, c + h)
    def rate(group, cond, xs):
        v = [S[(group, cond)][x] for x in xs if x in S.get((group, cond), {})]
        return (np.mean(v), len(v), *ci(sum(v), len(v))) if v else (np.nan, 0, np.nan, np.nan)
    def cell(group, cond, xs):
        r = rate(group, cond, xs)
        return "" if r[1] == 0 else f"{r[0]:.0%} ({r[2]:.0%}-{r[3]:.0%})"
    conds = [f"n{s}" for s in sizes]
    L = [f"# Phase 5: {A} -> {B}: transfer vs. number of fitting pairs\n",
         f"Fit pool {info['pool']} facts (any fact, known or not; no evaluated fact or subject). Nested random subsets: {', '.join(map(str, sizes))}.",
         f"Blank carrier, last subject token patched at layers 0..{lb}. Identity check: {same}/{len(idp)} unchanged. Cells: rate (95% interval).\n"]
    curve = []
    for group, title in (("shared", "Shared-known facts (test + validation)"), ("dark", "Dark facts (donor knows, recipient doesn't)")):
        L += [f"{title}:\n", "| relation | n | " + ("self | " if group == "shared" else "") + " | ".join(c[1:] + " pairs" for c in conds) + " |",
              "|---|---|" + ("---|" if group == "shared" else "") + "---|" * len(conds)]
        rowsets = [(r, {r}) for r in TARGETS] + [("**name answers pooled**", NAME_ANSWERS), ("**category answers pooled**", set(TARGETS) - NAME_ANSWERS)]
        for label, sel in rowsets:
            xs = sorted(x for x in S.get((group, conds[0]), {}) if rel[x] in sel)
            if not xs: continue
            L.append(f"| {label} | {len(xs)} | " + (cell(group, "self", xs) + " | " if group == "shared" else "") + " | ".join(cell(group, c, xs) for c in conds) + " |")
            if label.startswith("**"):
                for c in (["self"] if group == "shared" else []) + conds:
                    r_ = rate(group, c, xs)
                    curve.append(dict(direction=tag, group=group, answers=label.strip("*").split()[0], fit=c, rate=r_[0], n=r_[1], lo=r_[2], hi=r_[3]))
        L.append("")
    json.dump(curve, open(os.path.join(exp, "results", f"{tag}_phase5_curve.json"), "w"), indent=1)
    p = os.path.join(exp, "results", f"{tag}_phase5.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print(f"\nwrote {p}")
else:
    sys.exit("unknown command")
