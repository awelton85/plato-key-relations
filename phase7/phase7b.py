"""plato-key-relations phase 7b: dark facts scored with the RECIPIENT'S OWN key (follow-up to phase 7, written after seeing
Llama->Qwen phase 7 results). Question: when a rotated donor key lets the recipient pick the right answer for a fact it
could not freely recall, is that the donor's knowledge arriving, or the recipient recognizing an answer it already half-knew
once told WHO the subject is? Same candidates (same seed, same order) and setup as phase 7; adds self for dark facts.
Compare: dark self vs dark rot (phase 7). If self is as high as rot, the knowledge was the recipient's own.

Original phase 7 description follows.

plato-key-relations phase 7: multiple choice. Does the rotated key carry WHICH ANSWER even when the
recipient can't produce it freely?

Same setup as phase 5's full pool (rotation + scale per layer, fitted on every fact not evaluated and whose
subject isn't evaluated), blank "Xyz" carrier, last subject token patched at layers 0..lb.
Instead of generating, the recipient scores K candidate answers (" <object>."): the true one and up to
K-1 decoys = other objects of the same relation, chosen at random once per fact. Rank by total log-prob.
Conditions:
  blank      no patch (what the model prefers for "Xyz": popularity / length bias, the floor to beat)
  self       recipient's own key for X (ceiling)
  rot        donor key, rotated
  control    donor key for an unrelated fact Z (different object), rotated
Dark facts (donor knows, recipient doesn't): blank, rot, control.
Scored: top-1 accuracy, and mean rank of the true answer. Chance top-1 = 1/K.
Rules fixed before data: no snapping, no tuning after results, decoys fixed by seed 7.

usage: python phase7.py prep A B   |   python phase7.py score A B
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



def pools():
    evald = set(int(i) for i in np.concatenate([test, val]) if rel[i] in TARGETS)
    evald |= set(int(i) for i in np.where(kA & ~kB)[0] if rel[i] in TARGETS)
    subj = set(facts[i]["subject"] for i in evald)
    pool = np.array([i for i in range(N) if i not in evald and facts[i]["subject"] not in subj])
    pool = rng4.permutation(pool)
    return sorted(evald), pool



K = 10
rng7 = np.random.default_rng(7)

def esc(s):
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", " ")

if cmd == "prep":
    evald, pool = pools()
    print(f"{tag}: pool {len(pool)} facts; fitting rotation at {len(LAYERS)} layers", flush=True)
    rots = {}
    for l in []:                                             # no rotation needed for self keys
        a = np.asarray(XA[pool, la_of(l), :], np.float64); b = np.asarray(XB[pool, l, :], np.float64)
        ma, mb = a.mean(0), b.mean(0)
        U, S, Vt = np.linalg.svd((a - ma).T @ (b - mb), full_matrices=False)
        rots[l] = (ma, mb, U @ Vt, S.sum() / ((a - ma) ** 2).sum())
    def rot(i, l):
        ma, mb, R, s = rots[l]
        return (s * (np.asarray(XA[i, la_of(l), :], np.float64) - ma) @ R + mb).astype(np.float32)
    objs_by_rel = {r: sorted(set(obj[rel == r])) for r in TARGETS}
    base = os.path.join(here, tag + "_darkself")
    fk = open(base + "_keys.f32", "wb"); nk = [0]
    def put(v):
        np.asarray(v, "<f4").tofile(fk); nk[0] += 1; return nk[0] - 1
    rows, cand_lines = [], []
    shared_x = [i for i in np.concatenate([test, val]) if rel[i] in TARGETS]
    dark_x = [i for i in np.where(kA & ~kB)[0] if rel[i] in TARGETS]
    for group, xs in (("shared", shared_x), ("dark", dark_x)):
        for x in xs:
            others = [o for o in objs_by_rel[rel[x]] if o != obj[x]]
            decoys = list(rng7.choice(others, min(K - 1, len(others)), replace=False))
            cands = [obj[x]] + decoys                          # true answer is always index 0
            zpool = [i for i in pool if rel[i] == rel[x] and obj[i] != obj[x]]
            z = int(rng7.choice(zpool)) if zpool else None
            if group != "dark":
                continue                                    # rng7 draws above already happened, so candidates match phase 7
            conds = [("self", [put(XB[x, l, :]) for l in LAYERS])]
            for c, keys in conds:
                jid = f"{group}_x{x}_{c}"
                rows.append(dict(job_id=jid, keys=keys, cond=c, group=group, x=int(x), n_cands=len(cands),
                                 z_in_cands=(z is not None and obj[z] in cands)))
                cand_lines.append(jid + "\t" + "\t".join(esc(" " + o + ".") for o in cands))
    fk.close()
    with open(base + "_jobs.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("job_id\tlayers\tkey_indices\ttext\n")
        for r in rows:
            t = blank(r["x"])
            if r["keys"] == [-1]:
                f.write(f"{r['job_id']}\t{lb}\t-1\t{t}\n")
            else:
                f.write(f"{r['job_id']}\t{','.join(map(str, LAYERS))}\t{','.join(map(str, r['keys']))}\t{t}\n")
    open(base + "_cands.tsv", "w", encoding="utf-8", newline="\n").write("\n".join(cand_lines) + "\n")
    json.dump([{k: v for k, v in r.items() if k != "keys"} for r in rows], open(base + "_meta.json", "w"))
    print(f"{base}_jobs.tsv: {len(rows)} jobs, {nk[0]} keys ({nk[0]*XB.shape[2]*4/1e9:.2f} GB)")

elif cmd == "score":
    base = os.path.join(here, tag + "_darkself")
    meta = json.load(open(base + "_meta.json"))
    lp = {}
    with open(base + "_out.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            lp[r["job_id"]] = np.array([float(v) for v in r["logprobs"].split(",")])
    assert all(m["job_id"] in lp for m in meta), "missing outputs"
    R = {}
    for m in meta:
        v = lp[m["job_id"]]
        rank = int((v > v[0]).sum()) + 1                       # 1 = true answer scored highest
        R.setdefault((m["group"], m["cond"]), {})[m["x"]] = (rank, m["n_cands"])
    def ci(k, n):
        if n == 0: return (np.nan, np.nan)
        p = k / n; z = 1.96; d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return (c - h, c + h)
    def cell(group, cond, xs):
        v = [R[(group, cond)][x] for x in xs if x in R.get((group, cond), {})]
        if not v: return ""
        top = sum(1 for rk, n in v if rk == 1); lo, hi = ci(top, len(v))
        return f"{top/len(v):.0%} ({lo:.0%}-{hi:.0%}), rank {np.mean([rk for rk, n in v]):.1f}"
    def chance(xs):
        v = [R[("shared" if ("shared", "blank") in R and x in R[("shared", "blank")] else "dark", "blank")][x][1] for x in xs]
        return f"{np.mean([1/n for n in v]):.0%}"
    L = [f"# Phase 7b: {A} -> {B}: dark facts with the recipient's own key, multiple choice ({K} candidates: the true answer + other answers of the same relation)\n",
         f"Blank carrier, last subject token patched at layers 0..{lb}, rotation fitted on the phase-5 pool. Cells: top-1 accuracy (95% interval), mean rank of the true answer (1 = best).\n",
         "Shared-known facts (test + validation):\n",
         "| relation | n | chance | blank (no patch) | self | rot | control |", "|---|---|---|---|---|---|---|"]
    def rows_for(group, conds):
        out = []
        sets = [(r, {r}) for r in TARGETS] + [("**name answers pooled**", NAME_ANSWERS), ("**category answers pooled**", set(TARGETS) - NAME_ANSWERS)]
        for label, sel in sets:
            xs = sorted(x for x in R.get((group, "blank"), {}) if rel[x] in sel)
            if xs:
                out.append(f"| {label} | {len(xs)} | {chance(xs)} | " + " | ".join(cell(group, c, xs) for c in conds) + " |")
        return out
    p7 = json.load(open(os.path.join(here, f"{tag}_meta.json")))
    lp7 = {}
    with open(os.path.join(here, f"{tag}_out.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            lp7[r["job_id"]] = np.array([float(v) for v in r["logprobs"].split(",")])
    for m in p7:
        if m["group"] == "dark":
            v = lp7[m["job_id"]]; R.setdefault(("dark", m["cond"]), {})[m["x"]] = (int((v > v[0]).sum()) + 1, m["n_cands"])
    L = L[:2] + ["Dark facts (donor knows, recipient doesn't): recipient's OWN key (7b) next to phase 7's conditions:\n",
                 "| relation | n | chance | blank (no patch) | self (own key) | rot (donor, rotated) | control |", "|---|---|---|---|---|---|---|"]
    L += rows_for("dark", ["blank", "self", "rot", "control"])
    p = os.path.join(exp, "results", f"{tag}_phase7b_darkself.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print(f"\nwrote {p}")
else:
    sys.exit("unknown command")
