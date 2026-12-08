"""plato-key-relations phase 4: does a rotation fitted on the right KIND of subject carry name answers better?

Phase 3: with a blank carrier and all layers patched, a model's own key recalls parents/CEOs ~50-60%,
but the other model's rotated key manages ~0.3 of that. Reading (a): the single global rotation is fitted
mostly on category facts, so directions specific to people are poorly fitted.

Test: same setup as phase 3's best condition (blank "Xyz" carrier, last subject token patched at every
layer 0..lb), with four different keys per fact:
  self      the recipient's own key (ceiling)
  global    rotation fitted on all fit-set facts (= phase 3)
  typed     rotation fitted only on fit-set facts whose subject is the same kind of thing:
              person_* relations for people, company_* relations for companies
  random    rotation fitted on a random fit-set sample of the SAME SIZE as 'typed' (separates
              "more specific data" from "less data")
Target relations: person_father, person_mother, company_ceo (name answers), and for comparison
person_occupation, person_native_language, person_plays_instrument (category answers, person subjects),
company_hq (category-ish answer, company subject).
Facts: test + validation splits (validation was only used to pick the depth, never the rotation), plus
dark facts (donor knows, recipient doesn't) in those relations.

usage: python phase4.py prep A B   |   python phase4.py score A B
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

def fit_sets():
    sets = {"global": train}
    for kind in ("person", "company"):
        typed = np.array([i for i in train if kind_of(rel[i]) == kind])
        sets[f"typed_{kind}"] = typed
        sets[f"random_{kind}"] = rng4.choice(train, len(typed), replace=False)
    return sets

if cmd == "prep":
    sets = fit_sets()
    for k, v in sets.items():
        print(f"  fit set {k}: {len(v)} facts")
    rots = {}
    for name, idx in sets.items():
        for l in LAYERS:
            a = np.asarray(XA[idx, la_of(l), :], np.float64); b = np.asarray(XB[idx, l, :], np.float64)
            ma, mb = a.mean(0), b.mean(0)
            U, S, Vt = np.linalg.svd((a - ma).T @ (b - mb), full_matrices=False)
            rots[(name, l)] = (ma, mb, U @ Vt, S.sum() / ((a - ma) ** 2).sum())
        print(f"  {name}: {len(LAYERS)} layers fitted", flush=True)
    def rot(name, i, l):
        ma, mb, R, s = rots[(name, l)]
        return (s * (np.asarray(XA[i, la_of(l), :], np.float64) - ma) @ R + mb).astype(np.float32)

    base = os.path.join(here, tag)
    fk = open(base + "_keys.f32", "wb"); nk = [0]
    def put(v):
        np.asarray(v, "<f4").tofile(fk); nk[0] += 1; return nk[0] - 1
    rows = []
    def add(jid, keys, text, **m):
        rows.append(dict(job_id=jid, keys=keys, text=text, **m))
    targets = [i for i in np.concatenate([test, val]) if rel[i] in TARGETS]
    dark = [i for i in np.where(kA & ~kB)[0] if rel[i] in TARGETS]
    for group, xs in (("shared", targets), ("dark", dark)):
        for x in xs:
            kind = kind_of(rel[x])
            if group == "shared":
                add(f"{group}_x{x}_self", [put(XB[x, l, :]) for l in LAYERS], blank(x), cond="self", group=group, x=int(x))
            for fs in ("global", f"typed_{kind}", f"random_{kind}"):
                add(f"{group}_x{x}_{fs}", [put(rot(fs, x, l)) for l in LAYERS], blank(x),
                    cond=fs.split("_")[0], group=group, x=int(x))
    for i, c in enumerate(rng4.choice(train, 30, replace=False)):
        add(f"id{i}b", [-1], marked[c], cond="identity_base", group="id")
        add(f"id{i}p", [put(XB[c, l, :]) for l in LAYERS], marked[c], cond="identity_patch", group="id")
    fk.close()
    with open(base + "_jobs.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("job_id\tlayers\tkey_indices\ttext\n")
        for r in rows:
            if r["keys"] == [-1]:
                f.write(f"{r['job_id']}\t{lb}\t-1\t{r['text']}\n")
            else:
                f.write(f"{r['job_id']}\t{','.join(map(str, LAYERS))}\t{','.join(map(str, r['keys']))}\t{r['text']}\n")
    json.dump([{k: v for k, v in r.items() if k not in ("keys", "text")} for r in rows], open(base + "_meta.json", "w"))
    json.dump({k: len(v) for k, v in sets.items()}, open(base + "_fitsizes.json", "w"))
    print(f"{base}_jobs.tsv: {len(rows)} jobs, {nk[0]} keys ({nk[0]*XB.shape[2]*4/1e9:.2f} GB); "
          f"{len(targets)} shared facts, {len(dark)} dark facts")

elif cmd == "score":
    base = os.path.join(here, tag)
    meta = json.load(open(base + "_meta.json")); sizes = json.load(open(base + "_fitsizes.json"))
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
    def ci(k, n):  # Wilson 95%
        if n == 0: return (np.nan, np.nan)
        p = k / n; z = 1.96; d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return (c - h, c + h)
    def cell(group, cond, xs):
        v = [S[(group, cond)][x] for x in xs if x in S.get((group, cond), {})]
        if not v: return ""
        lo, hi = ci(sum(v), len(v))
        return f"{np.mean(v):.0%} ({lo:.0%}-{hi:.0%})"
    L = [f"# Phase 4: {A} -> {B}: rotation fitted on the same kind of subject\n",
         f"Blank carrier, last subject token patched at layers 0..{lb}. Fit-set sizes: " + ", ".join(f"{k} {v}" for k, v in sizes.items()) + ".",
         f"Identity check: {same}/{len(idp)} unchanged. Cells: rate (95% interval).\n",
         "Shared-known facts (test + validation):\n",
         "| relation | n | self | global | typed | random (same size as typed) |", "|---|---|---|---|---|---|"]
    for r in TARGETS:
        xs = sorted(x for (g, c), d in S.items() if g == "shared" and c == "self" for x in d if rel[x] == r)
        L.append(f"| {r}{' (name answer)' if r in NAME_ANSWERS else ''} | {len(xs)} | " +
                 " | ".join(cell("shared", c, xs) for c in ("self", "global", "typed", "random")) + " |")
    for label, sel in (("name answers pooled", NAME_ANSWERS), ("category answers pooled", set(TARGETS) - NAME_ANSWERS)):
        xs = sorted(x for x in S[("shared", "self")] if rel[x] in sel)
        L.append(f"| **{label}** | {len(xs)} | " + " | ".join(cell("shared", c, xs) for c in ("self", "global", "typed", "random")) + " |")
    L += ["\nDark facts (donor knows, recipient doesn't):\n", "| relation | n | global | typed | random |", "|---|---|---|---|---|"]
    for r in TARGETS:
        xs = sorted(x for x in S.get(("dark", "global"), {}) if rel[x] == r)
        if xs:
            L.append(f"| {r} | {len(xs)} | " + " | ".join(cell("dark", c, xs) for c in ("global", "typed", "random")) + " |")
    for label, sel in (("name answers pooled", NAME_ANSWERS), ("category answers pooled", set(TARGETS) - NAME_ANSWERS)):
        xs = sorted(x for x in S.get(("dark", "global"), {}) if rel[x] in sel)
        L.append(f"| **{label}** | {len(xs)} | " + " | ".join(cell("dark", c, xs) for c in ("global", "typed", "random")) + " |")
    p = os.path.join(exp, "results", f"{tag}_phase4.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print(f"\nwrote {p}")
else:
    sys.exit("unknown command")
