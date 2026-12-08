"""plato-key-relations phase 6: is the name gap a RIGID-map problem? Rotation vs. a flexible linear map.

Phase 5: with 7-8k fitting pairs (more pairs than dimensions), rotation+scale transfer for name answers
plateaus at 18-27% while the recipient's own key gets 51-58%. So more data is not the fix.
Question: do the two models store name detail in shapes that are related but WARPED (stretched differently
in different directions), which a rotation cannot follow but a general linear map can?
Surveying analogy: Helmert (rigid + one scale) vs. affine / rubber-sheeting.

Maps, all fitted on phase 5's full pool (no evaluated fact or subject), per layer 0..lb:
  rot         orthogonal Procrustes + one scale (= phase 5 "all")
  ridge       full linear map with bias, ridge-regularized; strength chosen on 10% of the pool held out,
              by held-out mean squared error at the patch layer, then refit on the whole pool
  ridge_norm  ridge, with each prediction's distance from the mean rescaled to the typical size of real
              recipient keys (ridge shrinks toward the mean; this checks shrinkage isn't what hurts)
Before any model run, prep prints held-out residuals and matching for rot vs ridge, split into
name-answer and category-answer relations (cheap evidence).
Evaluation, carrier and patching exactly as phase 5. self once, then one rotated/mapped key per map.

usage: python phase6.py prep A B   |   python phase6.py score A B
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


ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]   # NOTE 2026-12-05: 1.0 won in both directions (edge of grid); extend upward next time
MAPS = ["rot", "ridge", "ridge_norm"]

if cmd == "prep":
    evald, pool = pools()
    n_ho = len(pool) // 10
    ho, fitp = pool[:n_ho], pool[n_ho:]
    print(f"{tag}: pool {len(pool)} ({len(fitp)} for choosing strength, {n_ho} held out)")
    def get(idx, l):
        return np.asarray(XA[idx, la_of(l), :], np.float64), np.asarray(XB[idx, l, :], np.float64)
    def fit_rot(a, b):
        ma, mb = a.mean(0), b.mean(0)
        U, S, Vt = np.linalg.svd((a - ma).T @ (b - mb), full_matrices=False)
        R = U @ Vt; s = S.sum() / ((a - ma) ** 2).sum()
        return lambda x: s * (x - ma) @ R + mb
    def fit_ridge(a, b, alpha):
        ma, mb = a.mean(0), b.mean(0); a0, b0 = a - ma, b - mb
        G = a0.T @ a0; lam = alpha * np.trace(G) / G.shape[0]
        W = np.linalg.solve(G + lam * np.eye(G.shape[0]), a0.T @ b0)
        return lambda x: (x - ma) @ W + mb
    # ---- choose ridge strength at the patch layer on held-out pool facts
    a, b = get(fitp, lb); ah, bh = get(ho, lb)
    den = ((bh - bh.mean(0)) ** 2).sum(1)
    best, best_mse = None, np.inf
    for al in ALPHAS:
        f = fit_ridge(a, b, al); mse = np.mean(((f(ah) - bh) ** 2).sum(1) / den)
        print(f"  ridge alpha {al:g}: held-out relative residual {mse:.3f}")
        if mse < best_mse: best, best_mse = al, mse
    fr = fit_rot(a, b); mse_rot = np.mean(((fr(ah) - bh) ** 2).sum(1) / den)
    print(f"  rotation: held-out relative residual {mse_rot:.3f}; chosen ridge alpha {best:g}")
    # ---- cheap diagnostic: held-out residual and matching, name vs category relations
    fb = fit_ridge(a, b, best)
    diag = {}
    def match(P):
        p = P - bh.mean(0); t = bh - bh.mean(0)
        p /= np.linalg.norm(p, axis=1, keepdims=True); t /= np.linalg.norm(t, axis=1, keepdims=True)
        return np.argmax(p @ t.T, 1) == np.arange(len(p))
    for name, f in (("rot", fr), ("ridge", fb)):
        P = f(ah); res = ((P - bh) ** 2).sum(1) / den; hit = match(P)
        for grp, sel in (("name-answer relations", NAME_ANSWERS), ("category relations", set(TARGETS) - NAME_ANSWERS), ("all held-out", None)):
            m = np.ones(len(ho), bool) if sel is None else np.isin(rel[ho], list(sel))
            if m.sum():
                diag[f"{name} | {grp}"] = (int(m.sum()), float(np.median(res[m])), float(hit[m].mean()))
    for k, (n, r_, h) in diag.items():
        print(f"  {k}: n={n}, median residual {r_:.3f}, matched {h:.1%}")
    # ---- final maps on the whole pool, every layer
    maps = {}
    norm_target = {}
    for l in LAYERS:
        a, b = get(pool, l)
        maps[("rot", l)] = fit_rot(a, b)
        maps[("ridge", l)] = fit_ridge(a, b, best)
        mb = b.mean(0); norm_target[l] = (mb, float(np.median(np.linalg.norm(b - mb, axis=1))))
        print(f"  layer {l}: rot + ridge fitted", flush=True)
    def mapped(name, i, l):
        x = np.asarray(XA[i, la_of(l), :], np.float64)
        if name == "ridge_norm":
            y = maps[("ridge", l)](x); mb, tn = norm_target[l]
            d = y - mb; y = mb + d * (tn / max(np.linalg.norm(d), 1e-6))
        else:
            y = maps[(name, l)](x)
        return y.astype(np.float32)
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
            for mp in MAPS:
                rows.append(dict(job_id=f"{group}_x{x}_{mp}", keys=[put(mapped(mp, x, l)) for l in LAYERS], text=blank(x), cond=mp, group=group, x=int(x)))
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
    json.dump({"sizes": MAPS, "pool": len(pool), "alpha": best, "heldout_rot": mse_rot, "heldout_ridge": best_mse,
               "diag": {k: list(v) for k, v in diag.items()}}, open(base + "_sizes.json", "w"), indent=1)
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
    conds = list(sizes)
    L = [f"# Phase 6: {A} -> {B}: rotation vs. flexible linear map\n",
         f"Fit pool {info['pool']} facts (as phase 5). Ridge strength {info['alpha']:g} (chosen on held-out pool facts). Held-out relative residual at the patch layer: rotation {info['heldout_rot']:.3f}, ridge {info['heldout_ridge']:.3f}.\n\nHeld-out diagnostics (no model run): " + "; ".join(f"{k}: matched {v[2]:.0%}, median residual {v[1]:.2f} (n={v[0]})" for k, v in info["diag"].items()),
         f"Blank carrier, last subject token patched at layers 0..{lb}. Identity check: {same}/{len(idp)} unchanged. Cells: rate (95% interval).\n"]
    curve = []
    for group, title in (("shared", "Shared-known facts (test + validation)"), ("dark", "Dark facts (donor knows, recipient doesn't)")):
        L += [f"{title}:\n", "| relation | n | " + ("self | " if group == "shared" else "") + " | ".join(conds) + " |",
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
    json.dump(curve, open(os.path.join(exp, "results", f"{tag}_phase6_curve.json"), "w"), indent=1)
    p = os.path.join(exp, "results", f"{tag}_phase6.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print(f"\nwrote {p}")
else:
    sys.exit("unknown command")
