"""plato-key-relations analysis. Design fixed in NOTES.md before any data was collected.

Usage: python analyze.py <tagA> <tagB>      (A = donor, B = recipient; run_all.ps1 runs both directions)
Needs: facts.tsv, known_<tag>.tsv, acts/<tag>_last.npy (probe-extract output, [N, L, D]).
Writes results/<A>_to_<B>_*.tsv and results/<A>_to_<B>.md. numpy only.
"""
import csv, os, sys, time
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
A, B = sys.argv[1], sys.argv[2]
out_dir = os.path.join(here, "results"); os.makedirs(out_dir, exist_ok=True)
pfx = os.path.join(out_dir, f"{A}_to_{B}")
rng = np.random.default_rng(0)
log_lines = []
def log(s=""):
    print(s, flush=True); log_lines.append(s)

# ---------------------------------------------------------------- data
with open(os.path.join(here, "facts.tsv"), encoding="utf-8") as f:
    facts = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
N = len(facts)
rel = np.array([r["relation"] for r in facts]); obj = np.array([r["object"] for r in facts])
subj = np.array([r["subject"] for r in facts])
rels = sorted(set(rel))

def known(tag):
    k = np.zeros(N, bool)
    with open(os.path.join(here, f"known_{tag}.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            k[int(r["id"])] = r["correct"] == "1"
    return k
kA, kB = known(A), known(B)
XA = np.load(os.path.join(here, "acts", f"{A}_last.npy"), mmap_mode="r")
XB = np.load(os.path.join(here, "acts", f"{B}_last.npy"), mmap_mode="r")
assert XA.shape[0] == N and XB.shape[0] == N, (XA.shape, XB.shape, N)
LA, LB = XA.shape[1], XB.shape[1]
log(f"# {A} -> {B}\n\n{N} facts, {len(rels)} relations. Layers: {A} {LA}, {B} {LB}. Dims: {XA.shape[2]}, {XB.shape[2]}.")
log(f"Known: {A} {kA.mean():.1%}, {B} {kB.mean():.1%}, both {(kA&kB).mean():.1%}, neither {(~kA&~kB).mean():.1%}.")

# ---------------------------------------------------------------- split (shared-known facts, stratified by relation)
shared = np.where(kA & kB)[0]
train, val, test = [], [], []
for r in rels:
    idx = shared[rel[shared] == r]; idx = rng.permutation(idx)
    n_te = int(round(0.3 * len(idx))); n_va = int(round(0.15 * len(idx)))
    test += list(idx[:n_te]); val += list(idx[n_te:n_te + n_va]); train += list(idx[n_te + n_va:])
train, val, test = map(np.array, (train, val, test))
if len(train) > 5000:  # the paper fit on fewer than 5,000 shared facts
    train = rng.choice(train, 5000, replace=False)
log(f"Shared-known split: train {len(train)}, val {len(val)}, test {len(test)}.")

def layer(X, l, idx=None):
    return np.asarray(X[:, l, :] if idx is None else X[idx, l, :], dtype=np.float64)

def fit(a, b):
    """Orthogonal Procrustes plus one global scale, on centered data. Returns predict(a)->b."""
    ma, mb = a.mean(0), b.mean(0)
    a0, b0 = a - ma, b - mb
    U, S, Vt = np.linalg.svd(a0.T @ b0, full_matrices=False)
    R = U @ Vt
    s = S.sum() / (a0 ** 2).sum()
    return lambda x: s * (x - ma) @ R + mb, mb

def retrieval(pred, target, mb):
    """top-1: is the predicted key's nearest neighbour (cosine, centered) the same fact?"""
    p = pred - mb; t = target - mb
    p /= np.linalg.norm(p, axis=1, keepdims=True); t /= np.linalg.norm(t, axis=1, keepdims=True)
    nn = np.argmax(p @ t.T, axis=1)
    return nn == np.arange(len(p)), nn

# ---------------------------------------------------------------- 1. layer choice on the validation split
fracs = np.round(np.arange(0.10, 0.651, 0.05), 2)
sweep = []
for fr in fracs:
    la, lb = int(round(fr * (LA - 1))), int(round(fr * (LB - 1)))
    pred, mb = fit(layer(XA, la, train), layer(XB, lb, train))
    hit, _ = retrieval(pred(layer(XA, la, val)), layer(XB, lb, val), mb)
    sweep.append((fr, la, lb, hit.mean()))
    log(f"  depth {fr:.2f} (layers {la}/{lb}): val retrieval {hit.mean():.1%}")
best = max(sweep, key=lambda x: x[3]); fr, la, lb = best[0], best[1], best[2]
log(f"Chosen depth {fr:.2f}: {A} layer {la}, {B} layer {lb} (picked on validation, before test).")
with open(pfx + "_layer_sweep.tsv", "w") as f:
    f.write("depth\tlayerA\tlayerB\tval_retrieval\n")
    for row in sweep: f.write("\t".join(map(str, row)) + "\n")

# ---------------------------------------------------------------- 2. test set at the chosen layers
XA_l, XB_l = layer(XA, la), layer(XB, lb)          # all N facts, chosen layers
pred_fn, mb = fit(XA_l[train], XB_l[train])
P = pred_fn(XA_l)                                   # rotated donor keys for every fact
hit, nn = retrieval(P[test], XB_l[test], mb)
rel_hit = rel[test][nn] == rel[test]
subj_hit = subj[test][nn] == subj[test]   # same subject, possibly another relation (father/mother share subjects)
den = ((XB_l[test] - mb) ** 2).sum(1)
resid = ((P[test] - XB_l[test]) ** 2).sum(1) / den  # relative residual per fact
log(f"\nTest: retrieval top-1 {hit.mean():.1%} (chance {1/len(test):.3%}), same subject {subj_hit.mean():.1%}, lands in the right relation {rel_hit.mean():.1%}, "
    f"median relative residual {np.median(resid):.3f}.")

# object readout: nearest class centroid (cosine) built from B's own train keys, per relation.
# self = B's own test keys; transfer = rotated A test keys. Objects need >= 4 train examples.
def readout(r):
    tr = train[rel[train] == r]; te = test[rel[test] == r]
    objs, cnt = np.unique(obj[tr], return_counts=True); keep = set(objs[cnt >= 4])
    if len(keep) < 2: return None
    keep = sorted(keep)
    C = np.stack([XB_l[tr[obj[tr] == o]].mean(0) - mb for o in keep]); C /= np.linalg.norm(C, axis=1, keepdims=True)
    te = te[np.isin(obj[te], keep)]
    if len(te) < 5: return None
    y = np.array([keep.index(o) for o in obj[te]])
    def acc(K):
        K = K - mb; K = K / np.linalg.norm(K, axis=1, keepdims=True)
        return (np.argmax(K @ C.T, 1) == y).mean()
    maj = np.bincount(y).max() / len(y)
    return len(keep), len(te), acc(XB_l[te]), acc(P[te]), maj

rows = []
tests_rel = rel[test]
for r in rels:
    m = tests_rel == r
    if m.sum() == 0:
        rows.append((r, 0) + (np.nan,) * 10); continue
    ro = readout(r)
    ro = ro if ro else (0, 0, np.nan, np.nan, np.nan)
    rows.append((r, int(m.sum()), hit[m].mean(), subj_hit[m].mean(), rel_hit[m].mean(), np.median(resid[m])) + ro)
with open(pfx + "_per_relation.tsv", "w") as f:
    f.write("relation\tn_test\tretrieval\tsame_subject\tright_relation\tmedian_rel_resid\tn_classes\tn_readout\treadout_self\treadout_transfer\tmajority\n")
    for row in rows: f.write("\t".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in row) + "\n")

log("\n| relation | n test | retrieval | same subject | right relation | median resid | classes | readout self | readout transfer | transfer/self |")
log("|---|---|---|---|---|---|---|---|---|---|")
for row in sorted(rows, key=lambda x: -np.nan_to_num(x[2], nan=-1)):
    r, n, ret, sh, rh, rs, nc, nr, rs_self, rs_tr, maj = row
    if n == 0: log(f"| {r} | 0 | | | | | | | | |"); continue
    ratio = rs_tr / rs_self if rs_self and not np.isnan(rs_self) else np.nan
    f2 = lambda x: "" if np.isnan(x) else f"{x:.1%}"
    log(f"| {r}{' (low n)' if n < 20 else ''} | {n} | {ret:.1%} | {sh:.1%} | {rh:.1%} | {rs:.3f} | {nc or ''} | {f2(rs_self)} | {f2(rs_tr)} | {'' if np.isnan(ratio) else f'{ratio:.2f}'} |")

# ---------------------------------------------------------------- 3. are residuals clustered by relation?
def eta2(values, labels):
    mu = values.mean(); tot = ((values - mu) ** 2).sum()
    between = sum((labels == g).sum() * (values[labels == g].mean() - mu) ** 2 for g in np.unique(labels))
    return between / tot
lr = np.log(resid)
e_obs = eta2(lr, tests_rel)
e_perm = np.array([eta2(lr, rng.permutation(tests_rel)) for _ in range(1000)])
# systematic direction: share of residual energy carried by each relation's mean residual vector
E = P[test] - XB_l[test]
def dir_share(labels):
    return sum((labels == g).sum() * (E[labels == g].mean(0) ** 2).sum() for g in np.unique(labels)) / (E ** 2).sum()
d_obs = dir_share(tests_rel)
d_perm = np.array([dir_share(rng.permutation(tests_rel)) for _ in range(200)])
log(f"\nResidual size by relation: eta^2 {e_obs:.3f} vs shuffled {e_perm.mean():.3f} (max {e_perm.max():.3f}; p < {max(1,(e_perm>=e_obs).sum())/1000:.3f}).")
log(f"Residual direction by relation: share of residual energy in per-relation mean vectors {d_obs:.3f} vs shuffled {d_perm.mean():.3f} (max {d_perm.max():.3f}).")

# ---------------------------------------------------------------- 4. known status (dark-memory analogue)
rest = np.setdiff1d(np.arange(N), np.concatenate([train, val]))
groups = {"both know": kA & kB, f"only {A}": kA & ~kB, f"only {B}": ~kA & kB, "neither": ~kA & ~kB}
hit_all, _ = retrieval(P[rest], XB_l[rest], mb)
res_all = ((P[rest] - XB_l[rest]) ** 2).sum(1) / ((XB_l[rest] - mb) ** 2).sum(1)
log("\nBy who knows the fact (all facts outside train/val, retrieval pool = all of them):")
log("| group | n | retrieval | median resid |"); log("|---|---|---|---|")
for g, m in groups.items():
    mm = m[rest]
    if mm.sum(): log(f"| {g} | {mm.sum()} | {hit_all[mm].mean():.1%} | {np.median(res_all[mm]):.3f} |")
log("(Groups differ in relation mix; per-relation versions are in the per_relation file only for 'both know'.)")

# ---------------------------------------------------------------- 5. leave-one-relation-out: does the frame reach relations it never saw?
big = [r for r in rels if (rel[train] == r).sum() >= 100]
log(f"\nLeave-one-relation-out (rotation refit without the relation; {len(big)} relations with >= 100 train facts):")
log("| relation | retrieval, in fit | retrieval, held out | change |"); log("|---|---|---|---|")
for r in big:
    tr = train[rel[train] != r]
    pf, mb2 = fit(XA_l[tr], XB_l[tr])
    h2, _ = retrieval(pf(XA_l[test]), XB_l[test], mb2)
    m = tests_rel == r
    log(f"| {r} | {hit[m].mean():.1%} | {h2[m].mean():.1%} | {h2[m].mean()-hit[m].mean():+.1%} |")

with open(pfx + ".md", "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines) + "\n")
print(f"\nwrote {pfx}.md")
