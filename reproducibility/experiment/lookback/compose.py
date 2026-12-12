"""How does each round's kernel build the next? Composition rules for the slot M_t = f(M_{t-1}, X_t).

For every saved run (4 models x 6 seeds x 10 junction arms at update 1,000, plus the prepared start), at the fixed public
order 0,1,2,3 and over all 256 received tables g, compute the centred state Gram K_t at W1..B4 (Gaussian kernel, median
bandwidth, noiseless means) and the output Grams (greedy-answer equality; JS similarity of the full answer law is the
saved terminal Gram and is not recomputed here). Event kernels: K_i(g,g') = 1[received symbol of write i equal].

Candidates for K_t (t = write i, i >= 2): previous K_{t-1}; sum K_{t-1}+K_i; Hadamard K_{t-1} * K_i;
product of all events so far prod_{j<=i} K_j (a memory that loses nothing); sum of all events so far (an adding memory).
For blanks the event is constant, so the candidate is K_{t-1}. Score: centred kernel alignment (CKA) with K_t.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "roundwise"))
from sweep import *  # noqa
from terminal import branch_weights  # noqa

OUTDIR = Path(__file__).resolve().parents[2] / "results" / "compose"
SYM = TABLE  # received symbol of role r for table index g (order 0123: write i = role i-1)


def cgram(x):
    d = cdist(x, x, "sqeuclidean")
    med = np.median(d[np.triu_indices(len(x), 1)])
    return np.exp(-d / max(2 * med, 1e-15))


def cka(a, b):
    c = np.eye(256) - 1 / 256
    a, b = c @ a @ c, c @ b @ c
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float((a * b).sum() / (na * nb)) if na > 1e-12 and nb > 1e-12 else np.nan


EV = [(SYM[:, i][:, None] == SYM[:, i][None, :]).astype(float) for i in range(4)]


def analyse(ports):
    states = [ports[t][0][0].astype(float) for t in range(1, 9)]  # order 0123, W1..B4
    K = [cgram(s) for s in states]
    code = ports[12][1][0]
    out = (code[:, None] == code[None, :]).astype(float)
    rows = []
    for t in range(8):
        i = min(t, 3)  # number of the newest write (0-based)
        r = dict(clock=t + 1, event=CLOCKS[t + 1])
        prod_all = np.prod(EV[:i + 1], axis=0)
        sum_all = np.sum(EV[:i + 1], axis=0)
        r["cka_product_of_events"] = cka(K[t], prod_all)
        r["cka_sum_of_events"] = cka(K[t], sum_all)
        if 1 <= t <= 3:
            r["cka_previous"] = cka(K[t], K[t - 1])
            r["cka_previous_plus_event"] = cka(K[t], K[t - 1] / K[t - 1].mean() + EV[i] / EV[i].mean())
            r["cka_previous_hadamard_event"] = cka(K[t], K[t - 1] * EV[i])
        elif t >= 4:
            r["cka_previous"] = cka(K[t], K[t - 1])
        r["cka_with_answers"] = cka(K[t], out)
        rows.append(r)
    rows.append(dict(clock=12, event="answers", cka_product_of_events=cka(out, np.prod(EV, axis=0)),
                     cka_sum_of_events=cka(out, np.sum(EV, axis=0)),
                     cka_previous=cka(out, K[7]),
                     cka_previous_hadamard_event=np.nan))
    return rows


def work(task):
    name, seed = task
    net0 = initial(name, seed)
    rows = []
    for arm in ["prepared"] + [m + "/" + c for m, c in ARMS]:
        net = net0 if arm == "prepared" else branch_weights(name, seed, arm, 1000, "junction")
        for r in analyse(materialize(net)):
            rows.append(dict(model=name, seed=seed, arm=arm, **r))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    tasks = [(m, s) for m in MODELS for s in range(6)]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(work, tasks):
            rows += r
    pd.DataFrame(rows).to_csv(OUTDIR / "compose.csv", index=False)


# ---- Kernel-free composition: squared state distance as a weighted sum of per-bit differences ----
IU = np.triu_indices(256, 1)
DIFF = np.stack([(BITS[:, b][:, None] != BITS[:, b][None, :])[IU] for b in range(8)], 1).astype(float)


def additive_fit(ports):
    """For each round, regress normalized squared state distances on the eight bit-difference indicators."""
    rows = []
    for t in range(1, 9):
        x = ports[t][0][0].astype(float)
        d2 = cdist(x, x, "sqeuclidean")[IU]
        d2 = d2 / max(d2.mean(), 1e-15)
        w, *_ = np.linalg.lstsq(np.column_stack([DIFF, np.ones(len(d2))]), d2, rcond=None)
        pred = np.column_stack([DIFF, np.ones(len(d2))]) @ w
        r2 = 1 - ((d2 - pred)**2).sum() / max(((d2 - d2.mean())**2).sum(), 1e-15)
        per_write = w[:8].reshape(4, 2).sum(1)  # write i = role i (order 0123)
        rows.append(dict(clock=t, event=CLOCKS[t], additive_r2=r2, **{f"weight_write{i+1}": per_write[i] for i in range(4)}))
    return rows


def work_additive(task):
    name, seed = task
    net0 = initial(name, seed)
    rows = []
    for arm in ["prepared"] + [m + "/" + c for m, c in ARMS]:
        net = net0 if arm == "prepared" else branch_weights(name, seed, arm, 1000, "junction")
        for r in additive_fit(materialize(net)):
            rows.append(dict(model=name, seed=seed, arm=arm, **r))
    return rows
