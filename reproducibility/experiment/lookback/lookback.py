"""Lookback: from what an observer holds, how much of each earlier round can be recovered?

For every saved run (4 models x 6 seeds x 10 junction arms at update 1,000, plus the prepared start), recompute the
noiseless state at every round on all 24 public orders x 256 received tables, then compute exactly (posterior over the
256 received tables, Monte Carlo over recording noise only):

  I(X; Z_t), I(X; V), I(X; Z_t, V)  for X = received table G and clean table F,

for each round t = W1..B4 and each observer V. "Recovered" bits of round t = I(X;Z_t) - I(X;Z_t | V), the part of what
round t holds that V also holds. Per-write: the bits V holds about each write, by write position (oldest..newest).
Noise: SD 0.1 x the prepared network's RMS at B4 (the experiment's ruler). No model is trained; nothing is written
outside ../../results/lookback/.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "roundwise"))
from sweep import *  # noqa: E402,F401  (Reader, initial, materialize, folder, ARMS, T, np, torch, CHANNEL, ...)
from terminal import branch_weights  # noqa: E402

OUTDIR = Path(__file__).resolve().parents[2] / "results" / "lookback"
ROUNDS = list(range(1, 9))  # clocks W1..W4, B1..B4
B4 = 8
UNTRAINED_ONLY = False
SAMPLES = 128
# Position (0 = oldest write) of each role in each public order.
POSITION = np.argsort(ORDERS, axis=1)
CLEAN_BITS = CLEAN_PROB  # P(clean bit = 1 | received table), shape (256, 8)


@torch.no_grad()
def kv_port(net):
    """Prefix keys and values of the attention encoder after four writes and four blanks."""
    fields = torch.cat([T.write_fields(tabs, orders), T.blank_fields((len(tabs),), 4)], 1)
    x = net.input(fields @ E.T) + net.position[:8]
    kv = net.qkv(x).chunk(3, dim=-1)[1:]
    return torch.cat(kv, -1).reshape(24, 256, -1).numpy()


def loglik(z, bank, sigma):
    return cdist(z, bank, "sqeuclidean") * (-.5 / sigma**2)


def post_entropies(logp):
    """Posterior over received G -> (H(G|obs), H(F|obs), per-clean-bit information) per sample."""
    post = softmax(logp, axis=1)
    hg = entropy(post)
    hf = entropy(post @ CHANNEL)
    bits = bit_information(post @ CLEAN_BITS)
    return hg, hf, bits


def lookback(ports, code, kv, sigma, kv_sigma, key):
    """ports: list of 13 arrays (24,256,d); code: greedy answers (24,256) or None."""
    r = rng("lookback", *key)
    observers = ["answers", "last_state", "answers+last_state"] + (["answers+keys_values"] if kv is not None else [])
    acc = {}  # (round or 'none', observer or 'none') -> sums of [hg, hf]
    perwrite = {o: np.zeros(4) for o in observers}
    n = 0
    for o_i in range(24):
        g = r.integers(256, size=SAMPLES)
        noise = {t: sigma * r.standard_normal((SAMPLES, ports[t].shape[-1])) for t in ROUNDS}
        ll = {t: loglik(ports[t][o_i][g] + noise[t], ports[t][o_i], sigma) for t in ROUNDS}
        masks = {}
        if code is not None:
            masks["answers"] = np.where(code[o_i][g][:, None] == code[o_i][None, :], 0., -np.inf)
        if kv is not None:
            zkv = kv[o_i][g] + kv_sigma * r.standard_normal((SAMPLES, kv.shape[-1]))
            masks["keys_values"] = loglik(zkv, kv[o_i], kv_sigma)
        view = {"answers": masks.get("answers", 0.), "last_state": ll[B4],
                "answers+last_state": masks.get("answers", 0.) + ll[B4]}
        if kv is not None:
            view["answers+keys_values"] = masks.get("answers", 0.) + masks["keys_values"]
        pos = POSITION[o_i]
        for o in observers:
            hg, hf, bits = post_entropies(np.broadcast_to(view[o], (SAMPLES, 256)).copy())
            acc.setdefault(("none", o), np.zeros(2))
            acc[("none", o)] += [hg.sum(), hf.sum()]
            # bits columns are role0 high, role0 low, role1 high, ...: map to write position.
            b = bits.mean(0).reshape(4, 2).sum(1)
            for role in range(4):
                perwrite[o][pos[role]] += b[role]
            for t in ROUNDS:
                acc.setdefault((t, o), np.zeros(2))
                # At B4 an observer holding the last state already holds this very reading.
                same = t == B4 and "last_state" in o
                hg, hf, _ = post_entropies(np.broadcast_to(view[o], (SAMPLES, 256)).copy() if same else view[o] + ll[t])
                acc[(t, o)] += [hg.sum(), hf.sum()]
        for t in ROUNDS:
            acc.setdefault((t, "none"), np.zeros(2))
            hg, hf, _ = post_entropies(ll[t])
            acc[(t, "none")] += [hg.sum(), hf.sum()]
        n += SAMPLES
    info = {k: 8 - v / n for k, v in acc.items()}  # (I about G, I about F)
    rows = []
    for o in observers:
        for t in ROUNDS:
            it, iv, itv = info[(t, "none")], info[("none", o)], info[(t, o)]
            residual = itv - iv
            rows.append(dict(observer=o, clock=t, event=CLOCKS[t],
                             round_bits_G=it[0], observer_bits_G=iv[0], residual_bits_G=residual[0],
                             recovered_bits_G=it[0] - residual[0],
                             round_bits_F=it[1], observer_bits_F=iv[1], residual_bits_F=residual[1],
                             recovered_bits_F=it[1] - residual[1]))
    writes = [dict(observer=o, write_position=p, bits_F=perwrite[o][p] / 24) for o in observers for p in range(4)]
    return rows, writes


def work(task):
    name, seed = task
    base_net = initial(name, seed)
    base = materialize(base_net)
    sigma = .1 * float(np.sqrt(np.mean(base[B4][0].astype(float)**2)))
    kv_sigma = None
    if name == "tiny-bert":
        ref = kv_port(base_net)
        kv_sigma = .1 * float(np.sqrt(np.mean(ref.astype(float)**2))) * np.sqrt(ref.shape[-1] / 16)
    rows, writes = [], []
    arms = [("prepared", None)] + [(m + "/" + c, None) for m, c in ARMS]
    if UNTRAINED_ONLY:
        arms = [("untrained", None)]
    for arm, _ in arms:
        if arm == "untrained":
            # Same untrained network as roundwise/controls.py: fresh initialization from the seed stream.
            torch.manual_seed(T.stream(seed, f"random-baseline/{name}") % (2**31))
            net = Reader(name)
        else:
            net = base_net if arm == "prepared" else branch_weights(name, seed, arm, 1000, "junction")
        ports = base if arm == "prepared" else materialize(net)  # sigma stays the prepared ruler
        mus = [p[0] for p in ports]
        code = ports[12][1]
        kv = kv_port(net) if name == "tiny-bert" else None
        r, w = lookback(mus, code, kv, sigma, kv_sigma, (name, seed, arm))
        meta = dict(model=name, seed=seed, arm=arm, sigma=sigma)
        rows += [dict(meta, **x) for x in r]
        writes += [dict(meta, **x) for x in w]
    return rows, writes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(6)))
    p.add_argument("--untrained", action="store_true", help="only the untrained arm, written to *-untrained.csv")
    a = p.parse_args()
    UNTRAINED_ONLY = a.untrained
    OUTDIR.mkdir(parents=True, exist_ok=True)
    tasks = [(m, s) for m in a.models for s in a.seeds]
    allrows, allwrites = [], []
    with ProcessPoolExecutor(a.workers) as pool:
        for (rows, writes), task in zip(pool.map(work, tasks), tasks):
            allrows += rows; allwrites += writes
            print("done", task, flush=True)
    tag = "" if (a.models == list(MODELS) and a.seeds == list(range(6))) else "-partial"
    if a.untrained:
        tag += "-untrained"
    pd.DataFrame(allrows).to_csv(OUTDIR / f"lookback{tag}.csv", index=False)
    pd.DataFrame(allwrites).to_csv(OUTDIR / f"lookback-writes{tag}.csv", index=False)
