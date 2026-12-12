"""Noise sweep (eta = 0.05, 0.1, 0.2) of the cleared forward-KL endpoint on the uncentred (U) and round-referenced (R) scales, alongside the published uncentred (U)
scale. Derived from the SIGNAL review script; run with the venv that has torch: python -B experiment/rref/r_noise_sweep.py
"""
"""SIGNAL: headline endpoint under the round-referenced noise scale R (and C), validated against U.
Read-only use of experiment/roundwise (imported, not modified; run with python -B so no bytecode is written there).
Cells: four architectures x seeds 0-5 x {untrained, forward_kl/intact, forward_kl/cleared} at update 1000, state after B4
(clock 8). Estimator, keys and sample counts are those of sweep.py (junction series: 48 draws per order, key
(name, seed, arm, 1000, 8)) and controls.py (untrained: 64 draws, key ('control', name, seed, 'untrained', 8)).
Scales (all eta = 0.1, all fixed per architecture and seed from the PREPARED receiver, as in the paper):
  U: sigma = .1 * uncentred per-coordinate RMS of the prepared state after B4 (sweep.py / Eq. 4)
  R: sigma = .1 * a1, a1^2 = E_F ||x_W1(F) - E[x_W1 | order]||^2 / 2 for the prepared state right after the first write
     (total centred energy per payload bit of one freshly written round)
  C: sigma = .1 * centred per-coordinate RMS of the evaluated network's own state after B4 (read-time, shape-only control)
Because the same random draws are used for every scale (common random numbers), U-R differences are paired."""
import sys, json, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'roundwise'))
import numpy as np, torch
from scipy.special import softmax
from scipy.spatial.distance import cdist
from sweep import initial, materialize, folder, Reader, MODELS, T
from channel import rng, entropy, CHANNEL, ORDERS

def info(mu, sigma, key, samples):
    """Same draws and joint estimator as channel.noisy_information; adds per-write marginals (oldest -> newest)."""
    r = rng("information", *key)
    joint, perwrite = [], []
    sym = np.array(list(itertools.product(range(4), repeat=4)))          # (256, 4) symbol of each role
    for ix, bank in enumerate(mu):
        z = bank[r.integers(256, size=samples)] + sigma * r.standard_normal((samples, bank.shape[1]))
        post = softmax(cdist(z, bank, "sqeuclidean") * (-.5 / sigma**2), axis=1) @ CHANNEL   # posterior over clean F
        joint.append(8 - entropy(post))
        pw = []
        for role in ORDERS[ix]:                                          # write position k -> role written
            marg = np.stack([post[:, sym[:, role] == v].sum(1) for v in range(4)], 1)
            pw.append(2 - entropy(marg))
        perwrite.append(np.array(pw).T)
    joint = np.array(joint)
    se = float(np.sqrt(joint.var(axis=1, ddof=1).sum() / samples) / len(mu))
    return float(joint.mean()), se, np.concatenate(perwrite).mean(0)

def rms(x): return float(np.sqrt(np.mean(x.astype(float)**2)))
def a1_of(x1):                                                           # x1: (24, 256, D)
    c = x1 - x1.mean(1, keepdims=True)
    return float(np.sqrt(np.mean(np.sum(c.astype(float)**2, -1)) / 2))
def centred_rms(x):
    c = x - x.mean(1, keepdims=True); return float(np.sqrt(np.mean(c.astype(float)**2)))

rows = []
for name in MODELS:
    for seed in range(6):
        base_net = initial(name, seed); base = materialize(base_net)
        sU = .1 * rms(base[8][0]); a1 = a1_of(base[1][0]); sR = .1 * a1
        torch.manual_seed(T.stream(seed, f"random-baseline/{name}") % (2**31)); virgin = Reader(name)
        states = torch.load(folder(name, seed) / "step-1000.pt", weights_only=True)
        from junction import ARMS
        cells = []
        for (m, c), st in zip(ARMS, states):
            if (m, c) == ("forward_kl", "cleared"):
                net = Reader(name); net.load_state_dict(st); net.eval()
                cells.append((f"{m}/{c}", net, (name, seed, f"{m}/{c}", 1000, 8), 48))
        for arm, net, key, n in cells:
            mu = materialize(net.eval())[8][0]
            row = dict(model=name, seed=seed, arm=arm, D=mu.shape[-1], sigma_U=sU, sigma_R=sR, a1=a1,
                       snr_fresh_round_U_dB=10*np.log10(a1**2/sU**2), table_share_B4=centred_rms(mu)**2/max(rms(mu)**2,1e-300))
            for tag, s in (("U05", .5*sU), ("U10", sU), ("U20", 2*sU), ("R05", .5*sR), ("R10", sR), ("R20", 2*sR)):
                j, se, pw = info(mu, s, key, n)
                row[f"bits_{tag}"] = j; row[f"se_{tag}"] = se; row[f"perwrite_{tag}"] = [float(v) for v in pw]
            rows.append(row); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if not k.startswith('perwrite')}), flush=True)
json.dump(rows, open(Path(__file__).resolve().parents[2] / "results/rref/r_noise_sweep.json", "w"), indent=1)
