"""State bits and answer bits of the four-family spreading-code students (seed 5000, final checkpoint, intact- and cleared-teacher arms),
in the units of analyze_chain.py (replication repo, code/memory-channel-analysis). Saved checkpoints only: forward passes, no training.

Task mapping (r2_source.py, S1 equal-entropy source, L = 4, the cohort's primary episode):
  F       the four 2-bit payload symbols of the episode's bank, 8 bits, uniform (256 tables)
  G       the student's observed table: every payload bit through BSC(0.1) (student view); the ceiling is I(F; G) = 8 (1 - h2(0.1))
  Pi      the public schedule: the bank (4, uniform; it fixes the four addresses) and the write order (24 permutations, uniform). Family
          (S1), declared noise p = 0.1, blank count d = 8 and the canonical ascending query order are fixed public fields.
  writes  the four WRITE events in order Pi, carrying the spreading-code payload vectors of G; then d = 8 BLANK events (r2 D_PRIMARY)
  read    the student state after the 4 writes and 8 blanks, before the first query
  state   the network's full memory at the read point, i.e. everything later events depend on: LSTM (h, c); KDA recurrent matrix state and
          short-convolution history; selective SSM (Mamba-2) recurrent state and convolution history; transformer keys and values of
          both layers at all 12 events (the transformer has no compressed state: its memory is its context). Captured with
          r2_net.Nets.capture_state (library final-state returns). The emitted view r_t at the last blank (what the eval files store as
          'diag state') is reported as well.
  answers the student's greedy answers at the four queries, each query carrying the student's own previous answer (native decisions)
The state and the answers are deterministic functions of (G, Pi), so the noiseless bits are exact: I(F; c(G) | Pi) = H(c) - H(c | F) over
the partition c of the 256 observed tables (resolution 1e-4), with p(G | F) the BSC, averaged over the 96 public schedules. The noisy state
bits are analyze_chain's noisy_bits: I(F; h/s + eta xi | Pi), eta = 0.1, s the label-free uncentred RMS of the network's states over all
schedules, exact posterior over the 256 read tables and Monte Carlo over (F, G, xi); reported with the Monte Carlo standard error. A second
noisy variant uses the r2 cohort's declared scale (r2_identify.info_scale: per-coordinate RMS of the schedule-centred states), which is not
inflated by F-independent coordinates (blank-only convolution histories, constant key/value entries, uncentred offsets). The noisy bits are
a different channel from the answers' (noise is added to the state, the answers are computed noiselessly), so they are not bounded below by
the answer bits; the noiseless state bits are (data processing; also checked as: every state cell has one answer tuple).

  CUBLAS_WORKSPACE_CONFIG=:4096:8 python3 -B analysis/additional/17_four_family_states.py [--device cuda] [--mc 4096]   (repository root, raw/ in place)
Outputs: out/four-family-states/{four_family_bits.csv,summary.json}; the shipped copy is data/results/four_family_states/
"""
import argparse
import csv
import itertools
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]   # repository root
CODE = ROOT / "code/memory-channel/distilled-echo/06-r2-tagged"
RAW = ROOT / "raw/spreading-students"   # RAW.md
ACQ = ROOT / "code/r2-audit/acquisition.json"
SEED_CSV = ROOT / "data/results/11_pilot_seed.csv"
OUT = ROOT / "out/four-family-states"   # shipped copy: data/results/four_family_states/
sys.path.insert(0, str(CODE))
import r2_adapt as AD  # noqa: E402
import r2_models as M  # noqa: E402
import r2_source as SRC  # noqa: E402

SEED, TAG = 5000, "pilot"
FAMILIES = {"lstm": 2000, "kda": 2000, "selective_ssm": 1000, "transformer": 2000}     # final saved step of the original pilot
ARMS = {"intact": "ACQ|OFF-ext|T-intact|R-intact", "cleared": "ACQ|OFF-ext|T-memoryless|R-intact"}
L, D = 4, AD.D_PRIMARY                                                                  # 4 writes, 8 blanks
EPS, RES, ETA = 0.1, 1e-4, 0.1
TABLES = torch.tensor(list(itertools.product(range(4), repeat=4)))                     # (256, 4) symbols in slot order
PERMS = list(itertools.permutations(range(4)))
SCHEDULES = [(b, P) for b in range(SRC.NBANK) for P in PERMS]                           # 96 public schedules


def bsc_matrix():
    b = SRC.symbol_bits(TABLES, 2).reshape(256, 8)
    d = (b[:, None, :] != b[None, :, :]).sum(-1).double()
    return EPS ** d * (1 - EPS) ** (8 - d)                                             # rows F, columns G


PGF = bsc_matrix()


def H(p):
    p = p[p > 0]
    return float(-(p * p.log2()).sum())


def cells(x):
    _, inv = torch.unique(torch.round(x.reshape(x.shape[0], -1).double() / RES), dim=0, return_inverse=True)
    return inv


def info_through_G(lbl):
    """I(F; c(G)) with F uniform, G ~ BSC(F), c a deterministic function of G (analyze_chain.info_through_G)."""
    n = int(lbl.max()) + 1
    Mx = torch.zeros(256, n, dtype=torch.float64).index_add_(1, lbl, PGF)
    return H(Mx.mean(0)) - sum(H(Mx[f]) for f in range(256)) / 256


def load_net(family, step, arm, dev):
    s = torch.load(RAW / family / f"students-{family}-step{step}.pt", map_location="cpu", weights_only=False)
    slots = [tuple(x) for x in s["slots"]]
    i = slots.index((SEED, ARMS[arm]))
    return M.Stack.stack(family, [{k: v[i] for k, v in s["params"].items()}], dev), i


def schedule_episodes(bank, perm, dev):
    """The 256 observed tables G of one public schedule, as the student's input (flips folded into F = G; declared p = 0.1)."""
    n = 256
    ep = SRC.Episodes(fam=torch.zeros(n, dtype=torch.long), addr=(bank * SRC.BANK + torch.arange(4)).expand(n, 4).clone(),
                      k=torch.full((n, 4), 2), F=TABLES.clone(), order=torch.tensor(perm).expand(n, 4).clone(),
                      qorder=torch.arange(4).expand(n, 4).clone(), flips=torch.zeros(n, 4, SRC.KMAX, dtype=torch.bool),
                      p=torch.full((n,), EPS))
    ep["ls_row"], ep["amp"] = SEED % 4, torch.ones(n)
    return SRC.to(ep, dev)


def flat_state(full):
    parts = [v[0].reshape(v.shape[1], -1) for k, v in sorted(full.items()) if torch.is_tensor(v)]
    return torch.cat(parts, -1).double().cpu(), {k: list(v.shape[2:]) for k, v in sorted(full.items()) if torch.is_tensor(v)}


@torch.no_grad()
def run_schedule(nets, ep, E):
    dev = ep["F"].device
    f = SRC.episode_fields(ep, D, torch.zeros(256, L, dtype=torch.long, device=dev), "noisy")[None]
    pre = M.port(f[:, :, :L + D], E)
    cap = nets.capture_state(pre)
    state, layout = flat_state(cap["full"])
    toks, _, _ = M.rollout(nets, pre, f[:, :, L + D:], E, SRC.answer_mask(ep)[None], "greedy")
    return state, cap["emitted"][0].double().cpu(), toks[0].cpu(), cap["complete"], cap["missing"], layout


def uncentred_scale(hs):
    """analyze_chain's label-free scale: RMS of all state coordinates over all schedules (uncentred)."""
    return float(torch.cat(hs).pow(2).mean().sqrt())


def centred_scale(hs):
    """r2_identify.info_scale: per-coordinate RMS of the schedule-centred states, with the schedule means' degrees of freedom removed."""
    ss = sum(float((h - h.mean(0)).pow(2).sum()) for h in hs)
    n = sum(h.shape[0] for h in hs)
    return math.sqrt(ss / ((n - len(hs)) * hs[0].shape[1]))


def noisy_bits(hs, s, mc, dev="cpu"):
    """analyze_chain.noisy_bits with the student's evidence through G, at scale s; returns (bits, Monte Carlo standard error). float64 on
    CPU (the vendored batch-invariant CUDA matmul has no float64 kernel). Codewords are translated by their schedule mean before the
    distances (translation-invariant; avoids cancellation from large uncentred offsets). Common random numbers across calls."""
    gen = torch.Generator().manual_seed(20261115)
    pgf = PGF.to(dev)
    means, vars_ = [], []
    for h in hs:
        mu = ((h - h.mean(0)) / s).to(dev)
        F = torch.randint(0, 256, (mc,), generator=gen)
        G = torch.multinomial(PGF[F], 1, generator=gen)[:, 0]
        z = mu[G.to(dev)] + ETA * torch.randn(mc, mu.shape[1], generator=gen, dtype=torch.float64).to(dev)
        d2 = (z * z).sum(1, keepdim=True) - 2 * z @ mu.T + (mu * mu).sum(1)[None]
        ll = -d2 / (2 * ETA ** 2)
        lik = (ll - ll.max(1, keepdim=True).values).exp()
        post = lik @ pgf.T
        post = post / post.sum(1, keepdim=True)
        Hs = -(post * post.clamp_min(1e-300).log2()).sum(1)
        means.append(float(Hs.mean()))
        vars_.append(float(Hs.var()))
    n = len(hs)
    return 8 - sum(means) / n, math.sqrt(sum(v / mc for v in vars_)) / n


@torch.no_grad()
def replay_eval_bank(nets, family, step, slot, E, dev):
    """Greedy answers on the recorded L4mix evaluation bank (the original stream), compared with the saved eval tensors."""
    eb = AD.eval_banks(TAG, SEED, 1024, 0)["L4mix"]
    rec = torch.load(RAW / family / f"eval-{family}-step{step}.pt", mmap=True, map_location="cpu", weights_only=True)
    if [tuple(x) for x in rec["slots"]][slot] != (SEED, ARMS["intact"] if slot == 28 else ARMS["cleared"]):
        raise ValueError("slot mismatch")
    r = {k: rec["eval"][f"L4mix/own/{k}"][slot] for k in ("truth", "greedy", "source_family", "address")}
    truth = SRC.truth_in_query_order(eb)
    if not (torch.equal(truth, r["truth"].long()) and torch.equal(eb["fam"], r["source_family"].long())
            and torch.equal(eb["addr"].gather(1, eb["qorder"]), r["address"].long())):
        raise ValueError("regenerated evaluation bank differs from the recorded one")
    ep = SRC.to(eb, dev)
    greedy = []
    for c in range(0, 1024, 256):
        e = SRC.take(ep, torch.arange(c, c + 256, device=dev))
        f = SRC.episode_fields(e, D, SRC.truth_in_query_order(e), "noisy")[None]
        g, _, _ = M.rollout(nets, M.port(f[:, :, :L + D], E), f[:, :, L + D:], E, SRC.answer_mask(e)[None], "greedy")
        greedy.append(g[0].cpu())
    greedy = torch.cat(greedy)
    s1 = eb["fam"] == 0
    return dict(replay_acc=float((greedy == truth)[s1].float().mean()), recorded_acc=float((r["greedy"].long() == truth)[s1].float().mean()),
                greedy_match=float((greedy == r["greedy"].long()).float().mean()), n_s1=int(s1.sum()))


def recorded_references():
    acq = json.loads(ACQ.read_text())["families"]
    seed = {}
    with SEED_CSV.open() as fh:
        for row in csv.DictReader(fh):
            if row["seed"] == str(SEED) and row["source"] == "equal":
                seed[(row["family"], int(row["updates"]), row["arm"])] = float(row["accuracy_percent"]) / 100
    return acq, seed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mc", type=int, default=4096, help="Monte Carlo samples per public schedule for the noisy state bits")
    ap.add_argument("--families", nargs="*", default=list(FAMILIES))
    a = ap.parse_args()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    dev = a.device
    E = SRC.port_matrix().to(dev)
    h2 = -(EPS * math.log2(EPS) + (1 - EPS) * math.log2(1 - EPS))
    ceiling = 8 * (1 - h2)
    acq, seed_csv = recorded_references()
    rows, layouts = [], {}
    for family in a.families:
        step = FAMILIES[family]
        for arm in ARMS:
            t0 = time.perf_counter()
            nets, slot = load_net(family, step, arm, dev)
            st, em, ans, complete, missing = [], [], [], True, []
            for bank, perm in SCHEDULES:
                s_, e_, a_, c_, m_, layouts[family] = run_schedule(nets, schedule_episodes(bank, perm, dev), E)
                st.append(s_), em.append(e_), ans.append(a_)
                complete &= c_
                missing = sorted(set(missing) | set(m_))
            lab_s, lab_e, lab_a = [cells(x) for x in st], [cells(x) for x in em], [cells(x) for x in ans]
            # answers must be a function of the captured state (the read point holds everything the answers use)
            refines = all(bool((torch.zeros(int(ls.max()) + 1, dtype=torch.long).scatter_reduce(0, ls, la, "amax", include_self=False)[ls]
                                == la).all()) for ls, la in zip(lab_s, lab_a))
            correct = [((x[:, None, :] == TABLES[None, :, :]).double().mean(-1)) for x in ans]       # (G, F) per-tag correct fraction
            pop_acc = sum(float((PGF * c.T).sum()) / 256 for c in correct) / len(correct)
            sn, sn_se = noisy_bits(st, uncentred_scale(st), a.mc)
            sc, sc_se = noisy_bits(st, centred_scale(st), a.mc)
            en, en_se = noisy_bits(em, uncentred_scale(em), a.mc)
            ec, ec_se = noisy_bits(em, centred_scale(em), a.mc)
            rep = replay_eval_bank(nets, family, step, slot, E, dev)
            name = "intact" if arm == "intact" else "cleared"
            row = dict(family=family, step=step, arm=arm, slot=ARMS[arm], ceiling=ceiling,
                       state_bits_exact=sum(info_through_G(x) for x in lab_s) / len(lab_s),
                       state_bits_noisy=sn, state_bits_noisy_mc_se=sn_se, state_bits_noisy_centred=sc, state_bits_noisy_centred_mc_se=sc_se,
                       state_centred_energy_share=(centred_scale(st) / uncentred_scale(st)) ** 2,
                       emitted_bits_exact=sum(info_through_G(x) for x in lab_e) / len(lab_e),
                       emitted_bits_noisy=en, emitted_bits_noisy_mc_se=en_se, emitted_bits_noisy_centred=ec, emitted_bits_noisy_centred_mc_se=ec_se,
                       answer_bits_exact=sum(info_through_G(x) for x in lab_a) / len(lab_a),
                       state_cells_mean=sum(int(x.max()) + 1 for x in lab_s) / len(lab_s),
                       answer_cells_mean=sum(int(x.max()) + 1 for x in lab_a) / len(lab_a),
                       state_dim=st[0].shape[1], emitted_dim=em[0].shape[1], state_complete=complete, state_missing=";".join(missing),
                       answers_function_of_state=refines, population_accuracy=pop_acc,
                       replay_accuracy_S1=rep["replay_acc"], recorded_accuracy_S1_evalfile=rep["recorded_acc"],
                       recorded_accuracy_acquisition_json=acq[family][str(step)][name]["point"],
                       recorded_ci_lo=acq[family][str(step)][name]["lo"], recorded_ci_hi=acq[family][str(step)][name]["hi"],
                       seed5000_tenseed_csv=seed_csv.get((family, step, name), float("nan")),
                       greedy_match_recorded=rep["greedy_match"], n_eval_S1=rep["n_s1"], mc_per_schedule=a.mc,
                       seconds=time.perf_counter() - t0)
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            del nets
    with (OUT / "four_family_bits.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)
    checks = dict(accuracy_replay_equals_recorded=all(abs(r["replay_accuracy_S1"] - r["recorded_accuracy_acquisition_json"]) < 1e-6 for r in rows),
                  state_bits_ge_answer_bits_exact=all(r["state_bits_exact"] >= r["answer_bits_exact"] - 1e-12 for r in rows),
                  noisy_state_bits_ge_answer_bits_uncentred=[r["state_bits_noisy"] >= r["answer_bits_exact"] for r in rows],
                  noisy_state_bits_ge_answer_bits_centred=[r["state_bits_noisy_centred"] >= r["answer_bits_exact"] for r in rows],
                  answers_function_of_state=all(r["answers_function_of_state"] for r in rows),
                  population_accuracy_in_recorded_ci=[r["recorded_ci_lo"] <= r["population_accuracy"] <= r["recorded_ci_hi"] for r in rows])
    (OUT / "summary.json").write_text(json.dumps(dict(
        definitions=dict(F="4 x 2-bit payload symbols of one bank (S1, L=4), uniform", G="student view: BSC(0.1) per payload bit",
                         Pi="bank (4) x write order (24), uniform; family, p, d=8, ascending query order fixed",
                         read_point="after 4 writes and 8 blanks, before the first query",
                         state="full memory via Nets.capture_state", noisy=f"eta={ETA} relative to the uncentred RMS of all states",
                         resolution=RES), ceiling_bits=ceiling, state_layouts=layouts, checks=checks, rows=rows), indent=1))
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
