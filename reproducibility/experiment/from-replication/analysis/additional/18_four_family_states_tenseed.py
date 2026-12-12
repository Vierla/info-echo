"""State bits and answer bits of the ten-seed four-family spreading-code students (seeds 5000-5009, 2,000 updates, intact- and
cleared-teacher arms), with the measurement of 17_four_family_states.py unchanged: same task mapping, read point, partition, noise and
scales. Saved checkpoints of 05_pilot_seeds_run.py only: forward passes, no training. Each student's greedy accuracy is replayed on its own
seed's evaluation bank and compared with the recorded endpoint (11_pilot_seed.csv).

  CUBLAS_WORKSPACE_CONFIG=:4096:8 python3 -B analysis/additional/18_four_family_states_tenseed.py --raw <05 output folder> [--device cuda]
Outputs: out/four-family-states-tenseed/{four_family_bits_tenseed.csv,summary.json}; shipped copy data/results/four_family_states/
"""
import argparse
import csv
import importlib.util
import json
import math
import statistics
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ffs", HERE / "17_four_family_states.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)          # main() is guarded; the measurement functions read F.SEED and F.RAW, set per student below
SRC, AD, M = F.SRC, F.AD, F.M

SEEDS = list(range(5000, 5010))
STEP = 2000
OUT = F.ROOT / "out/four-family-states-tenseed"


def load_net(family, seed, arm, dev):
    s = torch.load(F.RAW / family / f"students-{family}-step{STEP}.pt", map_location="cpu", weights_only=False)
    slots = [tuple(x) for x in s["slots"]]
    i = slots.index((seed, F.ARMS[arm]))
    return M.Stack.stack(family, [{k: v[i] for k, v in s["params"].items()}], dev), i


@torch.no_grad()
def replay(nets, family, seed, slot, arm, E, dev):
    eb = AD.eval_banks(F.TAG, seed, 1024, 0)["L4mix"]
    rec = torch.load(F.RAW / family / f"eval-{family}-step{STEP}.pt", mmap=True, map_location="cpu", weights_only=True)
    if tuple(rec["slots"][slot]) != (seed, F.ARMS[arm]):
        raise ValueError("slot mismatch")
    r = {k: rec["eval"][f"L4mix/own/{k}"][slot] for k in ("truth", "greedy")}
    truth = SRC.truth_in_query_order(eb)
    if not torch.equal(truth, r["truth"].long()):
        raise ValueError("regenerated evaluation bank differs from the recorded one")
    ep = SRC.to(eb, dev)
    greedy = []
    for c in range(0, 1024, 256):
        e = SRC.take(ep, torch.arange(c, c + 256, device=dev))
        f = SRC.episode_fields(e, F.D, SRC.truth_in_query_order(e), "noisy")[None]
        g, _, _ = M.rollout(nets, M.port(f[:, :, :F.L + F.D], E), f[:, :, F.L + F.D:], E, SRC.answer_mask(e)[None], "greedy")
        greedy.append(g[0].cpu())
    greedy = torch.cat(greedy)
    s1 = eb["fam"] == 0
    return float((greedy == truth)[s1].float().mean()), float((greedy == r["greedy"].long()).float().mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="output folder of 05_pilot_seeds_run.py (<family>/students-<family>-step2000.pt)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mc", type=int, default=4096)
    ap.add_argument("--families", nargs="*", default=list(F.FAMILIES))
    a = ap.parse_args()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    F.RAW = Path(a.raw)
    OUT.mkdir(parents=True, exist_ok=True)
    dev = a.device
    E = SRC.port_matrix().to(dev)
    h2 = -(F.EPS * math.log2(F.EPS) + (1 - F.EPS) * math.log2(1 - F.EPS))
    ceiling = 8 * (1 - h2)
    rec = {}
    with (F.ROOT / "data/results/11_pilot_seed.csv").open() as fh:
        for row in csv.DictReader(fh):
            if row["source"] == "equal" and int(row["updates"]) == STEP:
                rec[(row["family"], row["arm"], int(row["seed"]))] = float(row["accuracy_percent"]) / 100
    rows = []
    for family in a.families:
        for seed in SEEDS:
            F.SEED = seed
            for arm in F.ARMS:
                t0 = time.perf_counter()
                nets, slot = load_net(family, seed, arm, dev)
                st, ans = [], []
                for bank, perm in F.SCHEDULES:
                    s_, _, a_, _, _, _ = F.run_schedule(nets, F.schedule_episodes(bank, perm, dev), E)
                    st.append(s_), ans.append(a_)
                lab_s, lab_a = [F.cells(x) for x in st], [F.cells(x) for x in ans]
                sn, sn_se = F.noisy_bits(st, F.uncentred_scale(st), a.mc)
                sc, sc_se = F.noisy_bits(st, F.centred_scale(st), a.mc)
                acc, match = replay(nets, family, seed, slot, arm, E, dev)
                row = dict(family=family, seed=seed, step=STEP, arm=arm, ceiling=ceiling,
                           state_bits_exact=sum(F.info_through_G(x) for x in lab_s) / len(lab_s),
                           state_bits_noisy=sn, state_bits_noisy_mc_se=sn_se, state_bits_noisy_centred=sc, state_bits_noisy_centred_mc_se=sc_se,
                           answer_bits_exact=sum(F.info_through_G(x) for x in lab_a) / len(lab_a),
                           replay_accuracy_S1=acc, recorded_accuracy_S1=rec.get((family, arm, seed), float("nan")), greedy_match_recorded=match,
                           seconds=time.perf_counter() - t0)
                rows.append(row)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
                del nets
    with (OUT / "four_family_bits_tenseed.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)
    summary = {}
    for family in a.families:
        for arm in F.ARMS:
            g = [r for r in rows if r["family"] == family and r["arm"] == arm]
            summary[f"{family}/{arm}"] = {k: dict(mean=statistics.fmean(r[k] for r in g), min=min(r[k] for r in g), max=max(r[k] for r in g))
                                          for k in ("state_bits_exact", "state_bits_noisy", "state_bits_noisy_centred", "answer_bits_exact",
                                                    "replay_accuracy_S1")}
    checks = dict(replay_equals_recorded=all(abs(r["replay_accuracy_S1"] - r["recorded_accuracy_S1"]) < 1e-6 for r in rows),
                  state_bits_ge_answer_bits_exact=all(r["state_bits_exact"] >= r["answer_bits_exact"] - 1e-12 for r in rows))
    (OUT / "summary.json").write_text(json.dumps(dict(ceiling_bits=ceiling, seeds=SEEDS, step=STEP, checks=checks, by_arm=summary, rows=rows),
                                                 indent=1))
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
