"""Tables computed from the published rows only.

--data: the repository's data/ folder. Writes
  09_keeping.csv          later-use task: query-conditioned answers and a same-state linear probe, trained and frozen bodies, paired differences
  09_slopes.csv           snapshot gain against the memory's ramp: through-origin slope, and slope with a free intercept, per setting
  09_objectives.csv       trained minus frozen body and outcome R2 by training target
  09_poisson.csv          per-seed slopes and centred R2, and the fit to seed-mean curves
  09_world_slopes.csv     fixed-receiver slopes for every world and horizon (4, 8, 16, 32 rounds)
  09_discharge.csv        session-bit accuracy over delay for every network, objective, input and readout
  09_insitu.csv           in-place switch accuracies with 95% intervals (the printed figure has none)
"""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

import tagged_lib as T

a = T.arguments(__doc__).parse_args()
Q, L = Path(a.data) / "rows/gaussian-controls", lambda p: [json.loads(x) for x in open(p)]


def neff(k, al):
    return 0.0 if k == 0 else float(k) if al == 1 else (1 + al) / (1 - al) * (1 - al ** k) / (1 + al ** k)


# ---- keeping
probe, ans = defaultdict(dict), defaultdict(dict)
for r in L(Q / "x-conditions-slice-run3/rows.jsonl"):
    if r["group"] == "later_probe" and r.get("view") == "slice":
        probe[r["mode"]][r["seed"]] = r["acc"]
    if r["group"] == "later" and r.get("view") == "slice" and not r.get("reset"):
        ans[r["mode"]][r["seed"]] = r["acc"]
rows = []
for name, d in (("query-conditioned answers", ans), ("same-state linear probe", probe)):
    for m in d:
        rows.append((name, m, *[100 * v for v in T.t_interval(list(d[m].values()))]))
    if "LATER" in d and "NONE" in d:
        rows.append((name, "LATER - NONE (paired)", *[100 * v for v in T.t_interval([d["LATER"][s] - d["NONE"][s] for s in d["NONE"]])]))
T.write_csv(a.out + "/09_keeping.csv", ["readout", "training", "accuracy_percent", "lo", "hi"], rows)
for r in rows:
    print("keeping  %-28s %-24s %.2f [%.2f, %.2f]" % r)

# ---- slopes with and without intercept; objectives
R5 = L(Path(a.data) / "rows/05-slice-everywhere-run2/rows.jsonl")
D = {(r["memory"], r["alpha"], r["N"], r["k"], r["seed"], r["view"], r["target"]): r for r in R5}
seeds = sorted({r["seed"] for r in R5})
rows = []
for mem in ("linear", "gru", "lstm"):
    for al in (0.5, 0.7, 0.9, 1.0):
        for N in (8, 16):
            for target in ("FEAT", "OUT", "NONE"):
                o, fs, fi = [], [], []
                for s in seeds:
                    x = np.array([neff(k - 1, al) if mem == "linear" else D[mem, al, N, k, s, "slice", "FEAT"]["memory_R"] for k in range(2, N + 1)])
                    y = np.array([D[mem, al, N, k, s, "slice", target]["R_y"] - D[mem, al, N, k, s, "raw_only", target]["R_y"] for k in range(2, N + 1)])
                    o.append((x @ y) / (x @ x))
                    b, c = np.polyfit(x, y, 1)
                    fs.append(b)
                    fi.append(c)
                rows.append((mem, al, N, target, *T.t_interval(o), *T.t_interval(fs), *T.t_interval(fi)))
T.write_csv(a.out + "/09_slopes.csv", ["memory", "alpha", "rounds", "target", "origin_slope", "o_lo", "o_hi", "free_slope", "f_lo", "f_hi", "intercept", "i_lo", "i_hi"], rows)
for mem in ("linear", "gru", "lstm"):
    x = [r for r in rows if r[0] == mem and r[3] == "FEAT"]
    print("slopes   %-6s through origin %.3f | free slope %.3f intercept %.3f (means over eight settings, current-fact receivers)" % (mem, *[np.mean([r[i] for r in x]) for i in (4, 7, 10)]))
S = [(m, al, N) for N in (8, 16) for m in ("linear", "gru", "lstm") for al in (0.5, 0.7, 0.9, 1.0)]
rows = []
for target in ("FEAT", "OUT"):
    for group in ("all", "linear", "gru", "lstm"):
        sel = [z for z in S if group in ("all", z[0])]
        per = [np.mean([100 * (D[(*z, z[2], s, "slice", target)]["acc_y"] - D[(*z, z[2], s, "slice", "NONE")]["acc_y"]) for z in sel]) for s in seeds]
        rows.append(("trained minus frozen body, accuracy points", target, group, *T.t_interval(per)))
for target in ("OUT", "FEAT", "NONE"):
    m = [np.mean([D[(*z, z[2], s, "slice", target)]["conclusion_R2"] for s in seeds]) for z in S]
    rows.append(("R2 for the outcome at the final round, setting means", target, "range", np.mean(m), min(m), max(m)))
T.write_csv(a.out + "/09_objectives.csv", ["quantity", "training_target", "group", "value", "lo_or_min", "hi_or_max"], rows)
for r in rows:
    print("objective %-52s %-5s %-7s %.4f [%.4f, %.4f]" % r)

# ---- Poisson
X = {(r["task"], r["cell"], r.get("kind"), r.get("target"), r["seed"], r["k"]): r for r in L(Q / "x-tasks-slice-cuda-v1/rows.jsonl")}
rows = []
for kind in ("leaky", "gru"):
    sl, r2, mx, my = [], [], np.zeros(7), np.zeros(7)
    for s in range(10):
        x = np.array([X["clicks", "memory_linear", kind, None, s, k]["equivalent_bins"] for k in range(2, 9)])
        raw = [X["clicks", "raw_only_reference", kind, "FEAT", s, k]["equivalent_bins"] for k in range(2, 9)]
        y = np.array([X["clicks", "without_outcome", kind, "FEAT", s, k]["equivalent_bins"] for k in range(2, 9)]) - np.array(raw)
        b = (x @ y) / (x @ x)
        sl.append(b)
        r2.append(1 - ((y - b * x) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        mx, my = mx + x / 10, my + y / 10
    b = (mx @ my) / (mx @ mx)
    rows.append((kind, np.mean(sl), np.mean(r2), b, 1 - ((my - b * mx) ** 2).sum() / ((my - my.mean()) ** 2).sum()))
    print("poisson  %-6s per-seed slope %.4f R2 %.4f | seed-mean curve slope %.4f R2 %.4f" % rows[-1])
T.write_csv(a.out + "/09_poisson.csv", ["memory", "mean_seed_slope", "mean_seed_R2", "seed_mean_curve_slope", "seed_mean_curve_R2"], rows)

# ---- worlds
W = L(Q / "x-world-slice-run2/rows.jsonl")
Dw = {(r["config_id"], r["seed"], r["k"], r["cell"]): r for r in W}
par = {r["config_id"]: (r["a"], r["d"], r["L"], r["lam"], r["alpha"]) for r in W}
rows = []
for N in (4, 8, 16, 32):
    ks = [k for k in (2, 3, 4, 8, 16, 32) if k <= N]
    for c in sorted(par):
        v = []
        for s in range(10):
            x = np.array([Dw[c, s, k, "without_outcome"]["theory_R"] - 1 for k in ks])
            y = np.array([Dw[c, s, k, "without_outcome"]["R_probe"] - Dw[c, s, k, "raw_only_reference"]["R_probe"] for k in ks])
            v.append((x @ y) / (x @ x))
        rows.append((N, c, *par[c], *T.t_interval(v)))
T.write_csv(a.out + "/09_world_slopes.csv", ["horizon", "config", "strength", "dimension", "tokens_per_round", "fact_strength", "alpha", "slope", "lo", "hi"], rows)
for N in (4, 8, 16, 32):
    v = [r[7] for r in rows if r[0] == N]
    print("worlds   horizon %2d slopes %.4f - %.4f" % (N, min(v), max(v)))

# ---- discharge and in-place switch
g = defaultdict(list)
for r in L(Q / "x-discharge-cuda10-v1/rows.jsonl"):
    if r["record"] == "student" and r["target"] == "y":
        g[r["kind"], r["arm"], r["objective"], r["mode"], r["delay"], "refitted"].append(r["acc"])
        g[r["kind"], r["arm"], r["objective"], r["mode"], r["delay"], "fixed"].append(r["fixed_acc"])
T.write_csv(a.out + "/09_discharge.csv", ["network", "arm", "objective", "input", "delay", "readout", "n", "accuracy", "lo", "hi"],
            [(*k, len(v), *(T.t_interval(v) if len(v) > 1 and np.std(v) > 0 else (np.mean(v),) * 3)) for k, v in sorted(g.items())])
rows, per = [], defaultdict(lambda: defaultdict(list))
for r in L(Q / "x-insitu/rows.jsonl"):
    if r["suite"] == "main" and r["metric"] == "endpoint":
        key = tuple(str(r.get(x)) for x in ("kind", "view", "control", "trained"))
        per[key][r["seed"]].append(r["y_acc"])
for k, s in sorted(per.items()):
    v = [np.mean(x) for x in s.values()]                                   # one value per seed
    rows.append((*k, len(v), np.mean([len(x) for x in s.values()]), *(T.t_interval(v) if len(v) > 1 and np.std(v) > 0 else (np.mean(v),) * 3)))
T.write_csv(a.out + "/09_insitu.csv", ["kind", "view", "control", "trained", "n_seeds", "rows_per_seed", "accuracy", "lo", "hi"], rows)
print("discharge rows", sum(1 for _ in open(a.out + "/09_discharge.csv")) - 1, "in-place rows", sum(1 for _ in open(a.out + "/09_insitu.csv")) - 1)
