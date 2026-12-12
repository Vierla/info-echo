"""Six-preparation teaching study figure data (chain, OPD dynamics, losses by age/position, decisions)."""
import csv, collections, json, math, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
M = HERE.parent.parent / "deposit/earlier-experiments/rows/memory-channel-analysis-outputs"
OUT = HERE.parent / "figures" / "data"
def ci(v):
    v = np.asarray(v, float)
    if len(v) != 6:
        raise ValueError("Student intervals here require six independent preparations")
    return v.mean(), 2.570581835636314 * v.std(ddof=1) / math.sqrt(6)
def preparation_ci(records, column):
    """Pool matched arms within a preparation before computing its sampling interval."""
    by_seed = collections.defaultdict(list)
    for record in records:
        by_seed[int(record["seed"])].append(float(record[column]))
    if len(by_seed) != 6:
        raise ValueError(f"Expected six preparations for {column}, got {len(by_seed)}")
    return ci([np.mean(values) for values in by_seed.values()])


def num(x):
    try: return float(x)
    except: return float("nan")
# two readouts
ch = collections.defaultdict(list)
for r in csv.DictReader(open(M / "chain/chain_bits.csv")): ch[r["arm"]].append(r)
with open(OUT / "te-readouts.csv", "w") as f:
    f.write("y,arm,ta,tah,ss,ssh,sa,sah\n")
    for y, arm in [(2, "intact"), (1, "wrong content"), (0, "memoryless")]:
        vals = []
        for col in ("teacher_answers", "student_state_noisy", "student_answers"):
            v = [num(r[col]) for r in ch[arm]]; v = [x for x in v if not math.isnan(x)]
            m, h = ci(v) if v else (0.0, 0.0); vals += [m, h]
        f.write(f"{y},{arm}," + ",".join(f"{x:.3f}" for x in vals) + "\n")
# OPD dynamics
pr = collections.defaultdict(list)
for r in csv.DictReader(open(M / "opd-dynamics/pressure.csv")): pr[r["teacher"]].append(float(r["pressure"]))
with open(OUT / "te-pressure.csv", "w") as f:
    f.write("y,m,h\n")
    for y, t in [(2, "intact"), (1, "memoryless"), (0, "misaligned")]:
        m, h = ci(pr[t]); f.write(f"{y},{m:.3f},{h:.3f}\n")
rd = collections.defaultdict(list)
for r in csv.DictReader(open(M / "opd-dynamics/routing_drift.csv")): rd[r["teacher"]].append(r)
with open(OUT / "te-routing.csv", "w") as f:
    f.write("y,kind,m,lo,hi\n")
    for y, (t, k) in enumerate([("memoryless", "drift"), ("memoryless", "routing"), ("intact", "drift"), ("intact", "routing")]):
        m, h = preparation_ci(rd[t], k); m = -m
        f.write(f"{y},{k},{m:.8f},{m-h:.8f},{m+h:.8f}\n")
# losses by write age and query position
pa = collections.defaultdict(list)
for r in csv.DictReader(open(M / "tagged-r1-analysis/learning_role_age_profiles.csv")): pa[(r["row"], r["step"], r["profile"], int(r["index"]))].append(r)
groups = {"initial": (["F1", "F2", "F3", "F4"], "0"), "intact": (["F1", "F2", "F3", "F4"], "1000"), "labels": (["F9"], "1000"), "cleared": (["F5", "F6", "F7", "F8"], "1000")}
for prof, idxs in (("write_age", [0, 1, 2, 3]), ("query_role", [1, 2, 3, 4])):
    with open(OUT / f"te-{prof}.csv", "w") as f:
        f.write("i," + ",".join(f"{g},{g}h" for g in groups) + "\n")
        for i in idxs:
            parts = []
            for g, (rows, step) in groups.items():
                v = [x for row in rows for x in pa[(row, step, prof, i)]]
                m, h = preparation_ci(v, "nll"); parts.append(f"{m:.4f},{h:.4f}")
            f.write(f"{i}," + ",".join(parts) + "\n")
# decisions: confidence, accuracy, greedy and sampled exact recall
dec = collections.defaultdict(list)
for r in csv.DictReader(open(M / "memory-transmission/student_decisions.csv")): dec[(r["row"], r["step"])].append(r)
arms = [("start", ["F1", "F2", "F3", "F4"], "0"), ("intact", ["F1", "F2", "F3", "F4"], "1000"), ("labels", ["F9"], "1000"), ("cleared", ["F5", "F6", "F7", "F8"], "1000"), ("donor", ["F10"], "1000")]
with open(OUT / "te-decisions.csv", "w") as f:
    f.write("x,arm,conf,confh,acc,acch,greedy,greedyh,sampled,sampledh\n")
    for x, (arm, rows, step) in enumerate(arms):
        R = [r for row in rows for r in dec[(row, step)]]
        vals = []
        for col in ("confidence", "greedy_tag", "greedy_exact", "sampled_exact"):
            m, h = preparation_ci(R, col); vals += [m, h]
        f.write(f"{x},{arm}," + ",".join(f"{v:.4f}" for v in vals) + "\n")
print(open(OUT / "te-readouts.csv").read(), open(OUT / "te-routing.csv").read(), open(OUT / "te-decisions.csv").read(), open(OUT / "te-write_age.csv").read())

# The three intervention panels summarize separate studies and keep their native units.
workspace = HERE.parents[1]
reanalysis = json.loads((M / "channel-reanalysis-20261114/summary.json").read_text())

def interval_table(name, rows):
    with (OUT / f"interventions-{name}.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["y", "mean", "lo", "hi"])
        for y, mean_value, low, high in rows:
            w.writerow([y, mean_value, low, high])

with (workspace / "data/from-replication/results/09_keeping.csv").open() as stream:
    delayed = {r["training"]: r for r in csv.DictReader(stream)
               if r["readout"] == "query-conditioned answers"}
interval_table("delay", [(y, delayed[arm]["accuracy_percent"], delayed[arm]["lo"], delayed[arm]["hi"])
                         for y, arm in enumerate(("NONE", "LATER"))])

signal_rows = []
for y, arm in enumerate(("OFF_OUT", "OUT")):
    cell = reanalysis["stable"][arm]
    signal_rows.append((y, cell["mean"], *cell["ci95"]))
interval_table("signal", signal_rows)

with (M / "memory-transmission/stable_tables.csv").open() as source, (OUT / "interventions-tables.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["seed", "row", "x", "y", "correct"])
    for row in csv.DictReader(source):
        if row["step"] == "1000":
            seed = int(row["seed"]) + 1
            offset = -0.17 if row["row"] in ("C1", "C3") else 0.17
            writer.writerow([seed, row["row"], seed + offset, int(row["teacher"] == "intact"),
                             int(float(row["greedy_table_exact"]))])
