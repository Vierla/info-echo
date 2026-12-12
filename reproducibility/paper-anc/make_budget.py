"""Schedule-only budgets against recorded bits (reset-schedule study, recording noise 0.1).

Reads data/4.3-evidence-order/reset-schedules/r2-cloud-20261115/{transmission,reference-transmission}.csv.
The budget is the expected surviving entropy when only the scheduled resets remove information (Table 1).
Writes to paper/figures/data/:
  ladder-<panel>-<family>.csv  x (period index, dodged), mean, lo, hi over the ten networks, for the three panels
                               2bit-d0, 2bit-d8 and graded-d8 at write amplitude 1;
  ladder-budget-<panel>.csv    the budget per period;
  budget-dev.csv               mean |recorded - budget| per family at the schedule's read points (d = 0, 8; amplitude 1)
                               and over all delays and amplitudes (the long delays add the memory's own discharge).
"""
import csv
import collections
from pathlib import Path

root = Path(__file__).resolve().parents[2]
src = root / "data/4.3-evidence-order/reset-schedules/r2-cloud-20261115"
out = root / "paper/figures/data"
PERIODS = ["1", "2", "3", "4", "6", "8", "16", "inf"]
TRAINED = {"gru": -0.30, "lstm": -0.18, "kda": -0.06, "selective_ssm": 0.06, "transformer": 0.18}
REF_DX = 0.30


def budget(period, delay, per_round):
    """Expected surviving entropy: writes at steps 1-4, read `delay` blanks later, reset every `period` steps."""
    if period == "inf":
        return 4 * per_round
    w, end, total = int(period), 4 + delay, 0
    for phase in range(w):
        resets = [t for t in range(1, end + 1) if (t - phase) % w == 0]
        if any(t >= 5 for t in resets):
            continue                      # a reset after the writes erases everything
        inside = [t for t in resets if 2 <= t <= 4]
        total += 5 - max(inside) if inside else 4
    return per_round * total / w


cells = collections.defaultdict(list)     # (family, source, period, delay, amp) -> recorded bits per network
for fn in ("transmission.csv", "reference-transmission.csv"):
    for r in csv.DictReader(open(src / fn)):
        source, amp, delay, sigma = r["scenario"].split("/")
        if sigma != "sigma0.1":
            continue
        fam = r["family"] if r["family"] in TRAINED else "reference"
        cells[(fam, source, r["period"], int(delay[1:]), amp)].append(float(r["observed_bits"]))

PANELS = {"2bit-d0": ("S1", 0, 2.0), "2bit-d8": ("S1", 8, 2.0), "graded-d8": ("S2", 8, 2.5)}
for panel, (source, delay, per_round) in PANELS.items():
    with open(out / f"ladder-budget-{panel}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "budget"])
        for i, p in enumerate(PERIODS):
            w.writerow([i, f"{budget(p, delay, per_round):.4f}"])
    for fam in list(TRAINED) + ["reference"]:
        dx = TRAINED.get(fam, REF_DX)
        with open(out / f"ladder-{panel}-{fam}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x", "mean", "lo", "hi"])
            for i, p in enumerate(PERIODS):
                v = cells.get((fam, source, p, delay, "amp1.0"))
                if v:
                    m = sum(v) / len(v)
                    w.writerow([f"{i + dx:.2f}", f"{m:.4f}", f"{m - min(v):.4f}", f"{max(v) - m:.4f}"])

with open(out / "budget-dev.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["family", "dev_schedule_points", "n_schedule", "dev_all_settings", "n_all"])
    for fam in list(TRAINED) + ["reference"]:
        sched, every = [], []
        for (g, source, p, delay, amp), v in cells.items():
            if g != fam:
                continue
            b = budget(p, delay, 2.0 if source == "S1" else 2.5)
            d = [abs(x - b) for x in v]
            every += d
            if delay in (0, 8) and amp == "amp1.0":
                sched += d
        w.writerow([fam, f"{sum(sched) / len(sched):.4f}", len(sched), f"{sum(every) / len(every):.4f}", len(every)])
print(open(out / "budget-dev.csv").read())
