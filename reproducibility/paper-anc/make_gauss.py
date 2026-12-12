"""Gaussian snapshot figure data from deposit rows (numpy only). Writes figures/data/gs-*.csv"""
import json, pathlib, collections, math
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
ROWS = HERE.parent.parent / "deposit/earlier-experiments/rows/05-slice-everywhere-run2/rows.jsonl"
OUT = HERE.parent / "figures" / "data"
T95 = {10: 2.262, 9: 2.306, 6: 2.571}

def ci(v):
    v = np.asarray(v, float); n = len(v); m = v.mean()
    h = T95.get(n, 2.262) * v.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    return m, m - h, m + h

R = collections.defaultdict(list)
for line in open(ROWS):
    r = json.loads(line)
    R[(r["memory"], r["alpha"], r["N"], r["k"], r["view"], r["target"])].append(r)

def rows(mem, a, N, k, view, tgt):
    return sorted(R[(mem, a, N, k, view, tgt)], key=lambda r: r["seed"])

MEMS = ["linear", "gru", "lstm"]

def facts():  # v1.1 Fig 4A: N=8, alpha=.7, read at k=8, facts by rounds before arrival
    for mem in MEMS:
        tr = rows(mem, 0.7, 8, 8, "slice", "FEAT"); fr = rows(mem, 0.7, 8, 8, "slice", "NONE")
        raw = rows(mem, 0.7, 8, 8, "raw_only", "FEAT")
        with open(OUT / f"gs-facts-{mem}.csv", "w") as f:
            f.write("lag,tr,trlo,trhi,frozen,direct,raw,opt\n")
            for lag in range(1, 8):
                i = 7 - lag
                m, lo, hi = ci([100 * r["feature_acc"][i] for r in tr])
                fz = np.mean([100 * r["feature_acc"][i] for r in fr])
                dr = np.mean([100 * r["direct_feature_acc"][i] for r in tr])
                rw = np.mean([100 * r["feature_acc"][i] for r in raw])
                op = (100 * next(o["ideal_bayes_acc"] for o in tr[0]["onion_reference"] if o["lag"] == lag)) if mem == "linear" else float("nan")
                f.write(f"{lag},{m:.3f},{lo:.3f},{hi:.3f},{fz:.3f},{dr:.3f},{rw:.3f},{op:.3f}\n")

def ramp(r, mem):
    return r["reference_R"] - 1.0 if mem == "linear" else r["memory_R"]

def ratio():  # v1.1 Fig 4B: slice gain over raw divided by producer ramp, per alpha and N
    for mem in MEMS:
        for N in (8, 16):
            for a in (0.5, 0.7, 0.9, 1.0):
                with open(OUT / f"gs-ratio-{mem}-N{N}-a{int(round(a*10))}.csv", "w") as f:
                    f.write("ramp,ratio\n")
                    for k in range(2, N + 1):
                        sl = rows(mem, a, N, k, "slice", "FEAT"); rw = rows(mem, a, N, k, "raw_only", "FEAT")
                        g = np.mean([s["R_y"] - w["R_y"] for s, w in zip(sl, rw)])
                        rp = np.mean([ramp(s, mem) for s in sl])
                        if rp > 0.05:
                            f.write(f"{rp:.4f},{100*g/rp:.3f}\n")

def scatter():  # v1.0 Fig 11: gain above current round vs ramp, seed means, every round/retention
    for N in (8, 16):
        with open(OUT / f"gs-scatter-N{N}.csv", "w") as f:
            f.write("memflag,ramp,gain\n")
            for j, mem in enumerate(MEMS, 1):
                for a in (0.5, 0.7, 0.9, 1.0):
                    for k in range(2, N + 1):
                        sl = rows(mem, a, N, k, "slice", "FEAT"); rw = rows(mem, a, N, k, "raw_only", "FEAT")
                        f.write(f"{j},{np.mean([ramp(s, mem) for s in sl]):.4f},{np.mean([s['R_y']-w['R_y'] for s, w in zip(sl, rw)]):.4f}\n")

def session16():  # v1.1 Fig 6A: N=16, alpha=.7, every replayed round
    for mem in MEMS:
        with open(OUT / f"gs-session16-{mem}.csv", "w") as f:
            f.write("k,rec,reclo,rechi,frozen,direct,raw,ramp1,diff,difflo,diffhi\n")
            for k in range(1, 17):
                tr = rows(mem, 0.7, 16, k, "slice", "FEAT"); fr = rows(mem, 0.7, 16, k, "slice", "NONE")
                rw = rows(mem, 0.7, 16, k, "raw_only", "FEAT")
                m, lo, hi = ci([r["R_y"] for r in tr])
                d, dlo, dhi = ci([r["R_y"] - r["direct_R_y"] for r in tr])
                f.write(f"{k},{m:.4f},{lo:.4f},{hi:.4f},{np.mean([r['R_y'] for r in fr]):.4f},"
                        f"{np.mean([r['direct_R_y'] for r in tr]):.4f},{np.mean([r['R_y'] for r in rw]):.4f},"
                        f"{np.mean([1+ramp(r, mem) for r in tr]):.4f},{d:.4f},{dlo:.4f},{dhi:.4f}\n")

def triangle():  # v1.0 Fig 24 / v1.1 Fig 6B: fact i decoded at read round k (N=16, alpha=.7)
    for mem in MEMS:
        with open(OUT / f"gs-tri-{mem}.dat", "w") as f:
            f.write("i k acc\n")
            for k in range(1, 17):
                tr = rows(mem, 0.7, 16, k, "slice", "FEAT")
                for i in range(1, 17):
                    if i <= k:
                        f.write(f"{i} {k} {100 * np.mean([r['feature_acc'][i - 1] for r in tr]):.3f}\n")

def age16():  # v1.1 Fig 6C: final snapshot (k=16), accuracy by fact age, and minus producer
    for mem in MEMS:
        tr = rows(mem, 0.7, 16, 16, "slice", "FEAT"); rw = rows(mem, 0.7, 16, 16, "raw_only", "FEAT")
        with open(OUT / f"gs-age16-{mem}.csv", "w") as f:
            f.write("age,rec,reclo,rechi,direct,raw,producer,diff,difflo,diffhi\n")
            for age in range(1, 16):
                i = 15 - age
                m, lo, hi = ci([100 * r["feature_acc"][i] for r in tr])
                prod = [100 * r["memory_feature_acc"][i] if r["memory_feature_acc"] else 100 * r["direct_feature_acc"][i] for r in tr]
                d, dlo, dhi = ci([100 * r["feature_acc"][i] - p for r, p in zip(tr, prod)])
                f.write(f"{age},{m:.3f},{lo:.3f},{hi:.3f},{100*np.mean([r['direct_feature_acc'][i] for r in tr]):.3f},"
                        f"{100*np.mean([r['feature_acc'][i] for r in rw]):.3f},{np.mean(prod):.3f},{d:.3f},{dlo:.3f},{dhi:.3f}\n")

def exchange():  # v1.0 Fig 23: outcome-inclusive route at N=8, k=8 against retention
    with open(OUT / "gs-exchange.csv", "w") as f:
        f.write("alpha,decoder,receiver,slice_dec,slice_rec\n")
        for a in (0.5, 0.7, 0.9, 1.0):
            wo = rows("linear", a, 8, 8, "with_outcome", "FEAT"); sl = rows("linear", a, 8, 8, "slice", "FEAT")
            f.write(f"{a},{np.mean([r['direct_R_y'] for r in wo]):.4f},{np.mean([r['R_y'] for r in wo]):.4f},"
                    f"{np.mean([r['direct_R_y'] for r in sl]):.4f},{np.mean([r['R_y'] for r in sl]):.4f}\n")
    with open(OUT / "gs-exchange-curve.csv", "w") as f:
        f.write("alpha,pred\n")
        for a in np.linspace(0.45, 1.0, 56):
            neff = 7.0 if a >= 0.999 else (1 + a) / (1 - a) * (1 - a**7) / (1 + a**7)
            f.write(f"{a:.4f},{1+neff:.4f}\n")


CR = HERE.parent.parent / "deposit/earlier-experiments/evidence-bundle-2026-11-18/paper/generated/channel-reanalysis-20261114"

def families():  # v1.1 Fig 7: slice gain vs decoded producer evidence across memory families (seed means per round)
    import csv
    acc = collections.defaultdict(list)
    for r in csv.DictReader(open(CR / "architecture_transfer_points.csv")):
        acc[(r["kind"], r["mode"], int(r["k"]))].append((float(r["memory_R"]), float(r["gain_R"])))
    for (kind, mode) in sorted({(a, b) for a, b, _ in acc}):
        with open(OUT / f"gs-fam-{kind}-{mode}.csv", "w") as f:
            f.write("k,ev,gain,ratio\n")
            for k in range(2, 9):
                v = np.array(acc[(kind, mode, k)]); ev, g = v.mean(0)
                f.write(f"{k},{ev:.4f},{g:.4f},{100*g/ev if ev > 0.05 else float('nan'):.3f}\n")


def onion():  # v1.1 Fig 8: final-round fact probe by age, every producer, retention and length
    for mem in MEMS:
        for N in (8, 16):
            for a in (0.5, 0.7, 0.9, 1.0):
                tr = rows(mem, a, N, N, "slice", "FEAT")
                with open(OUT / f"gs-onion-{mem}-N{N}-a{int(round(a*10))}.csv", "w") as f:
                    f.write("age,acc,lo,hi\n")
                    for age in range(1, N):
                        m, lo, hi = ci([100 * r["feature_acc"][N - 1 - age] for r in tr])
                        f.write(f"{age},{m:.3f},{lo:.3f},{hi:.3f}\n")

def bounds():  # v1.1 Fig 9: simultaneous lower bounds by age (mean of ten pipelines) and per-pipeline sums
    import csv
    b = collections.defaultdict(list); sums = collections.defaultdict(float)
    for r in csv.DictReader(open(CR / "historical_fact_information_bounds.csv")):
        if int(r["N"]) == 8 and abs(float(r["alpha"]) - 0.7) < 1e-9:
            v = max(0.0, float(r["information_lower_bits"]))
            b[(r["memory"], int(r["lag"]))].append(v); sums[(r["memory"], int(r["seed"]))] += v
    with open(OUT / "gs-bounds-age.csv", "w") as f:
        f.write("lag,linear,gru,lstm,llinear,lgru,llstm\n")
        for lag in range(1, 8):
            v = [np.mean(b[(m, lag)]) for m in MEMS]
            f.write(f"{lag}," + ",".join(f"{x:.4f}" for x in v) + "," + ",".join(f"{x:.3f}" if x >= 0.0005 else "~" for x in v) + "\n")
    with open(OUT / "gs-bounds-sum.csv", "w") as f:
        f.write("x,sum,mem\n")
        for j, m in enumerate(MEMS):
            for seed in range(10):
                f.write(f"{j + (seed - 4.5) * 0.035:.3f},{sums[(m, seed)]:.4f},{j}\n")
    for m in MEMS:
        print(m, "mean sum", np.mean([sums[(m, s)] for s in range(10)]))


def neff_surface():  # v1.1 Fig 5: closed-form 1+n_eff(k-1, alpha) and decoded snapshot evidence
    def pred(k, a):
        j = k - 1
        if j <= 0: return 1.0
        if a >= 0.9999: return 1.0 + j
        return 1.0 + (1 + a) / (1 - a) * (1 - a**j) / (1 + a**j)
    with open(OUT / "gs-surface.dat", "w") as f:
        f.write("k a z\n")
        for a in np.linspace(0, 1, 21):
            for k in range(2, 33, 2):
                f.write(f"{k} {a:.3f} {pred(k, a):.4f}\n")
            f.write("\n")
    with open(OUT / "gs-surface-pts.csv", "w") as f:
        f.write("k,a,dec,pred\n")
        for a in (0.5, 0.7, 0.9, 1.0):
            for k in range(2, 17):
                d = np.mean([r["direct_R_y"] for r in rows("linear", a, 16, k, "slice", "FEAT")])
                f.write(f"{k},{a},{d:.4f},{pred(k, a):.4f}\n")
    with open(OUT / "gs-sections.csv", "w") as f:
        f.write("a,k4,k8,k16,k32\n")
        for a in np.linspace(0, 1, 51):
            f.write(f"{a:.3f}," + ",".join(f"{pred(k, a):.4f}" for k in (4, 8, 16, 32)) + "\n")
    with open(OUT / "gs-sections-pts.csv", "w") as f:
        f.write("a,k4,k8,k16\n")
        for a in (0.5, 0.7, 0.9, 1.0):
            f.write(f"{a}," + ",".join(f"{np.mean([r['direct_R_y'] for r in rows('linear', a, 16, k, 'slice', 'FEAT')]):.4f}" for k in (4, 8, 16)) + "\n")


if __name__ == "__main__":
    facts(); ratio(); scatter(); session16(); triangle(); age16(); exchange(); families(); onion(); bounds(); neff_surface()
