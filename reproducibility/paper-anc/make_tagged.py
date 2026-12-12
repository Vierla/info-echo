"""Shared-coordinate producer figure data (160 frozen producers). Writes figures/data/tg-*."""
import csv, pathlib, collections
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
A = HERE.parent.parent / "deposit/earlier-experiments/rows/memory-channel-analysis-outputs"
OUT = HERE.parent / "figures" / "data"
ORDER = [("leaky", "alpha0.5", r"Linear $\alpha=0.5$"), ("leaky", "alpha0.7", r"Linear $\alpha=0.7$"), ("leaky", "alpha0.9", r"Linear $\alpha=0.9$"),
         ("leaky", "alpha1.0", "Summation"), ("uniform", "fixed", "Uniform average"), ("decay_bank", "fixed", "Decay bank"),
         ("hebbian", "random", "Hebbian random"), ("hebbian", "trained", "Hebbian trained"), ("kda", "random", "KDA random"),
         ("kda", "trained", "KDA trained"), ("selective_ssm", "random", "Selective SSM random"), ("selective_ssm", "trained", "Selective SSM trained"),
         ("attention", "random", "Attention random"), ("attention", "trained", "Attention trained"), ("gru", "N8-alpha1.0", "GRU"), ("lstm", "N8-alpha1.0", "LSTM")]

def load(path):
    d = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        d[(r["family"], r["variant"])].append(r)
    return d

def main():
    pa = load(A / "channel/per_age_bits.csv")
    ident = collections.defaultdict(list)
    for r in csv.DictReader(open(A / "tagged-r1-analysis/identification_all_conditions.csv")):
        ident[(r["family"], r["variant"], int(r["delay"]), float(r["sigma"]))].append(r)
    # One point per frozen producer at the same read time and noise as the age profiles.
    with open(OUT / "tg-paired-endpoints.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["family", "variant", "seed", "cleared", "running"])
        for family, variant, _ in ORDER:
            values = ident[(family, variant, 4, 0.1)]
            if len(values) != 10:
                raise ValueError(f"Expected ten paired endpoints for {family}, {variant}")
            for row in values:
                writer.writerow([family, variant, row["seed"], row["write_reset"], row["observed"]])
    n = len(ORDER)
    # per-write heatmaps (row 0 at top -> y = n-1-idx)
    with open(OUT / "tg-perwrite.dat", "w") as f, open(OUT / "tg-perwrite-reset.dat", "w") as g:
        f.write("x y v\n"); g.write("x y v\n")
        for idx, (fa, va, _) in enumerate(ORDER):
            rs = pa[(fa, va)]
            for a in range(1, 5):
                f.write(f"{a} {n-1-idx} {np.mean([float(r[f'memory_age{a}']) for r in rs]):.3f}\n")
                g.write(f"{a} {n-1-idx} {np.mean([float(r[f'reset_age{a}']) for r in rs]):.3f}\n")
            f.write("\n"); g.write("\n")
    # noise x delay heatmaps (v1.0 Fig 42)
    for sig in (0.1, 0.2):
        with open(OUT / f"tg-noise-s{int(sig*10)}.dat", "w") as f:
            f.write("x y v\n")
            for idx, (fa, va, _) in enumerate(ORDER):
                for j, d in enumerate((0, 4, 8)):
                    f.write(f"{j} {n-1-idx} {np.mean([float(r['observed']) for r in ident[(fa, va, d, sig)]]):.3f}\n")
                f.write("\n")
    # joint bits vs delay for selected variants
    with open(OUT / "tg-joint-delay.csv", "w") as f:
        f.write("d," + ",".join(f"v{i}" for i in range(n)) + "\n")
        for d in (0, 4, 8):
            f.write(f"{d}," + ",".join(f"{np.mean([float(r['observed']) for r in ident[(fa, va, d, 0.1)]]):.3f}" for fa, va, _ in ORDER) + "\n")
    # lollipop: running noisy (d4, .1), cleared noisy, noiseless running / cleared
    with open(OUT / "tg-lolli.csv", "w") as f:
        f.write("y,run,clear,nl_run,nl_clear\n")
        for idx, (fa, va, _) in enumerate(ORDER):
            rs = pa[(fa, va)]
            f.write(f"{n-1-idx},{np.mean([float(r['joint_d4']) for r in rs]):.3f},{np.mean([float(r['reset_age4'])+float(r['reset_age3'])+float(r['reset_age2'])+float(r['reset_age1']) for r in rs]):.3f},"
                    f"{np.mean([float(r['noiseless_memory']) for r in rs]):.3f},{np.mean([float(r['noiseless_reset']) for r in rs]):.3f}\n")
    open(OUT / "tg-names.tex", "w").write(",".join("{" + nm + "}" for _, _, nm in reversed(ORDER)))

if __name__ == "__main__":
    main()
