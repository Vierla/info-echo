"""Put every kernel test in bits, then ask whether one contraction factor per distillation type explains the output.

Data: data/4.4-controls/all-bit-channels.csv.gz, junction series. Each row (model, arm, seed, update, clock, port, bit)
holds the exact single-bit information JS_bits and the kernel statistics on the same read.

1. Calibration. For each statistic and each port (state: Gaussian kernel; answers: equality kernel), fit a monotone
   (isotonic) map statistic -> exact bits. The map for a row is fitted on the other five seeds (leave-one-seed-out),
   pooled over models, arms, updates, clocks and bits.
2. Contraction. For each model, arm and update, average converted bits over seeds and bits at B4 (state, clock 8) and at
   the output (all four greedy answers, clock 12). Factor c = output / B4. Compare each test's factor with the exact
   factor from JS_bits, across all models, arms and the 20 saved updates (the outer loop).
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/kernel-law"
TESTS = ["MMD2", "JS_kernel_MMD2", "ridge_Pearson", "drmmd", "kale", "population_RBF_or_delta_MMD2",
         "TV", "hellinger2", "pearson_joint_product"]
d = pd.read_csv(ROOT / "data/4.4-controls/all-bit-channels.csv.gz")
d = d[(d.series == "junction") & (d.updates > 0)].copy()

# 1. Leave-one-seed-out isotonic calibration, per statistic and port.
calib = []
for t in TESTS:
    d[t + "_bits"] = np.nan
    for port, g in d.groupby("port"):
        for s in sorted(g.seed.unique()):
            tr, te = g[g.seed != s].dropna(subset=[t]), g[g.seed == s].dropna(subset=[t])
            iso = IsotonicRegression(out_of_bounds="clip").fit(tr[t], tr.JS_bits)
            d.loc[te.index, t + "_bits"] = iso.predict(te[t])
        x = d.loc[g.index].dropna(subset=[t + "_bits"])
        rho = x[[t + "_bits", "JS_bits"]].corr(method="spearman").iloc[0, 1]
        mae = (x[t + "_bits"] - x.JS_bits).abs().mean()
        calib.append(dict(test=t, port=port, rows=len(x), spearman_with_exact=rho, mae_bits=mae))
calib = pd.DataFrame(calib)
calib.to_csv(OUT / "calibration.csv", index=False)

# 2. Contraction factor per model, arm and update.
cols = ["JS_bits"] + [t + "_bits" for t in TESTS]
b4 = d[(d.port == "state") & (d.clock == 8)].groupby(["model", "arm", "updates"])[cols].mean()
out = d[(d.port == "greedy_prefix") & (d.clock == 12)].groupby(["model", "arm", "updates"])[cols].mean()
fac = (out / b4).reset_index()
fac.to_csv(OUT / "contraction.csv", index=False)

summary = []
for t in TESTS:
    x = fac[["model", "arm", "updates", "JS_bits", t + "_bits"]].dropna()
    for scope, g in [("all", x)] + [(a, x[x.arm.str.endswith(a)]) for a in ("intact", "cleared")]:
        summary.append(dict(test=t, scope=scope, cells=len(g),
                            spearman_with_exact=g[["JS_bits", t + "_bits"]].corr(method="spearman").iloc[0, 1],
                            median_abs_diff=(g[t + "_bits"] - g.JS_bits).abs().median(),
                            exact_mean=g.JS_bits.mean(), test_mean=g[t + "_bits"].mean()))
summary = pd.DataFrame(summary)
summary.to_csv(OUT / "contraction-summary.csv", index=False)
pd.set_option("display.width", 220)
print(calib.round(3).to_string(index=False))
print(summary.round(3).to_string(index=False))
f = fac[fac.updates == 1000]
print(f.pivot_table(index="arm", columns="model", values="JS_bits").round(2).to_string())
