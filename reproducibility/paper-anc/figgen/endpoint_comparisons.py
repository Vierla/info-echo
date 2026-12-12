"""Prepare the reset-period, calibration-coverage and all-bit detection panels."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "paper/figures/data"

# The W4/B4 bars are a separate screen from the first-written-bit heatmaps.
bits = pd.read_csv(ROOT / "data/4.4-controls/all-bit-kernel-evidence.csv.gz")
endpoint = bits[(bits.series == "junction") & (bits.arm == "forward_kl/cleared")
                & (bits.updates == 1000) & (bits.port == "state")
                & (bits.test == "MMD2") & bits.clock.isin([4, 8])].copy()
assert len(endpoint) == 64 and not endpoint.duplicated(["model","clock","bit"]).any()
endpoint["detected"] = endpoint.holm_clock_bit < 0.05
counts = endpoint.groupby(["model","clock"]).detected.sum().unstack()
counts = counts.loc[["archived-gru","tiny-jepa","tiny-bert","tiny-rnn"]]
counts.columns = ["W4","B4"]
counts.to_csv(OUT / "all-bit-detection.csv")

# Both reference and ridge-Pearson ratios are positive, enabling full-range log axes.
ratios = pd.read_csv(ROOT / "results/kernel-law/contraction.csv")
xy = ratios[["JS_bits","ridge_Pearson_bits"]].copy()
assert len(xy) == 800 and np.isfinite(xy).all().all() and (xy > 0).all().all()
xy["teacher_code"] = ratios.arm.str.endswith("/intact").astype(int)
xy.to_csv(OUT / "ctr-kernel-full.csv",index=False)

reset = pd.read_csv(OUT / "fig6c.csv")
rows=[]
for i, family in enumerate(["gru","lstm","kda","selective_ssm","transformer"]):
    assert (reset.loc[:5,family] == 0).all()
    rows.append([i,reset.loc[6,family],reset.loc[7,family]])
pd.DataFrame(rows,columns=["y","w16","no_reset"]).to_csv(OUT / "graded-reset.csv",index=False)
