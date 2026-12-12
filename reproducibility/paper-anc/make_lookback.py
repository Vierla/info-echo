"""Figure data and tables for the lookback, composition and contraction results (numpy + pandas).

Inputs (all inside info-echo/results/): lookback/lookback{,-untrained}.csv, lookback/lookback-writes{,-untrained}.csv, compose/additive.csv,
kernel-law/contraction.csv. Writes figures/data/lb-*.csv, cmp-*.csv, ctr-*.csv and tables/table-lookback.tex.
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results"
OUT = HERE.parent / "figures" / "data"
TAB = HERE.parent / "tables"
MODELS = ["archived-gru", "tiny-jepa", "tiny-bert", "tiny-rnn"]
NAME = {"archived-gru": "GRU", "tiny-jepa": "JEPA-style GRU", "tiny-bert": "Attention", "tiny-rnn": "RNN"}
OUTPUT_OBJ = ["forward_kl", "reverse_kl", "js", "sampled_teacher"]

# ---- lookback: per-write bits held by each observer (cleared and intact forward KL) ----
w = pd.read_csv(RES / "lookback/lookback-writes.csv")
wu = pd.read_csv(RES / "lookback/lookback-writes-untrained.csv")
for arm, tag, src in [("forward_kl/cleared", "cleared", w), ("forward_kl/intact", "intact", w), ("untrained", "untrained", wu)]:
    x = src[src.arm == arm].groupby(["model", "observer", "write_position"]).bits_F.agg(["mean", "min", "max"]).reset_index()
    for m in MODELS:
        for o in x.observer.unique():
            y = x[(x.model == m) & (x.observer == o)]
            if len(y):
                y[["write_position", "mean", "min", "max"]].assign(write=lambda d: d.write_position + 1).to_csv(
                    OUT / f"lb-{tag}-{m}-{o.replace('+', '-')}.csv", index=False)

# ---- lookback table: what each observer recovers of the state before the questions ----
d = pd.concat([pd.read_csv(RES / "lookback/lookback.csv"), pd.read_csv(RES / "lookback/lookback-untrained.csv")])
w = pd.concat([w, pd.read_csv(RES / "lookback/lookback-writes-untrained.csv")])
rows = []
for m in MODELS:
    for arm, lab in [("untrained", "untrained"), ("forward_kl/cleared", "cleared"), ("forward_kl/intact", "intact")]:
        g = d[(d.model == m) & (d.arm == arm) & (d.event == "blank4")]
        held = g.groupby("observer").observer_bits_F.mean()
        wr = w[(w.model == m) & (w.arm == arm) & (w.observer == "last_state")].groupby("write_position").bits_F.mean()
        rows.append((NAME[m], lab, held["answers"], held["last_state"], held["answers+last_state"],
                     held.get("answers+keys_values", np.nan), " & ".join(f"{v:.2f}" for v in wr.values)))
with open(TAB / "table-lookback.tex", "w") as f:
    prev = None
    for r in rows:
        name = r[0] if r[0] != prev else ""
        if prev is not None and r[0] != prev:
            f.write("\\addlinespace\n")
        prev = r[0]
        kv = "{--}" if np.isnan(r[5]) else f"{r[5]:.2f}"
        r = (r[0], r[1], max(r[2], 0.0), max(r[3], 0.0), max(r[4], 0.0), r[5], r[6])
        answer, state = f"{r[2]:.2f}", f"{r[3]:.2f}"
        if r[1] == "cleared" and r[0] in ("GRU", "Attention"):
            state = r"\textbf{" + state + "}"
            if r[0] == "GRU":
                answer = r"\textbf{" + answer + "}"
            else:
                kv = r"\textbf{" + kv + "}"
        f.write(f"{name} & {r[1]} & {answer} & {state} & {r[4]:.2f} & {kv} & {r[6]}\\\\\n")

# ---- composition: per-write weights of the squared state distance, prepared and cleared forward KL ----
a = pd.read_csv(RES / "compose/additive.csv")
for arm, tag in [("prepared", "prepared"), ("forward_kl/cleared", "cleared"), ("forward_kl/intact", "intact")]:
    g = a[(a.arm == arm) & (a.event == "blank4")].groupby("model")[
        ["additive_r2", "weight_write1", "weight_write2", "weight_write3", "weight_write4"]].mean()
    rec = []
    for m in MODELS:
        for k in range(1, 5):
            rec.append(dict(model=m, write=k, weight=g.loc[m, f"weight_write{k}"], r2=g.loc[m, "additive_r2"]))
    pd.DataFrame(rec).to_csv(OUT / f"cmp-{tag}.csv", index=False)

# ---- contraction: c = output bits / last-state bits over training, and the kernel-test estimate ----
c = pd.read_csv(RES / "kernel-law/contraction.csv")
c["method"] = c.arm.str.split("/").str[0]
c["teacher"] = c.arm.str.split("/").str[1]
for m in MODELS:
    for t in ["cleared", "intact"]:
        g = c[(c.model == m) & (c.teacher == t) & c.method.isin(OUTPUT_OBJ)].groupby("updates")
        pd.DataFrame({"updates": g.JS_bits.mean().index, "c": g.JS_bits.mean().values,
                      "lo": g.JS_bits.min().values, "hi": g.JS_bits.max().values,
                      "ridge": g.ridge_Pearson_bits.mean().values}).to_csv(OUT / f"ctr-{t}-{m}.csv", index=False)
# kernel-test c against exact c, all cells with a finite, bounded ratio
k = c[(c.JS_bits < 2) & (c.ridge_Pearson_bits < 2)].copy()
k["teacher_code"] = (k.teacher == "intact").astype(int)
k[["JS_bits", "ridge_Pearson_bits", "MMD2_bits", "teacher_code"]].to_csv(OUT / "ctr-kernel.csv", index=False)
print("lookback, composition and contraction data written")

# per-model composition files for the figure
for tag in ["prepared", "cleared", "intact"]:
    t = pd.read_csv(OUT / f"cmp-{tag}.csv")
    for m in MODELS:
        t[t.model == m].to_csv(OUT / f"cmp-{tag}-{m}.csv", index=False)

# ---- Figure 1 (results): per-write bits after the wipe, GRU and attention, untrained / cleared / intact ----
f1 = pd.concat([pd.read_csv(RES / "lookback/lookback-writes.csv"), pd.read_csv(RES / "lookback/lookback-writes-untrained.csv")])
f1 = f1[f1.arm.isin(["untrained", "forward_kl/cleared", "forward_kl/intact"])]
f1 = f1.groupby(["model", "arm", "observer", "write_position"]).bits_F.mean().clip(lower=0)


def col(m, arm, obs):
    return [f1[(m, arm, obs, k)] for k in range(4)]


pd.DataFrame({"write": [1, 2, 3, 4],
              "st_untr": col("archived-gru", "untrained", "last_state"),
              "st_clr": col("archived-gru", "forward_kl/cleared", "last_state"),
              "st_int": col("archived-gru", "forward_kl/intact", "last_state"),
              "an_clr": col("archived-gru", "forward_kl/cleared", "answers"),
              "an_int": col("archived-gru", "forward_kl/intact", "answers")}).to_csv(OUT / "f1r-gru.csv", index=False)
pd.DataFrame({"write": [1, 2, 3, 4],
              "lt_untr": col("tiny-bert", "untrained", "last_state"),
              "lt_clr": col("tiny-bert", "forward_kl/cleared", "last_state"),
              "kv_untr": col("tiny-bert", "untrained", "answers+keys_values"),
              "kv_clr": col("tiny-bert", "forward_kl/cleared", "answers+keys_values"),
              "an_clr": col("tiny-bert", "forward_kl/cleared", "answers")}).to_csv(OUT / "f1r-attn.csv", index=False)
print("figure 1 data written")
