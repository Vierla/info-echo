"""Round-combination analysis of the roundwise experiment (author's request, 2026-12-05).

Question: do combinations of the per-round kernel geometries reveal anything about the final output
beyond what the latest pre-question round already carries? If the latest state screens off the earlier
rounds, the history is nested in it (causal build-up). Containment, the alignment of the latest round
with each earlier round, is reported alongside.

Inputs, read only, all produced by the 3 Dec run and stored inside this repo:
  ../roundwise-channel/same-run-kernels/*.npz       per run: cosine matrix of the centred per-round Grams
  ../roundwise-channel/results/all-bit-channels.csv.gz  per round, per written bit: exact JS information

Every Gram is centred and the stored matrix is its cosine (= linear CKA of the RBF Grams), so for unit-normalised
round Grams K_i and an output Gram L:
  alignment(sum_{i in S} K_i, L) = sum_i C[i,L] / sqrt(sum_{i,j in S} C[i,j])           (equal-weight subset)
  max_w alignment(sum_i w_i K_i, L) = sqrt(c_S' C_SS^+ c_S)                              (best linear weighting)
Both are exact for the 256 enumerated received tables of public order 0,1,2,3; no sampling is involved.

Only NumPy and the standard library are used.
"""
import csv, gzip, itertools, math, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "roundwise-channel"
OUT = HERE / "results"

ROUNDS = ["W1", "W2", "W3", "W4", "B1", "B2", "B3", "B4", "Q1", "Q2", "Q3", "Q4"]   # episode Gram order in the run
PRE = list(range(8))            # pre-question rounds W1..B4; B4 (index 7) is the latest pre-question state
OUTPUTS = ["greedy_answers", "greedy_path_js", "output_law_js"]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131}


def span_alignment(C, idx, o):
    """Largest alignment of the output with any linear combination of the rounds in idx."""
    c = C[idx, o].astype(float)
    G = C[np.ix_(idx, idx)].astype(float)
    val, vec = np.linalg.eigh(G)
    keep = val > 1e-8 * val.max()
    proj = vec[:, keep].T @ c
    return float(min(1.0, math.sqrt(max(0.0, np.sum(proj ** 2 / val[keep])))))


def equal_alignment(C, idx, o):
    G = C[np.ix_(idx, idx)].astype(float)
    return float(C[idx, o].sum() / math.sqrt(G.sum()))


def runs():
    for f in sorted((RUN / "same-run-kernels").glob("*.npz")):
        series, model, seed = re.match(r"(junction|original)-(.+)-(\d+)\.npz", f.name).groups()
        z = np.load(f)
        arms = sorted({k.split("_episode_gram_of_grams")[0] for k in z if k.endswith("_episode_gram_of_grams")})
        for key in arms:
            arm = key if series == "original" else re.sub(r"_(intact|cleared)$", r"/\1", key)
            yield series, model, int(seed), arm, z[key + "_episode_gram_of_grams"], z[key + "_training_gram_of_grams"]


def mean_ci(x):
    x = [v for v in x if v is not None and not math.isnan(v)]
    n = len(x)
    if n == 0:
        return dict(n=0, mean=math.nan, lo=math.nan, hi=math.nan, min=math.nan, max=math.nan)
    m = sum(x) / n
    if n == 1:
        return dict(n=1, mean=m, lo=math.nan, hi=math.nan, min=m, max=m)
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1))
    h = T975[n - 1] * sd / math.sqrt(n)
    return dict(n=n, mean=m, lo=m - h, hi=m + h, min=min(x), max=max(x))


def main():
    OUT.mkdir(exist_ok=True)
    subsets = [s for r in range(1, 9) for s in itertools.combinations(PRE, r)]
    sub_rows, run_rows = [], []
    for series, model, seed, arm, E, T in runs():
        meta = dict(series=series, model=model, seed=seed, arm=arm)
        nck = T.shape[0] - 3
        for k, name in enumerate(OUTPUTS):
            o = 12 + k
            if np.isnan(E[o, o]):          # constant output: no geometry to align with
                continue
            vals = {s: equal_alignment(E, list(s), o) for s in subsets}
            for s, v in vals.items():
                sub_rows.append(dict(meta, output=name, rounds="+".join(ROUNDS[i] for i in s), n_rounds=len(s),
                                     has_B4=int(7 in s), alignment=round(v, 6)))
            best = max(vals, key=vals.get)
            best_without = max((s for s in subsets if 7 not in s), key=vals.get)
            row = dict(meta, output=name,
                       # containment: how much of each earlier round's geometry the latest pre-question state keeps
                       **{f"B4_vs_{ROUNDS[i]}": float(E[7, i]) for i in range(7)},
                       B4_alone=float(E[7, o]),
                       all8_equal=vals[tuple(PRE)],
                       best_subset="+".join(ROUNDS[i] for i in best), best_subset_value=vals[best],
                       best_has_B4=int(7 in best),
                       best_without_B4="+".join(ROUNDS[i] for i in best_without), best_without_B4_value=vals[best_without],
                       span_B4=span_alignment(E, [7], o), span_all8=span_alignment(E, PRE, o),
                       span_W1_to_B3=span_alignment(E, PRE[:7], o),
                       span_all12=span_alignment(E, list(range(12)), o))
            row["span_gain_over_B4"] = row["span_all8"] - row["span_B4"]
            row["subset_gain_over_B4"] = row["best_subset_value"] - row["B4_alone"]
            # training clock: rounds are the saved checkpoints; the last one is the final weights
            to = nck + k
            if not np.isnan(T[to, to]) and nck > 1:
                ck = list(range(nck))
                row.update(train_checkpoints=nck, train_final_alone=float(T[nck - 1, to]),
                           train_final_vs_first=float(T[nck - 1, 0]),
                           train_span_all=span_alignment(T, ck, to),
                           train_span_earlier=span_alignment(T, ck[:-1], to))
                row["train_span_gain_over_final"] = row["train_span_all"] - span_alignment(T, [nck - 1], to)
            run_rows.append(row)

    write(OUT / "episode-subsets.csv.gz", sub_rows)
    write(OUT / "run-summary.csv", run_rows)

    stats = ["B4_vs_W1", "B4_vs_W2", "B4_vs_W3", "B4_vs_W4", "B4_alone", "all8_equal", "best_subset_value",
             "best_has_B4", "subset_gain_over_B4", "span_B4", "span_all8", "span_gain_over_B4", "span_W1_to_B3",
             "train_final_alone", "train_span_all", "train_span_gain_over_final"]
    groups = {}
    for r in run_rows:
        groups.setdefault((r["series"], r["model"], r["arm"], r["output"]), []).append(r)
    grp_rows = []
    for (series, model, arm, output), rs in sorted(groups.items()):
        for s in stats:
            grp_rows.append(dict(series=series, model=model, arm=arm, output=output, statistic=s,
                                 **mean_ci([r.get(s, math.nan) for r in rs])))
    write(OUT / "group-summary.csv", grp_rows)
    bits()


def bits():
    """Containment of every written bit, round by round, at the final weights (exact JS information)."""
    cell = {}
    with gzip.open(RUN / "results" / "all-bit-channels.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["updates"] != "1000" or r["arm"] == "initial":
                continue
            cell[(r["series"], r["model"], r["arm"], r["port"], int(r["seed"]), int(r["clock"]), int(r["bit"]))] = float(r["JS_bits"])
    rows = []
    keys = sorted({k[:3] for k in cell})
    for series, model, arm in keys:
        for bit in range(8):
            write_clock = bit // 2 + 1
            for clock in range(write_clock, 13):
                for port in ("state", "greedy_prefix"):
                    xs = [cell.get((series, model, arm, port, s, clock, bit)) for s in range(6)]
                    xs = [x for x in xs if x is not None]
                    if xs:
                        rows.append(dict(series=series, model=model, arm=arm, port=port, bit=bit,
                                         written_at=f"W{write_clock}", clock=clock, **mean_ci(xs)))
    write(OUT / "bit-containment.csv", rows)


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(path.relative_to(HERE), len(rows))


if __name__ == "__main__":
    main()
