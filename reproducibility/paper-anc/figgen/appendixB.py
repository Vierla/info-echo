"""Rebuild Appendix D access and self-replay figure inputs under recomputed/."""
from pathlib import Path
import csv, collections, math
import numpy as np
root = Path(__file__).resolve().parents[2]
C = str(root / "data/4.3-evidence-order/gaussian/channel-reanalysis-20261114") + "/"
D = str(root / "recomputed/figures/data") + "/"
Path(D).mkdir(parents=True, exist_ok=True)
def ci(v):
    v = np.asarray(v, float)
    critical = {6: 2.570582, 10: 2.262157}[len(v)]
    return v.mean(), critical * v.std(ddof=1) / math.sqrt(len(v))
# state-access dot plot
ac = list(csv.DictReader(open(C + "baseline_access_budgets.csv")))
with open(D + "access.csv", "w") as f:
    f.write("y,m,h,kind\n")
    for i, r in enumerate(ac):
        kind = "state" if r["true_state"] == "True" else ("one" if float(r["raw_rounds"] or 1) <= 1 and "History" not in r["label"] and "whole" not in r["label"].lower() and r["label"] not in ("Slice", "Slice + outcome") else "hist")
        f.write(f"{len(ac)-1-i},{float(r['mean']):.3f},{float(r['ci_high'])-float(r['mean']):.3f},{kind}\n")
acl = ",".join("{" + r["label"].replace("Deng", "") + "}" for r in reversed(ac))
# self replay
sr = collections.defaultdict(list)
for r in csv.DictReader(open(C + "self_replay_profiles.csv")): sr[(r["target"], r["mode"], int(r["iteration"]))].append(r)
for tgt in ("FEAT", "OUT"):
    with open(D + f"sr-{tgt}.csv", "w") as f:
        f.write("it," + ",".join(f"{m}_{c},{m}_{c}h" for m in ("teacher", "self") for c in ("R", "acc", "fact")) + "\n")
        for it in (1, 2, 3):
            parts = []
            for m in ("teacher", "self"):
                for col, sc in (("R_memory", 1), ("receiver_accuracy", 100), ("latest_fact_accuracy", 100)):
                    a, h = ci([sc * float(x[col]) for x in sr[(tgt, m, it)]]); parts += [f"{a:.3f}", f"{h:.3f}"]
            f.write(f"{it}," + ",".join(parts) + "\n")
access = r"""% Slice against local seeded-update and teacher-state protocols; repeated self-teaching
\begin{tikzpicture}
\begin{axis}[name=A, at={(5.2cm,0)}, anchor=south west, width=7.0cm, height=5.4cm, scale only axis, xmin=0, xmax=6.3, ymin=-0.6, ymax=12.6, ytick={0,...,12}, yticklabels={ACL},
  xlabel={Equivalent observations}, xmajorgrids, title={\panel{A}{Protocols in one reference world}}, legend style={at={(0.5,-0.14)}, anchor=north, legend columns=3, font=\scriptsize}]
\addplot[scatter, only marks, scatter src=explicit symbolic, scatter/classes={state={mark=*, fill=cGreen, draw=cK!70}, hist={mark=square*, fill=cA, draw=cK!70}, one={mark=triangle*, fill=cB, draw=cK!70}}, mark size=2.4pt,
  error bars/.cd, x dir=both, x explicit] table[x=m, y=y, x error=h, meta=kind, col sep=comma] {figures/data/access.csv};
\legend{state supplied, history supplied, one round or outcome}
\end{axis}
\begin{groupplot}[group style={group size=3 by 2, horizontal sep=1.1cm, vertical sep=0.45cm, x descriptions at=edge bottom}, width=5.0cm, height=3.4cm, xmin=0.8, xmax=3.2, xtick={1,2,3}, grid=major]
""".replace("ACL", acl)
cols = [("R", r"Producer evidence\\(observations)", 1.5, 6.2), ("acc", r"Session\\accuracy (\%)", 74, 91), ("fact", r"Recent fact\\accuracy (\%)", 56, 72)]
for row, (tgt, rowname) in enumerate((("FEAT", r"Current-fact\\supervision"), ("OUT", r"Outcome\\regression"))):
    for j, (c, yl, lo, hi) in enumerate(cols):
        access += r"""\nextgroupplot[ymin=%s, ymax=%s, %s %s %s]
\addplot[cK, thick, dashed, mark=square, mark size=1.6pt, error bars/.cd, y dir=both, y explicit] table[x=it, y=teacher_%s, y error=teacher_%sh, col sep=comma] {figures/data/sr-%s.csv};
\addplot[cE, very thick, mark=*, mark size=1.6pt, error bars/.cd, y dir=both, y explicit] table[x=it, y=self_%s, y error=self_%sh, col sep=comma] {figures/data/sr-%s.csv};
""" % (lo, hi, (r"title={%s}, title style={align=center, font=\footnotesize\bfseries}," % yl) if row == 0 else "", (r"ylabel={\footnotesize\bfseries %s}, ylabel style={align=center, yshift=-4pt}," % rowname) if j == 0 else "", "xlabel={Replay iteration}," if row == 1 else "", c, c, tgt, c, c, tgt)
access += r"""\end{groupplot}
\node[anchor=south west, font=\small] at ([yshift=26pt, xshift=-1.2cm]group c1r1.north west) {\panel{B}{Repeated self-teaching: frozen (dashed) and self-updated (solid) producers}};
\end{tikzpicture}"""
access = access.replace(r"\begin{groupplot}[group style={group size=3 by 2,", r"\begin{scope}[xshift=1.4cm, yshift=-5.6cm]\begin{groupplot}[group style={group size=3 by 2,").replace(r"\end{groupplot}", r"\end{groupplot}\end{scope}")
# Sort the access protocols by class and then mean evidence before displaying them.
access_data = list(csv.DictReader(open(D + "access.csv")))
classes = {"one": 0, "hist": 1, "state": 2}
ordered = sorted(access_data, key=lambda r: (classes[r["kind"]], float(r["m"])))
source_labels = [r["label"].replace("Deng", "").replace("Slice", "Snapshot") for r in reversed(ac)]
ordered_labels = ",".join("{" + source_labels[int(r["y"])] + "}" for r in ordered)
positions = "+".join(f"{i}*(\\thisrow{{y}}=={r['y']})" for i, r in enumerate(ordered) if i)
access = access.replace(acl, ordered_labels)
access = access.replace("table[x=m, y=y, x error=h", "table[x=m, y expr={" + positions + "}, x error=h")
open(root / "recomputed/figures/fig-access.tex", "w").write(access + "\n")
