"""Table tab:fourfamily: cleared- and intact-teacher state and answer bits for the ten-seed four-family students.
Input: data/from-replication/out/four-family-states-tenseed/four_family_bits_tenseed.csv. Writes tables/table-fourfamily.tex."""
import csv, collections, pathlib, statistics
HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parents[1] / "data/from-replication/out/four-family-states-tenseed/four_family_bits_tenseed.csv"
rows = list(csv.DictReader(open(SRC)))
g = collections.defaultdict(list)
for r in rows: g[(r["family"], r["arm"])].append(r)
NAMES = [("lstm", "LSTM"), ("kda", "KDA"), ("selective_ssm", "Selective SSM"), ("transformer", "Transformer")]
out = []
for k, name in NAMES:
    cells = []
    for arm in ("cleared", "intact"):
        v = g[(k, arm)]
        f = lambda c: [float(x[c]) for x in v]
        ex, no, ce, an = f("state_bits_exact"), f("state_bits_noisy"), f("state_bits_noisy_centred"), f("answer_bits_exact")
        cells += [f"{min(ex):.2f}", f"{statistics.mean(no):.2f} [{min(no):.2f}, {max(no):.2f}]", f"{min(ce):.2f}", f"{max(an):.2f}" if arm == "cleared" else f"{statistics.mean(an):.2f}"]
    for i in (0, 3):
        cells[i] = r"\textbf{" + cells[i] + "}"
    out.append(f"{name} & " + " & ".join(cells) + r" \\")
(HERE.parent / "tables/table-fourfamily.tex").write_text("\n".join(out) + "\n")
print("\n".join(out))
