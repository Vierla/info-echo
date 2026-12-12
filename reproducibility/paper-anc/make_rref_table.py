"""Add round-referenced state columns to the Sec. 4 endpoint table.

Reads paper/tables/table2-body.tex (written by make_data.py) and results/rref/r_allobj.json (experiment/rref/r_allobj.py)
and writes paper/tables/table2-body-rref.tex: after the cleared-teacher State column and after the intact State column it
inserts the six-seed mean state bits with noise referenced to one freshly written round (sigma = 0.1 a1).
"""
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[2]
rows = json.load(open(root / "results/rref/r_allobj.json"))
R = {}
for r in rows:
    R.setdefault((r["model"], r["arm"]), []).append(r["bits_R"])
MODEL = {"GRU": "archived-gru", "JEPA-style": "tiny-jepa", "Attention": "tiny-bert", "RNN": "tiny-rnn"}
OBJ = {"forward KL": "forward_kl", "reverse KL": "reverse_kl", "JS": "js", "sampled token": "sampled_teacher",
       "state matching": "state_match"}
out, model = [], None
for line in open(root / "paper/tables/table2-body.tex").read().splitlines():
    if "&" not in line:
        out.append(line); continue
    cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
    model = MODEL.get(cells[0], model) if cells[0] else model
    obj = OBJ[cells[1]]
    rc = mean(R[(model, f"{obj}/cleared")]); ri = mean(R[(model, f"{obj}/intact")])
    cells = cells[:3] + [f"{rc:.2f}"] + cells[3:8] + [f"{ri:.2f}"] + cells[8:]
    out.append(" & ".join(cells) + " \\\\")
(root / "paper/tables/table2-body-rref.tex").write_text("\n".join(out) + "\n")
print("\n".join(out[:3]))
