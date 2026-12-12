"""Discharge-pole summary per released memory variant, from the modal decomposition of modal.py.
Usage: modal_summary.py MODAL_JSON OUT_JSON
For each producer: the variance-weighted mean pole angle (degrees per blank), the share of the variance in modes
with an angle above one degree, and the largest pole modulus; the summary is the mean over the ten producers of
each variant (columns 'angle', 'with angle' and 'largest |zeta|' of the build-up table)."""
import collections, json, sys
import numpy as np

rec = json.load(open(sys.argv[1]))
by = collections.defaultdict(list)
for r in rec:
    lam = np.array([complex(a, b) for a, b in r["lam"]]); w = np.array(r["w"]); ang = np.abs(np.degrees(np.angle(lam)))
    by[r["id"].rsplit("-seed", 1)[0]].append(((w * ang).sum(), w[ang > 1].sum(), np.abs(lam).max()))
json.dump({k: [float(x) for x in np.mean(v, 0)] for k, v in by.items()}, open(sys.argv[2], "w"))
