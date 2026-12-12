"""Confidence-binned reliability of greedy predictions at delay four.

Use --data raw/tagged-students for the original six preparations. The default bank has
32,768 noisy episodes. The bin counts pool seeds. Summary errors are computed within
each seed before taking the six-seed mean and Student-t interval."""
from pathlib import Path

import numpy as np
import torch

import tagged_lib as T

ap = T.arguments(__doc__)
ap.add_argument("--episodes", type=int, default=32768)
a = ap.parse_args()
dev = a.device
nets, slots = T.learning_students(a.data, dev)
seeds = sorted({s for s, _ in slots})
folder = T.run_folder(a.data) / "checkpoints"
before = T.Students([T.load(folder / f"receiver-seed{s}.pt") for s in seeds], dev)
g = torch.Generator(dev).manual_seed(55)
n = a.episodes
tab, order = torch.randint(0, 4, (n, 4), generator=g, device=dev), torch.rand(n, 4, generator=g, device=dev).argsort(1)
flips = (torch.rand(n, 4, 2, generator=g, device=dev) < T.FLIP).long()
fields = torch.cat([T.write_fields(tab, order, flips), T.blank_fields(n, 4, dev)], 1)


def answer_confidence(stack, idx):
    """(len(idx), n, 4) probability of the greedy answer and whether it is right."""
    sub = T.Students.__new__(T.Students)
    for k in ("wi", "bi", "wh", "bh", "wo", "bo"):
        setattr(sub, k, getattr(stack, k)[idx])
    sub.port, sub.B = stack.port, len(idx)
    h, prev, eye, conf, ok = sub.state(fields), None, torch.eye(4, dtype=torch.float64, device=dev), [], []
    for j in range(4):
        f = torch.zeros(sub.B, n, T.FIELDS, dtype=torch.float64, device=dev)
        f[..., j], f[..., 8] = 1, 1
        if prev is not None:
            f[..., 9:13] = eye[prev]
        h = sub.step(h, f @ sub.port.T)
        p = torch.softmax(h @ sub.wo + sub.bo, -1)
        c, prev = p.max(-1)
        conf.append(c)
        ok.append(prev == tab[None, :, j])
    return torch.stack(conf, -1), torch.stack(ok, -1)


groups = {gname: arms for gname, arms in T.ARM_GROUPS.items()}
rows, summ = [], []
for gname, arms in [*groups.items(), ("before distillation", None)]:
    per = {}
    for s in seeds:
        idx = torch.tensor([i for i, (sd, arm) in enumerate(slots) if sd == s and (arms is None or arm in arms)] if arms else [seeds.index(s)], device=dev)
        stack = nets if arms else before
        c, o = answer_confidence(stack, idx)
        c, o = c.reshape(-1), o.reshape(-1).double()
        b = (c * 10).long().clamp(0, 9)
        acc = torch.zeros(10, device=dev, dtype=torch.float64).scatter_add_(0, b, o)
        cnt = torch.zeros(10, device=dev, dtype=torch.float64).scatter_add_(0, b, torch.ones_like(o))
        cf = torch.zeros(10, device=dev, dtype=torch.float64).scatter_add_(0, b, c)
        per[s] = (cnt.cpu().numpy(), acc.cpu().numpy(), cf.cpu().numpy())
        ece = float(((cnt / cnt.sum()) * ((acc - cf) / cnt.clamp_min(1)).abs()).sum())
        summ.append((gname, s, float(c.mean()), float(o.mean()), ece))
    tot = [sum(per[s][j] for s in seeds) for j in range(3)]
    for b in range(10):
        if tot[0][b] > 0:
            rows.append((gname, b, b / 10, (b + 1) / 10, int(tot[0][b]), tot[2][b] / tot[0][b], tot[1][b] / tot[0][b]))
T.write_csv(a.out + "/14_reliability.csv", ["group", "bin", "lo", "hi", "answers", "mean_confidence", "accuracy"], rows)
out = []
for gname in [*groups, "before distillation"]:
    x = [r for r in summ if r[0] == gname]
    out.append((gname, len(x), *T.t_interval([r[2] for r in x]), *T.t_interval([r[3] for r in x]), *T.t_interval([r[4] for r in x])))
T.write_csv(a.out + "/14_summary.csv", ["group", "n_seeds", "confidence", "c_lo", "c_hi", "accuracy", "a_lo", "a_hi", "ece", "e_lo", "e_hi"], out)
for r in out:
    print("%-22s confidence %.4f [%.4f, %.4f] accuracy %.4f [%.4f, %.4f] ECE %.4f [%.4f, %.4f]" % (r[0], *r[2:]))
