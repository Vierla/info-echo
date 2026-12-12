"""State information of the original six seeds of students over seven delays, seven recording noises and two scale conventions.

--data: the six-seed learning run folder (contains artifacts/checkpoints/students-step1000.pt)
Writes 01_state_noise_sweep.csv (seed, arm, delay, scale, noise) and 01_summary.csv (seed means, 95% Student-t intervals).
The paper's value uses delay 4, the uncentred scale and noise 0.1.
"""
import numpy as np
import torch

import tagged_lib as T

ap = T.arguments(__doc__)
ap.add_argument("--samples", type=int, default=4096, help="noise samples per public order")
a = ap.parse_args()
nets, slots = T.learning_students(a.data, a.device)
seeds = sorted({s for s, _ in slots})
gen, rows = torch.Generator(a.device).manual_seed(1), []
group_of = {arm: g for g, arms in T.ARM_GROUPS.items() for arm in arms}
for delay in (0, 1, 2, 4, 8, 16, 32):
    st = T.enumerated_states(nets, a.device, delay)
    ans = T.answer_information(nets, st).cpu().numpy()
    scales = {"uncentred": st.pow(2).mean((1, 2, 3)).sqrt(), "centred": (st - st.mean(2, keepdim=True)).pow(2).mean((1, 2, 3)).sqrt()}
    for name, scale in scales.items():
        for eta in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
            v, se = T.state_information(st, scale, eta, a.samples, gen)
            for (seed, arm), x, e, y in zip(slots, v.cpu().numpy(), se.cpu().numpy(), ans):
                rows.append((group_of[arm], seed, arm, delay, name, eta, x, e, y))
T.write_csv(a.out + "/01_state_noise_sweep.csv", ["group", "seed", "arm", "delay", "scale", "noise", "state_bits", "mc_se", "greedy_answer_bits"], rows)
summary = []
for g in T.ARM_GROUPS:
    for delay in (0, 1, 2, 4, 8, 16, 32):
        for name in ("uncentred", "centred"):
            for eta in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
                p = [r for r in rows if r[0] == g and r[3] == delay and r[4] == name and r[5] == eta]
                per = lambda k: [np.mean([r[k] for r in p if r[1] == s]) for s in seeds]
                summary.append((g, delay, name, eta, *T.t_interval(per(6)), *T.t_interval(per(8))))
T.write_csv(a.out + "/01_summary.csv", ["group", "delay", "scale", "noise", "state_bits", "lo", "hi", "answer_bits", "answer_lo", "answer_hi"], summary)
for r in summary:
    if r[1] == 4 and r[0] in ("intact teacher", "cleared teacher"):
        print("%-16s d%d %-9s noise %.1f state %.4f [%.3f, %.3f] answers %.4f" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]))
