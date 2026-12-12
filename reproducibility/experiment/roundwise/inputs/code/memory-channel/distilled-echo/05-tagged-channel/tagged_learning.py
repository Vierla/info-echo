"""Tagged-channel LEARNING panel: implementation of paper/analysis/TAGGED-CHANNEL-PROTOCOL-2026-11-14.md §2-§5 and §7, as specified in
paper/analysis/tagged-channel-design.json (version 2026-11-14-r1). Candidate implementation for review; not a confirmatory result.

Source (§2): four roles, each with an independent two-bit payload F_r in {0,1,2,3}; write order Pi uniform over S_4, public. Every event is a
16-field vector mapped to the 32-d port by one fixed 32x16 matrix with orthonormal columns (independent of payloads, seeds and
architectures). Fields: role one-hot (0-3), two shared bipolar payload coordinates (4-5, zero outside WRITE), WRITE/BLANK/QUERY flags (6-8),
previous-answer one-hot (9-12, zero before any answer), three reserved zeros (13-15). Episode: 4 writes in order Pi, d blanks, then 4 query
events for roles 1..4 in that fixed order; query j carries the previous answer token a_{j-1} (none for j = 1). The output at query j is a
four-way distribution over F_j. Teachers see the clean payload; students see each payload bit through an independent BSC(0.1).

Learning (§5): one GRU anchor (32 units, 4-way head). Per seed block: two pretrained checkpoints, receiver theta_0 and independent teacher
theta_E (disjoint pretraining streams, clean/noisy view mixture, correct/corrupted prefixes). Fourteen adaptations, all starting at
theta_0, all sharing the seed's adaptation bank, minibatch schedule, BSC noise and sampling uniforms:
  F1-F4  teacher theta_E / own frozen theta_0  x  fixed replay prefixes (theta_0 on the noisy view) / current-student prefixes; intact
  F5-F8  as F1-F4 with the teacher's state cleared before every event (it sees only the current event and the prefix token)
  F9     cross-entropy on the true source labels, replay prefixes
  F10    theta_E scoring the recipient's replay prefix after reading a deranged donor episode's payloads (recipient's public order)
  C1-C4  stable world: table C or its complement, intact or wiped theta_E reading the recording; the student sees queries and its
         prefix only (no writes, no world id); replay prefixes from query-only theta_0, one C-independent bank for all four rows
Exact forward KL over four symbols at each answer position (sum over positions, mean over episodes); the teacher is stopped; no
derivative through sampling. Adam(1e-3, (0.9, 0.999), 1e-8), no weight decay, float32, batch-invariant matmuls (shared/kernels).

Evaluation (§3, §7) at adaptation fractions 0, 1/2, 1 on a separate 8,192-episode bank, saved per episode: true-prefix joint NLL (bits)
at delays 0/4/8, with and without a receiver reset before the answer suffix; per-position NLL at delay 4; native temperature-1 rollouts
(common uniforms) at delay 4; a common-prefix diagnostic (KL from the intact theta_E on theta_0's replay prefixes). Stable students: the
query-only joint NLL of their own table and of its complement, and rollouts. Qualification (§5): teacher/receiver clean/noisy NLL and
scorer behaviour on corrupted prefixes. Primary endpoint: true-prefix joint NLL / 4 at delay 4 (uniform baseline 2 bits/tag; BSC Bayes
floor 2 h2(0.1) = 0.938).

Routine implementation decisions (not specified in the protocol; open to review): pretraining alternates delay 0 and 4 by update;
adaptation uses delay 4 (the primary delay); half of pretraining episodes use the noisy view and half use corrupted prefixes, where a
corrupted prefix replaces each previous-answer token independently with a uniform symbol.

  python -B tagged_learning.py --out DIR [--seeds 6] [--seed-start 0] [--device cuda]
Qualification/timing runs must use seeds disjoint from confirmatory ones (--seed-start >= 1000).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "shared/kernels"))

VERSION = "tagged-channel/learning/1"
DESIGN = "2026-11-14-r1"
D, H, A, NF = 32, 32, 4, 16                 # port width, GRU state, answer alphabet, fields
ROLE, PAY, WRITE, BLANK, QUERY, PREV = slice(0, 4), slice(4, 6), 6, 7, 8, slice(9, 13)
BSC_P = 0.1
FLOOR = 2 * (-(BSC_P * math.log2(BSC_P) + (1 - BSC_P) * math.log2(1 - BSC_P)))  # bits/tag, 0.938
FRESH = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10"]
STABLE = ["C1", "C2", "C3", "C4"]
# fresh rows: (teacher, policy, teacher state)
FROWS = {"F1": ("E", "replay", "intact"), "F2": ("E", "student", "intact"), "F3": ("0", "replay", "intact"), "F4": ("0", "student", "intact"),
         "F5": ("E", "replay", "wiped"), "F6": ("E", "student", "wiped"), "F7": ("0", "replay", "wiped"), "F8": ("0", "student", "wiped"),
         "F9": ("labels", "replay", None), "F10": ("E-donor", "replay", "intact")}
SROWS = {"C1": ("C", "intact"), "C2": ("comp", "intact"), "C3": ("C", "wiped"), "C4": ("comp", "wiped")}
NET_CHUNK = 16       # networks per evaluation pass (memory only)
EP_CHUNK = 4096      # episodes per evaluation pass (memory only)


def stream(seed, name):
    return int.from_bytes(hashlib.sha256(f"{VERSION}/{seed}/{name}".encode()).digest()[:8], "little") & (2 ** 63 - 1)


def gen(seed, name):
    return torch.Generator().manual_seed(stream(seed, name))


# ------------------------------------------------------------------ batch-invariant matmul
_tbmm = None


def bmm(a, b):
    global _tbmm
    if a.is_cuda:
        if _tbmm is None:
            from bmm_invariant import bmm as _b
            _tbmm = _b
        return _tbmm(a, b)
    return torch.stack([a[i] @ b[i] for i in range(a.shape[0])])  # CPU: one product per matrix


def aug(x):
    return torch.cat([x, torch.ones(*x.shape[:-1], 1, device=x.device, dtype=x.dtype)], -1)


def embedding():
    """The fixed 32x16 port matrix with orthonormal columns (QR of a Gaussian from a fixed stream, sign-normalised)."""
    g = torch.Generator().manual_seed(stream("port", "embedding"))
    q, r = torch.linalg.qr(torch.randn(D, NF, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).float()  # (32, 16)


# ------------------------------------------------------------------ source and event fields
def draw(g, n):
    """n episodes: payloads F (n, 4) in {0..3} (role-indexed) and write order P (n, 4): P[:, i] = role written at write i."""
    F = torch.randint(0, 4, (n, 4), generator=g)
    P = torch.argsort(torch.rand(n, 4, generator=g), 1)
    return F, P


def flips_of(g, shape):
    return torch.rand(*shape, 4, 2, generator=g) < BSC_P   # per role, per payload bit


def bits(F):
    return torch.stack([F // 2, F % 2], -1)   # (..., 2) in {0, 1}


def write_fields(F, P, flips=None):
    """(..., 4, 16): the four WRITE events. F, P (..., 4); flips (..., 4, 2) bool per role (student view) or None (clean)."""
    b = bits(F)
    if flips is not None:
        b = b ^ flips.long()
    pay = torch.gather(b, -2, P[..., None].expand(*P.shape, 2))
    f = torch.zeros(*F.shape[:-1], 4, NF, device=F.device)
    f[..., ROLE] = torch.nn.functional.one_hot(P, 4).float()
    f[..., PAY] = 2.0 * pay.float() - 1.0
    f[..., WRITE] = 1.0
    return f


def blank_fields(lead, d, device=None):
    f = torch.zeros(*lead, d, NF, device=device)
    f[..., BLANK] = 1.0
    return f


def query_fields(prefix):
    """(..., 4, 16): query j for role j with previous answer token prefix[..., j-1] (none for j = 0). prefix (..., 4) long; prefix[..., 3]
    is unused, so the answer being scored never enters its own query."""
    f = torch.zeros(*prefix.shape[:-1], 4, NF, device=prefix.device)
    f[..., ROLE] = torch.eye(4, device=prefix.device)
    f[..., QUERY] = 1.0
    f[..., 1:, PREV] = torch.nn.functional.one_hot(prefix[..., :3], 4).float()
    return f


def episode_fields(F, P, d, prefix, flips=None):
    return torch.cat([write_fields(F, P, flips), blank_fields(F.shape[:-1], d, F.device), query_fields(prefix)], -2)


# ------------------------------------------------------------------ stacked GRU + four-way head
class Nets:
    """S networks, each nn.GRU(32, 32) + nn.Linear(32, 4) (PyTorch gate order r, z, n). Wi, Wh: (S, 33, 96); Wo: (S, 33, 4); the last row
    of each is the bias."""

    def __init__(self, Wi, Wh, Wo):
        self.Wi, self.Wh, self.Wo = Wi, Wh, Wo

    @staticmethod
    def init(seeds, dev):
        Wi, Wh, Wo = [], [], []
        for s in seeds:
            torch.manual_seed(s)
            rnn, head = nn.GRU(D, H, batch_first=True), nn.Linear(H, A)
            Wi.append(torch.cat([rnn.weight_ih_l0.T, rnn.bias_ih_l0[None]]).detach())
            Wh.append(torch.cat([rnn.weight_hh_l0.T, rnn.bias_hh_l0[None]]).detach())
            Wo.append(torch.cat([head.weight.T, head.bias[None]]).detach())
        return Nets(*(torch.stack(w).to(dev).contiguous() for w in (Wi, Wh, Wo)))

    def params(self):
        return [self.Wi, self.Wh, self.Wo]

    def take(self, idx):
        idx = torch.as_tensor(idx, device=self.Wi.device)
        return Nets(*(w.detach()[idx].contiguous() for w in self.params()))

    def clone(self):
        return Nets(*(w.detach().clone() for w in self.params()))

    def state(self, i):
        return {k: w[i].detach().cpu().clone() for k, w in zip(("Wi", "Wh", "Wo"), self.params())}

    @staticmethod
    def stack(states, dev):
        return Nets(*(torch.stack([s[k] for s in states]).to(dev).contiguous() for k in ("Wi", "Wh", "Wo")))

    def step(self, h, gi_t):
        gh = bmm(aug(h), self.Wh)
        r = torch.sigmoid(gi_t[..., :H] + gh[..., :H])
        z = torch.sigmoid(gi_t[..., H:2 * H] + gh[..., H:2 * H])
        n = torch.tanh(gi_t[..., 2 * H:] + r * gh[..., 2 * H:])
        return (1 - z) * n + z * h

    def gates_in(self, x):
        S, B, T, _ = x.shape
        return bmm(aug(x).reshape(S, B * T, D + 1), self.Wi).reshape(S, B, T, 3 * H)

    def logits(self, h):
        S, B, _ = h.shape
        return bmm(aug(h), self.Wo)

    def run(self, x, reset=None, h=None):
        """x: (S, B, T, 32) port inputs. reset: (S, T) bool, True = state cleared before that event. Returns the final state and the head's
        logits at every event (S, B, T, 4)."""
        S, B, T, _ = x.shape
        gi = self.gates_in(x)
        h = torch.zeros(S, B, H, device=x.device) if h is None else h
        outs = []
        for t in range(T):
            if reset is not None:
                h = h * (~reset[:, t]).float().view(S, 1, 1)
            h = self.step(h, gi[:, :, t])
            outs.append(self.logits(h))
        return h, torch.stack(outs, 2)


def port(fields, E):
    """fields (S, B, T, 16) -> (S, B, T, 32) through the fixed matrix, batch-invariantly."""
    S, B, T, _ = fields.shape
    return bmm(fields.reshape(S, B * T, NF), E.T.expand(S, NF, D).contiguous()).reshape(S, B, T, D)


def answer_logp(nets, fields, E, reset=None):
    """Log-probabilities (S, B, 4 positions, 4 symbols) at the four query events (the last four events)."""
    _, out = nets.run(port(fields, E), reset)
    return torch.log_softmax(out[:, :, -4:], -1)


def sample(logp, u):
    """Inverse-CDF draw from exp(logp) (..., 4) with uniforms u (...). Same u -> paired draws across arms."""
    c = torch.cumsum(logp.exp(), -1)
    return torch.clamp((c < u[..., None]).sum(-1), max=A - 1)


def rollout(nets, pre_fields, E, u, reset_pre=None, reset_query=None):
    """Autoregressive answers from the networks' own distributions: pre_fields (S, B, Tp, 16) are the events before the suffix (may be
    Tp = 0), u (S, B, 4) uniforms. reset_pre (S, Tp), reset_query (S, 4) as in Nets.run. Returns tokens (S, B, 4) long."""
    S, B = u.shape[:2]
    dev = u.device
    h = torch.zeros(S, B, H, device=dev)
    if pre_fields.shape[2]:
        h, _ = nets.run(port(pre_fields, E), reset_pre)
    toks = torch.zeros(S, B, 4, dtype=torch.long, device=dev)
    for j in range(4):
        f = torch.zeros(S, B, 1, NF, device=dev)
        f[..., 0, j] = 1.0
        f[..., 0, QUERY] = 1.0
        if j:
            f[..., 0, :][..., 9:13] = torch.nn.functional.one_hot(toks[..., j - 1], 4).float()
        if reset_query is not None:
            h = h * (~reset_query[:, j]).float().view(S, 1, 1)
        h = nets.step(h, nets.gates_in(port(f, E))[:, :, 0])
        toks[..., j] = sample(torch.log_softmax(nets.logits(h), -1), u[..., j])
    return toks


def bsum_mean(x):
    """Per-network mean over all but the first axis, batch-invariantly (per-row reductions of fixed size, then bmm with ones)."""
    S = x.shape[0]
    flat = x.reshape(S, 1, -1)
    return bmm(flat, torch.ones(S, flat.shape[2], 1, device=x.device)).reshape(S) / flat.shape[2]


def kl_rows(lpt, lps):
    return (lpt.exp() * (lpt - lps)).sum(-1)   # (..., 4 symbols) -> (...)


LOG2 = math.log(2.0)


# ------------------------------------------------------------------ pretraining (theta_0, theta_E)
def pretrain(seeds, steps, batch, E, dev, timing):
    """Two checkpoints per seed: index 2k = receiver theta_0, 2k+1 = teacher theta_E; independent initialisation and episode streams.
    Returns Nets (2S), names and per-update losses (steps, 2S)."""
    names = [(s, role) for s in seeds for role in ("receiver", "teacher")]
    nets = Nets.init([stream(s, f"init/{role}") % (2 ** 31) for s, role in names], dev)
    t0 = time.perf_counter()
    cols = {k: [] for k in ("F", "P", "flips", "prefix")}
    for s, role in names:
        g = gen(s, f"pretrain/{role}/data")
        F, P = draw(g, steps * batch)
        fl = flips_of(g, (steps * batch,))
        noisy = torch.rand(steps * batch, generator=g) < 0.5
        corrupt = torch.rand(steps * batch, generator=g) < 0.5
        rnd = torch.randint(0, 4, (steps * batch, 4), generator=g)
        cols["F"].append(F.view(steps, batch, 4))
        cols["P"].append(P.view(steps, batch, 4))
        cols["flips"].append((fl & noisy[:, None, None]).view(steps, batch, 4, 2))
        cols["prefix"].append(torch.where(corrupt[:, None], rnd, F).view(steps, batch, 4))
    data = {k: torch.stack(v, 1).to(dev) for k, v in cols.items()}       # (steps, 2S, batch, ...)
    timing["pretrain_data_s"] = time.perf_counter() - t0
    for w in nets.params():
        w.requires_grad_(True)
    opt = torch.optim.Adam(nets.params(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    diag = torch.empty(steps, len(names), device=dev)
    t0 = time.perf_counter()
    for i in range(steps):
        d = 0 if i % 2 == 0 else 4
        y = data["F"][i]
        lp = answer_logp(nets, episode_fields(y, data["P"][i], d, data["prefix"][i], data["flips"][i]), E)
        per = bsum_mean(-lp.gather(-1, y[..., None]).squeeze(-1))
        opt.zero_grad(set_to_none=True)
        per.sum().backward()
        opt.step()
        diag[i] = per.detach()
    for w in nets.params():
        w.requires_grad_(False)
    sync(dev)
    timing["pretrain_updates_s"] = time.perf_counter() - t0
    if not torch.isfinite(diag).all():
        raise RuntimeError("non-finite pretraining loss")
    return nets, names, diag.cpu()


def sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


# ------------------------------------------------------------------ evaluation
def joint_nll_bits(nets, F, P, d, prefix, flips, E, reset_query=False):
    """Per network and episode: true-prefix joint NLL in bits (S, n) and per position (S, n, 4). F, P, prefix (S, n, 4); flips (S, n, 4, 2)
    or None (clean view). reset_query: the receiver's state is cleared before the answer suffix (no source replayed)."""
    S, T = nets.Wi.shape[0], 4 + d + 4
    reset = None
    if reset_query:
        reset = torch.zeros(S, T, dtype=torch.bool, device=F.device)
        reset[:, T - 4] = True
    outs = []
    with torch.no_grad():
        for c in range(0, F.shape[1], EP_CHUNK):
            sl = slice(c, c + EP_CHUNK)
            lp = answer_logp(nets, episode_fields(F[:, sl], P[:, sl], d, prefix[:, sl], None if flips is None else flips[:, sl]), E, reset)
            outs.append(-lp.gather(-1, F[:, sl][..., None]).squeeze(-1) / LOG2)
    pos = torch.cat(outs, 1)
    return pos.sum(-1), pos


def evaluate_fresh(nets, ev, E, prefix_common, teacher_E):
    """ev: the eval bank aligned with the networks: F, P (S, n, 4), flips (S, n, 4, 2), u (S, n, 4). prefix_common (S, n, 4): theta_0's
    replay prefixes on that bank; teacher_E: theta_E aligned with the networks (the common-prefix diagnostic's intact scorer)."""
    res = {}
    for d in (0, 4, 8):
        for rq in (False, True):
            j, pos = joint_nll_bits(nets, ev["F"], ev["P"], d, ev["F"], ev["flips"], E, rq)
            res[f"nll_d{d}_{'reset' if rq else 'normal'}"] = j.cpu()
            if d == 4 and not rq:
                res["nll_pos_d4"] = pos.cpu()
    toks, kls = [], []
    with torch.no_grad():
        for c in range(0, ev["F"].shape[1], EP_CHUNK):
            sl = slice(c, c + EP_CHUNK)
            F, P, fl = ev["F"][:, sl], ev["P"][:, sl], ev["flips"][:, sl]
            pre = torch.cat([write_fields(F, P, fl), blank_fields(F.shape[:-1], 4, F.device)], -2)
            toks.append(rollout(nets, pre, E, ev["u"][:, sl]).cpu())
            lpt = answer_logp(teacher_E, episode_fields(F, P, 4, prefix_common[:, sl]), E)
            lps = answer_logp(nets, episode_fields(F, P, 4, prefix_common[:, sl], fl), E)
            kls.append((kl_rows(lpt, lps).sum(-1) / LOG2).cpu())
    res["rollout_d4"] = torch.cat(toks, 1).to(torch.int8)
    res["kl_from_intact_E_on_replay_prefix_d4"] = torch.cat(kls, 1)
    return res


def evaluate_stable(nets, tables, u, E):
    """Query-only input, state cleared (no writes, no world id): joint NLL (bits, per position) of each network's own table and of its
    complement; rollouts with uniforms u (S, n, 4). tables (S, 4) long."""
    res = {}
    with torch.no_grad():
        for name, tab in (("own", tables), ("complement", 3 - tables)):
            lp = answer_logp(nets, query_fields(tab[:, None]), E)            # (S, 1, 4, 4)
            res[f"nll_{name}_table"] = (-lp.gather(-1, tab[:, None, :, None]).squeeze(-1).squeeze(1) / LOG2).cpu()
        res["rollout"] = rollout(nets, torch.zeros(*u.shape[:2], 0, NF, device=u.device), E, u).cpu().to(torch.int8)
    return res


# ------------------------------------------------------------------ the campaign
def run(a, out, emit):
    dev = a.device
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    S = len(seeds)
    E = embedding().to(dev)
    timing, t_all = {}, time.perf_counter()
    ck = out / "checkpoints"
    ck.mkdir()

    # ---- preparation: theta_0 (receiver) and theta_E (teacher) per seed
    pre, pre_names, pre_diag = pretrain(seeds, a.pretrain_steps, a.batch, E, dev, timing)
    torch.save(dict(names=pre_names, loss=pre_diag), out / "pretrain-diagnostics.pt")
    for k, (s, role) in enumerate(pre_names):
        torch.save(pre.state(k), ck / f"{role}-seed{s}.pt")
    theta0 = pre.take([2 * k for k in range(S)])
    thetaE = pre.take([2 * k + 1 for k in range(S)])

    # ---- banks, schedules and evaluation sets (per seed; shared by all rows of that seed)
    t0 = time.perf_counter()
    per = {k: [] for k in ("F", "P", "der", "ix", "flips", "u", "Ps", "us", "eF", "eP", "eflips", "eu", "eu_replay", "corrupt", "table")}
    for s in seeds:
        F, P = draw(gen(s, "adapt/bank"), a.bank)
        per["F"].append(F), per["P"].append(P), per["der"].append(derangement(gen(s, "adapt/donor"), a.bank))
        per["ix"].append(torch.randint(0, a.bank, (a.adapt_steps, a.batch), generator=gen(s, "adapt/schedule")))
        per["flips"].append(flips_of(gen(s, "adapt/bsc"), (a.adapt_steps, a.batch)))
        per["u"].append(torch.rand(a.adapt_steps, a.batch, 4, generator=gen(s, "adapt/uniforms")))
        per["Ps"].append(draw(gen(s, "stable/order"), a.adapt_steps * a.batch)[1].view(a.adapt_steps, a.batch, 4))
        per["us"].append(torch.rand(a.adapt_steps, a.batch, 4, generator=gen(s, "stable/uniforms")))
        eF, eP = draw(gen(s, "eval/bank"), a.eval)
        per["eF"].append(eF), per["eP"].append(eP)
        per["eflips"].append(flips_of(gen(s, "eval/bsc"), (a.eval,)))
        per["eu"].append(torch.rand(a.eval, 4, generator=gen(s, "eval/uniforms")))
        per["eu_replay"].append(torch.rand(a.eval, 4, generator=gen(s, "eval/replay-uniforms")))
        per["corrupt"].append(torch.randint(0, 4, (a.eval, 4), generator=gen(s, "qual/corrupt-prefix")))
        # the stable world: its own stream, independent of pretraining and of every other stream
        per["table"].append(torch.randint(0, 4, (4,), generator=gen(s, "stable/world")))
    X = {k: torch.stack(v).to(dev) for k, v in per.items()}   # leading axis: seed
    ev = dict(F=X["eF"], P=X["eP"], flips=X["eflips"], u=X["eu"])
    torch.save(dict(seeds=seeds, tables=X["table"].cpu(), derangements=X["der"].cpu()), out / "manifest-worlds-donors.pt")
    timing["banks_s"] = time.perf_counter() - t0

    # ---- replay prefixes: frozen theta_0 on the noisy view (fresh) and query-only theta_0 (stable), with the fixed uniforms
    t0 = time.perf_counter()
    rep, srep, erep = [], [], []
    sc = max(1, EP_CHUNK // a.batch)
    with torch.no_grad():
        ar = torch.arange(S, device=dev)[:, None, None]
        for i0 in range(0, a.adapt_steps, sc):
            ix = X["ix"][:, i0:i0 + sc]                                      # (S, sc, B)
            F, P = X["F"][ar, ix], X["P"][ar, ix]
            pre_f = torch.cat([write_fields(F, P, X["flips"][:, i0:i0 + sc]), blank_fields(F.shape[:-1], 4, dev)], -2)
            n = ix.shape[1] * a.batch
            rep.append(rollout(theta0, pre_f.reshape(S, n, -1, NF), E, X["u"][:, i0:i0 + sc].reshape(S, n, 4)).view(S, -1, a.batch, 4))
            srep.append(rollout(theta0, torch.zeros(S, n, 0, NF, device=dev), E, X["us"][:, i0:i0 + sc].reshape(S, n, 4)).view(S, -1, a.batch, 4))
        for c in range(0, a.eval, EP_CHUNK):
            sl = slice(c, c + EP_CHUNK)
            pre_f = torch.cat([write_fields(ev["F"][:, sl], ev["P"][:, sl], ev["flips"][:, sl]), blank_fields(ev["F"][:, sl].shape[:-1], 4, dev)], -2)
            erep.append(rollout(theta0, pre_f, E, X["eu_replay"][:, sl]))
    replay, sreplay, ev_replay = torch.cat(rep, 1), torch.cat(srep, 1), torch.cat(erep, 1)
    sync(dev)
    timing["replay_prefixes_s"] = time.perf_counter() - t0
    torch.save(dict(replay=replay.cpu().to(torch.int8), stable_replay=sreplay.cpu().to(torch.int8), eval_replay=ev_replay.cpu().to(torch.int8)),
               out / "prefix-banks.pt")

    # ---- qualification (the eval bank only measures; nothing is selected with it)
    t0 = time.perf_counter()
    qual = {}
    for name, nets, view in (("teacher_clean", thetaE, None), ("teacher_noisy", thetaE, ev["flips"]),
                             ("receiver_clean", theta0, None), ("receiver_noisy", theta0, ev["flips"])):
        qual[name] = (joint_nll_bits(nets, ev["F"], ev["P"], 4, ev["F"], view, E)[0].mean(1) / 4).tolist()
    qual["teacher_clean_corrupted_prefix"] = (joint_nll_bits(thetaE, ev["F"], ev["P"], 4, X["corrupt"], None, E)[0].mean(1) / 4).tolist()
    qual.update(seeds=seeds, floor_bits_per_tag=FLOOR, uniform_bits_per_tag=2.0)
    (out / "qualification.json").write_text(json.dumps(qual, indent=1))
    emit(dict(cell="qualification", **qual))
    timing["qualification_s"] = time.perf_counter() - t0

    # ---- the adaptation stacks: F1-F10 and C1-C4 per seed, every network starting at its seed's theta_0
    fslots = [(k, r) for k in range(S) for r in FRESH]
    sslots = [(k, r) for k in range(S) for r in STABLE]
    fk = torch.tensor([k for k, _ in fslots], device=dev)
    sk = torch.tensor([k for k, _ in sslots], device=dev)
    fnets, snets = theta0.take(fk).clone(), theta0.take(sk).clone()
    use_E = torch.tensor([FROWS[r][0] != "0" for _, r in fslots], device=dev)
    fteach = Nets(*(torch.where(use_E.view(-1, 1, 1), we[fk], w0[fk]).contiguous() for we, w0 in zip(thetaE.params(), theta0.params())))
    steach = thetaE.take(sk)
    f_reset = torch.tensor([FROWS[r][2] == "wiped" for _, r in fslots], device=dev)[:, None].expand(len(fslots), 12).contiguous()
    s_reset = torch.tensor([SROWS[r][1] == "wiped" for _, r in sslots], device=dev)[:, None].expand(len(sslots), 12).contiguous()
    on_idx = torch.tensor([j for j, (_, r) in enumerate(fslots) if FROWS[r][1] == "student"], device=dev)
    is_labels = torch.tensor([FROWS[r][0] == "labels" for _, r in fslots], device=dev)
    donor = torch.tensor([r == "F10" for _, r in fslots], device=dev)
    stab_tab = torch.stack([X["table"][k] if SROWS[r][0] == "C" else 3 - X["table"][k] for k, r in sslots])
    emit(dict(cell="manifest", fresh_slots=[[seeds[k], r] for k, r in fslots], stable_slots=[[seeds[k], r] for k, r in sslots],
              tables={str(seeds[k]): X["table"][k].tolist() for k in range(S)}))

    marks = sorted({0, a.adapt_steps // 2, a.adapt_steps})
    ev_f = {k: v[fk] for k, v in ev.items()}

    def evaluate(step):
        t = time.perf_counter()
        res = {}
        for idx in chunk_idx(len(fslots), NET_CHUNK):
            ii = torch.tensor(idx, device=dev)
            part = evaluate_fresh(fnets.take(ii), {k: v[ii] for k, v in ev_f.items()}, E, ev_replay[fk[ii]], thetaE.take(fk[ii]))
            for key, v in part.items():
                res.setdefault(key, []).append(v)
        res = {k: torch.cat(v) for k, v in res.items()}
        sres = evaluate_stable(snets, stab_tab, ev["u"][sk], E)
        torch.save(dict(step=step, fresh_slots=fslots, stable_slots=sslots, fresh=res, stable=sres), out / f"eval-step{step}.pt")
        if step:
            torch.save(dict(fresh=[fnets.state(i) for i in range(len(fslots))], stable=[snets.state(i) for i in range(len(sslots))],
                            fresh_slots=fslots, stable_slots=sslots), ck / f"students-step{step}.pt")
        eFc = ev_f["F"].cpu()
        for i, (k, r) in enumerate(fslots):
            emit(dict(cell="eval", step=step, seed=seeds[k], row=r,
                      **{f"{key}_bits_per_tag": float(res[key][i].mean() / 4) for key in res if key.startswith("nll_d")},
                      rollout_vector_acc=float((res["rollout_d4"][i].long() == eFc[i]).all(-1).float().mean()),
                      rollout_bit_acc=float((bits(res["rollout_d4"][i].long()) == bits(eFc[i])).float().mean()),
                      kl_from_intact_E_bits=float(res["kl_from_intact_E_on_replay_prefix_d4"][i].mean())))
        for i, (k, r) in enumerate(sslots):
            emit(dict(cell="eval_stable", step=step, seed=seeds[k], row=r, table=stab_tab[i].tolist(),
                      nll_own_bits_per_tag=float(sres["nll_own_table"][i].mean()),
                      nll_complement_bits_per_tag=float(sres["nll_complement_table"][i].mean()),
                      rollout_table_acc=float((sres["rollout"][i].long() == stab_tab[i].cpu()).all(-1).float().mean())))
        sync(dev)
        timing["evaluation_s"] = timing.get("evaluation_s", 0.0) + time.perf_counter() - t

    params = fnets.params() + snets.params()
    for w in params:
        w.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    diag = {"fresh_loss": torch.empty(a.adapt_steps, len(fslots), device=dev), "stable_loss": torch.empty(a.adapt_steps, len(sslots), device=dev)}
    arS = torch.arange(S, device=dev)[:, None]
    t_upd = 0.0
    for i in range(a.adapt_steps + 1):
        if i in marks:
            evaluate(i)
        if i == a.adapt_steps:
            break
        t = time.perf_counter()
        ix = X["ix"][:, i]                                                    # (S, B)
        Fi, Pi = X["F"][arS, ix][fk], X["P"][arS, ix][fk]                     # per fresh slot (Sf, B, 4)
        Fd = X["F"][arS, X["der"][arS, ix]][fk]
        stud_pre = torch.cat([write_fields(Fi, Pi, X["flips"][:, i][fk]), blank_fields(Fi.shape[:-1], 4, dev)], -2)
        prefix = replay[fk, i].clone()
        if len(on_idx):
            with torch.no_grad():
                prefix[on_idx] = rollout(fnets.take(on_idx), stud_pre[on_idx], E, X["u"][:, i][fk[on_idx]])
        qf = query_fields(prefix)
        lps = answer_logp(fnets, torch.cat([stud_pre, qf], -2), E)
        Ft = torch.where(donor.view(-1, 1, 1), Fd, Fi)
        with torch.no_grad():
            lpt = answer_logp(fteach, torch.cat([write_fields(Ft, Pi), blank_fields(Fi.shape[:-1], 4, dev), qf], -2), E, f_reset)
        ce = -lps.gather(-1, Fi[..., None]).squeeze(-1)
        floss = bsum_mean(torch.where(is_labels.view(-1, 1, 1), ce, kl_rows(lpt, lps)) * 4)   # sum over positions, mean over episodes
        sq = query_fields(sreplay[sk, i])
        lps_s = answer_logp(snets, sq, E)
        Ps = X["Ps"][:, i][sk]
        with torch.no_grad():
            st_in = torch.cat([write_fields(stab_tab[:, None].expand(-1, a.batch, 4), Ps), blank_fields(Ps.shape[:-1], 4, dev), sq], -2)
            lpt_s = answer_logp(steach, st_in, E, s_reset)
        sloss = bsum_mean(kl_rows(lpt_s, lps_s) * 4)
        opt.zero_grad(set_to_none=True)
        (floss.sum() + sloss.sum()).backward()
        opt.step()
        diag["fresh_loss"][i], diag["stable_loss"][i] = floss.detach(), sloss.detach()
        sync(dev)
        t_upd += time.perf_counter() - t
    timing["adaptation_updates_s"] = t_upd
    for w in params:
        w.requires_grad_(False)
    if not all(torch.isfinite(v).all() for v in diag.values()):
        raise RuntimeError("non-finite adaptation loss")
    torch.save(dict(fresh_slots=fslots, stable_slots=sslots, **{k: v.cpu() for k, v in diag.items()}), out / "adaptation-diagnostics.pt")
    timing["total_s"] = time.perf_counter() - t_all
    if str(dev).startswith("cuda"):
        timing["peak_gpu_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
    counts = dict(seeds=S, pretrainings=2 * S, adaptations=len(fslots) + len(sslots),
                  model_updates=2 * S * a.pretrain_steps + (len(fslots) + len(sslots)) * a.adapt_steps, evaluation_checkpoints=len(marks))
    (out / "timing.json").write_text(json.dumps(dict(timing, counts=counts), indent=1))
    emit(dict(cell="timing", **timing, **counts))


def chunk_idx(n, size):
    return [list(range(i, min(n, i + size))) for i in range(0, n, size)]


def derangement(g, n):
    """A permutation without fixed points (redrawn until none; expected ~e draws)."""
    while True:
        p = torch.randperm(n, generator=g)
        if not (p == torch.arange(n)).any():
            return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--pretrain-steps", type=int, default=2000)
    ap.add_argument("--adapt-steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--bank", type=int, default=8192)
    ap.add_argument("--eval", type=int, default=8192)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    meta = dict(status="running", version=VERSION, design=DESIGN, args={k: str(v) for k, v in vars(a).items()},
                floor_bits_per_tag=FLOOR, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    with (a.out / "rows.jsonl").open("a", buffering=1) as fh:
        try:
            run(a, a.out, lambda row: fh.write(json.dumps(row, allow_nan=False) + "\n"))
            meta.update(status="completed")
        except BaseException as e:
            meta.update(status="failed", error=repr(e))
            raise
        finally:
            meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            (a.out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
