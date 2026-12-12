"""Shared definitions for the tagged-source analyses: source, event port, batched GRU students and information estimates.

Everything is batched in PyTorch and runs on a GPU when one is available (--device cpu works, more slowly).
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

ROLES, SYMBOLS, HIDDEN, FIELDS, PORT, FLIP = 4, 4, 32, 16, 32, 0.1
TABLES = torch.tensor(list(itertools.product(range(SYMBOLS), repeat=ROLES)))      # 256 payload tables
ORDERS = torch.tensor(list(itertools.permutations(range(ROLES))))                 # 24 public orders
TABLE_BITS = torch.stack([TABLES // 2, TABLES % 2], -1).reshape(256, 8)
HAMMING = (TABLE_BITS[:, None] != TABLE_BITS[None]).sum(-1)
CHANNEL = FLIP ** HAMMING.double() * (1 - FLIP) ** (8 - HAMMING.double())         # p(received table | source table)
AVAILABLE_BITS = 8 * (1 + FLIP * math.log2(FLIP) + (1 - FLIP) * math.log2(1 - FLIP))
BAYES_TAG, BAYES_VECTOR = 0.81, 0.81 ** 4
ARM_GROUPS = {"intact teacher": ["F1", "F2", "F3", "F4"], "cleared teacher": ["F5", "F6", "F7", "F8"],
              "true labels": ["F9"], "wrong-content teacher": ["F10"]}


def arguments(description):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder that holds the downloaded data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap


def load(path):
    import numpy as np
    safe = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]
    torch.serialization.add_safe_globals(safe)
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def port_matrix(device):
    """The fixed 32 x 16 map with orthonormal columns used by the learning study."""
    seed = int.from_bytes(hashlib.sha256(b"tagged-channel/learning/1/port/embedding").digest()[:8], "little") & (2 ** 63 - 1)
    q, r = torch.linalg.qr(torch.randn(PORT, FIELDS, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).to(device)


def write_fields(tables, orders, flips=None):
    """(n, 4) tables and orders -> (n, 4, 16) event fields."""
    bits = torch.stack([tables // 2, tables % 2], -1)
    if flips is not None:
        bits = bits ^ flips
    bits = bits.gather(1, orders[..., None].expand(-1, -1, 2))
    f = torch.zeros(*orders.shape, FIELDS, dtype=torch.float64, device=tables.device)
    f[..., :4] = torch.nn.functional.one_hot(orders, 4).double()
    f[..., 4:6], f[..., 6] = 2 * bits.double() - 1, 1
    return f


def blank_fields(n, delay, device):
    f = torch.zeros(n, delay, FIELDS, dtype=torch.float64, device=device)
    f[..., 7] = 1
    return f


class Students:
    """A stack of B GRU students sharing one port; every method is batched over the students."""

    def __init__(self, tensors, device):
        get = lambda k: torch.stack([t[k].double() for t in tensors]).to(device)
        wi, wh, wo = get("Wi"), get("Wh"), get("Wo")
        self.wi, self.bi, self.wh, self.bh, self.wo, self.bo = wi[:, :-1], wi[:, -1:], wh[:, :-1], wh[:, -1:], wo[:, :-1], wo[:, -1:]
        self.port, self.B = port_matrix(device), len(wi)

    def step(self, h, x):
        a, b = x @ self.wi + self.bi, h @ self.wh + self.bh
        r, z = torch.sigmoid(a[..., :HIDDEN] + b[..., :HIDDEN]), torch.sigmoid(a[..., HIDDEN:2 * HIDDEN] + b[..., HIDDEN:2 * HIDDEN])
        return (1 - z) * torch.tanh(a[..., 2 * HIDDEN:] + r * b[..., 2 * HIDDEN:]) + z * h

    def state(self, fields):
        """fields (n, T, 16), the same inputs for every student -> (B, n, 32)."""
        x = fields @ self.port.T
        h = torch.zeros(self.B, len(x), HIDDEN, dtype=torch.float64, device=x.device)
        for t in range(x.shape[1]):
            h = self.step(h, x[None, :, t].expand(self.B, -1, -1))
        return h

    def answers(self, h):
        """Native greedy answers (B, n, 4); each query reads the previous greedy answer."""
        out, eye, n = [], torch.eye(4, dtype=torch.float64, device=h.device), h.shape[1]
        for j in range(ROLES):
            f = torch.zeros(self.B, n, FIELDS, dtype=torch.float64, device=h.device)
            f[..., j], f[..., 8] = 1, 1
            if j:
                f[..., 9:13] = eye[out[-1]]
            h = self.step(h, f @ self.port.T)
            out.append((h @ self.wo + self.bo).argmax(-1))
        return torch.stack(out, -1)


def run_folder(run):
    """Resolve the downloaded original six-seed artifact directory."""
    p = Path(run)
    return p / "artifacts" if (p / "artifacts").is_dir() else p


def learning_students(run, device, step=1000):
    """Load the ten fresh-content student arms for each of the six original seeds."""
    ck = load(run_folder(run) / f"checkpoints/students-step{step}.pt")
    slots = [(int(s), arm) for s, arm in ck["fresh_slots"]]
    if set(slots) != {(s, a) for s in range(6) for arms in ARM_GROUPS.values() for a in arms} or len(slots) != 60:
        raise ValueError("expected 60 original seed/arm pairs")
    return Students(ck["fresh"], device), slots


def enumerated_states(nets, device, delay=4):
    """(B, 24, 256, 32): the pre-query state for every public order and every received table."""
    tabs = TABLES.repeat(24, 1).to(device)
    orders = ORDERS.repeat_interleave(256, 0).to(device)
    return nets.state(torch.cat([write_fields(tabs, orders), blank_fields(len(tabs), delay, device)], 1)).reshape(nets.B, 24, 256, HIDDEN)


def entropy(p):
    return -(p * p.clamp_min(1e-30).log2()).sum(-1)


def answer_information(nets, states):
    """(B,): I(source; greedy answer vector | order) in bits, exact."""
    B = nets.B
    code = (nets.answers(states.reshape(B, -1, HIDDEN)) * torch.tensor([64, 16, 4, 1], device=states.device)).sum(-1).reshape(B, 24, 256)
    joint = torch.zeros(B, 24, 256, 256, dtype=torch.float64, device=states.device)
    ch = CHANNEL.to(states.device)
    joint.scatter_add_(3, code[:, :, None].expand(-1, -1, 256, -1), ch[None, None].expand(B, 24, -1, -1))
    return (entropy(joint.mean(2)) - entropy(joint).mean(2)).mean(1)


def state_information(states, scale, eta, samples, gen, source_channel=True):
    """(value, standard error) per leading batch entry: I(source; state / scale + eta * Gaussian | order), bits.

    states (B, O, 256, d). The posterior over the 256 tables is exact; the average over noise is Monte Carlo.
    source_channel: the recorder observes a source received through the bit-flip channel (students) or directly (producers).
    """
    dev, (B, O, _, d) = states.device, states.shape
    ch = CHANNEL.to(dev)
    out = torch.empty(B, O, samples, dtype=torch.float64, device=dev)
    for b in range(B):
        mu = (states[b] / scale[b]).float()
        src = torch.randint(0, 256, (O, samples), generator=gen, device=dev)
        got = torch.multinomial(ch.float()[src].reshape(-1, 256), 1, generator=gen).reshape(O, samples) if source_channel else src
        z = torch.gather(mu, 1, got[..., None].expand(-1, -1, d)) + eta * torch.randn(O, samples, d, generator=gen, device=dev)
        ll = -(torch.cdist(z, mu) ** 2) / (2 * eta ** 2)
        post = torch.softmax(ll, -1)                                            # single precision; agrees with double to 1e-5 bit
        out[b] = entropy(post @ ch.T.float() if source_channel else post).double()
    flat = out.reshape(B, -1)
    return 8 - flat.mean(1), flat.std(1) / math.sqrt(flat.shape[1])


def t_interval(x):
    from scipy.stats import t
    x = np.asarray(x, float)
    half = t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return x.mean(), x.mean() - half, x.mean() + half


def write_csv(path, header, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1) + "\n")
