"""Read-only frozen-state replay and information calculations for the eight-bit tagged channel."""
import hashlib
import itertools
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from scipy.special import entr, softmax
from scipy.spatial.distance import cdist, pdist
import torch

torch.set_num_threads(1)
# All inputs are read from the in-repo folder inputs/ (see inputs/check_inputs.sh).
ROOT = Path(__file__).resolve().parent / "inputs"


def _check_inputs():
    """Fail loudly, listing every expected input that is absent or differs from its recorded checksum."""
    bad = []
    for line in (ROOT / "EXPECTED.sha256").read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        path = ROOT / rel
        if not path.exists():
            bad.append(f"missing   {rel}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            bad.append(f"mismatch  {rel}")
    for rel in (ROOT / "EXPECTED-NO-CHECKSUM.txt").read_text().split():
        if not (ROOT / rel).exists():
            bad.append(f"missing   {rel}   (no recorded checksum)")
    if bad:
        raise FileNotFoundError(
            f"{len(bad)} required input(s) are not in {ROOT} with the recorded checksum:\n  "
            + "\n  ".join(bad) + "\nSee inputs/check_inputs.sh.")


_check_inputs()
CODE = ROOT / "code/memory-channel/distilled-echo"
sys.path.insert(0, str(CODE / "05-tagged-channel"))
sys.path.insert(0, str(CODE / "06-r2-tagged"))
import tagged_learning as T
import r2_fdiv as fd

RAW = ROOT / "raw/tagged-students-dense/checkpoints"
TABLE = np.array(list(itertools.product(range(4), repeat=4)))
BITS = ((np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1)
ORDERS = np.array(list(itertools.permutations(range(4))))
DIST = np.count_nonzero(BITS[:, None] != BITS[None], axis=-1)
CHANNEL = .1 ** DIST * .9 ** (8 - DIST)
CLEAN_PROB = .1 + .8 * BITS
CEILING = 8 * (1 - (entr(.1) + entr(.9)) / np.log(2))
CLOCKS = ["pre"] + [f"write{i}" for i in range(1, 5)] + [f"blank{i}" for i in range(1, 5)] + [f"query{i}" for i in range(1, 5)]


def rng(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "little"))


def entropy(p):
    return entr(np.clip(p, 0., 1.)).sum(axis=-1) / np.log(2)


def bit_information(prob):
    prob = prob.clip(0., 1.)
    return 1 - (entr(prob) + entr(1 - prob)) / np.log(2)


def student(seed, arm, updates):
    if updates == 0:
        state = torch.load(RAW / f"receiver-seed{seed}.pt", weights_only=True)
        if "state" in state:
            state = state["state"]
    else:
        ck = torch.load(RAW / f"students-step{updates}.pt", weights_only=True)
        i = ck["fresh_slots"].index((seed, arm))
        state = ck["fresh"][i]
    return T.Nets.stack([state], "cpu")


tabs = torch.tensor(np.tile(TABLE, (24, 1)))
orders = torch.tensor(np.repeat(ORDERS, 256, axis=0))
E = T.embedding()
PRE = T.port(torch.cat([T.write_fields(tabs, orders), T.blank_fields((len(tabs),), 4)], 1)[None], E)


@torch.no_grad()
def gru_ports(net):
    gates = net.gates_in(PRE)
    h = torch.zeros(1, len(tabs), T.H)
    prefix = torch.zeros(len(tabs), 4, dtype=torch.long)
    code = np.zeros(len(tabs), dtype=np.int64)
    yield h[0].numpy().reshape(24, 256, -1), None
    for t in range(12):
        if t < 8:
            g = gates[:, :, t]
        else:
            query = T.query_fields(prefix)[:, t-8:t-7]
            g = net.gates_in(T.port(query[None], E))[:, :, 0]
        h = net.step(h, g)
        if t >= 8:
            token = net.logits(h)[0].argmax(-1)
            prefix[:, t-8] = token
            code = 4 * code + token.numpy()
        yield h[0].numpy().reshape(24, 256, -1), code.reshape(24, 256) if t >= 8 else None


def noisy_information(mu, sigma, key, samples, clean_input=False):
    """Average posterior entropy over independent uniform G and Gaussian draws within each order."""
    r = rng("information", *key)
    joint, bits = [], []
    for bank in mu:
        z = bank[r.integers(256, size=samples)] + sigma * r.standard_normal((samples, bank.shape[1]))
        post = softmax(cdist(z, bank, "sqeuclidean") * (-.5 / sigma**2), axis=1)
        joint.append(8 - entropy(post if clean_input else post @ CHANNEL))
        bits.append(bit_information(post @ (BITS if clean_input else CLEAN_PROB)))
    joint = np.array(joint)
    return (float(joint.mean()), float(np.sqrt(joint.var(axis=1, ddof=1).sum() / samples) / len(mu)),
            np.mean(bits, axis=(0, 1)))


def exact_output(code, clean_input=False):
    joint, bit = [], []
    for row in code:
        unique, inverse, counts = np.unique(row, return_inverse=True, return_counts=True)
        sums = np.zeros((len(unique), 256))
        np.add.at(sums, inverse, np.eye(256) if clean_input else CHANNEL)
        post = sums / counts[:, None]
        joint.append(np.average(8 - entropy(post), weights=counts))
        bit.append(np.average(bit_information(post @ BITS), axis=0, weights=counts))
    return np.mean(joint), np.mean(bit, axis=0)


def permtests(bank, sigma, key, categorical=False, n=96, permutations=511, flip_rate=.1):
    """Fixed order 0123. True bit = high bit of role 0. Independent conditional samples."""
    r = rng("kernel", *key)
    y = np.repeat([0, 1], n // 2)
    clean = r.integers(128, size=n) + 128 * y
    flip = (r.random((n, 8)) < flip_rate) @ (2 ** np.arange(7, -1, -1))
    record = bank[clean ^ flip]
    if categorical:
        K = (record[:, None] == record[None, :]).astype(float)
    else:
        record = record + sigma * r.standard_normal(record.shape)
        dist = pdist(record, "sqeuclidean")
        K = np.exp(-cdist(record, record, "sqeuclidean") / max(2*np.median(dist), 1e-15))
    H = K - K.mean(axis=0) - K.mean(axis=1)[:, None] + K.mean()
    vals, U = np.linalg.eigh(H)
    vals = np.maximum(0., vals)
    signs = np.column_stack([2*y-1] + [r.permutation(2*y-1) for _ in range(permutations)])
    powers = (U.T @ signs)**2
    # Squared difference of empirical class mean embeddings; pooled ridge-Pearson variational statistic.
    out = {}
    for name, weights in [("mmd2", 4*vals/n**2), ("pearson_ridge", vals/(vals+n*.05)/n)]:
        values = weights @ powers
        out[name] = float(values[0])
        out[name+"_p"] = (1 + np.count_nonzero(values[1:] >= values[0]-1e-13))/(1 + permutations)
    if categorical:
        # The JS similarity of two one-hot vectors is their equality kernel.
        J=K
    else:
        # Fixed, label-blind landmarks indexed by received histories; test records are fresh draws.
        anchors=bank[np.arange(0,256,17)]
        distance=cdist(record,anchors,"sqeuclidean")
        prob=softmax(-distance/max(np.median(distance),1e-15),axis=1)
        J=1.-cdist(prob,prob,"jensenshannon")**2/np.log(2.)
        # scipy can return NaN from roundoff on nearly coincident probability vectors.
        if not np.isfinite(J).all():
            from scipy.special import rel_entr
            mixture=.5*(prob[:,None]+prob[None,:])
            J=1-(rel_entr(prob[:,None],mixture)+rel_entr(prob[None,:],mixture)).sum(-1)/(2*np.log(2))
    values=4*(signs*(J@signs)).sum(axis=0)/n**2
    out["js_kernel_mmd2"]=float(values[0])
    out["js_kernel_mmd2_p"]=(1+np.count_nonzero(values[1:]>=values[0]-1e-13))/(1+permutations)
    return out


def original_tests(bank, sigma, key, n=32, perms=99, categorical=False, flip_rate=.1, bit_index=0):
    """Archived directional KALE and DrMMD on independence, fixed .05 ridge, one median bandwidth."""
    r=rng("archived", *key)
    # Independent joint and product samples, same population recording law for both groups.
    g=r.integers(256,size=2*n)
    label=(BITS[g,bit_index] ^ (r.random(2*n)<flip_rate)).astype(int)
    label[:n]=r.integers(2,size=n)
    x=bank[g]
    if categorical: K=(x[:,None]==x[None,:]).astype(float)
    else:
        x=x+sigma*r.standard_normal(x.shape)
        K=np.exp(-cdist(x,x,"sqeuclidean")/max(2*np.median(pdist(x,"sqeuclidean")),1e-15))
    K=torch.tensor(K*(label[:,None]==label[None,:]),dtype=torch.float64)
    ids=np.stack([np.arange(2*n)]+[r.permutation(2*n) for _ in range(perms)])
    a,b=ids[:,:n],ids[:,n:]
    blocks=[K[i[:,:,None],j[:,None,:]] for i,j in [(a,a),(b,b),(a,b)]]
    result={}
    for name,func in [('drmmd',fd.drmmd),('kale',fd.kale)]:
        values=func(*blocks, .05, symmetric=False).numpy()
        assert np.isfinite(values).all()
        result[name]=values[0]
        result[name+'_p']=(1+(values[1:]>=values[0]-1e-12).sum())/(perms+1)
    return result
