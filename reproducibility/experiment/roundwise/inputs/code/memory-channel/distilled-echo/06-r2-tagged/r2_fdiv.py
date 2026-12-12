"""Regularized f-divergence kernel tests in PyTorch (R2 tagged-channel study).

Source and attribution
----------------------
Paper: M. Ribero, A. Schrab, A. Gretton, "Regularized f-Divergence Kernel Tests",
AISTATS 2026, arXiv:2601.19755v1. Reading notes:
distilled-echo/literature/f-divergence-kernel-tests/notes.md.

This module ports the released JAX statistics to torch and implements the
paper-only KALE objective and extra-permutation aggregation. The upstream is
google-research `f_divergence_tests`
(https://github.com/google-research/google-research/tree/master/f_divergence_tests),
commit b00f530f02442ee98b5b20c9f42a1c7767b57125 (2026-10-26). It is licensed
Apache-2.0. The code was read only, never imported or run. Files read, with
their sha256:

  divergence/likelihood_ratio.py            eee487f5ff533b50a7e56fe4c75097a1e61b9811a5248668ecd68a8abff402f4
  divergence/kernel.py                      1d0b2b558a38acd34e1351cd029ef9ef72fc691b9d0bd6b856fcc9287058ba6d
  hypothesis_test/fuse.py                   d1f3422068dc83b8e0ddb0e1acc3e94a5d7bc789d7d4c53331a1f37d49b8673e
  hypothesis_test/aggregation.py            9dbe626bb7c2cfeba7e1711cd68de4eec3dbc036692f75dd12e25534dc81d731
  hypothesis_test/hypothesis_test_utils.py  c81140be362eadeb01148ee6a9c7d61e22b53d3425f7821e56db77501fcbc823

Implemented statistics and algorithms
-------------------------------------
* KALE (key "kale") is Appendix A.7's regularized KL:
  (1+lambda) sup_h {1 + E_y h - E_x exp(h) - lambda ||h||_H^2/2}.
  Its positive convex dual is implemented locally from this objective using
  batched damped Newton, float64 arithmetic and a checked primal-dual gap
  (atol 1e-9 + rtol 1e-7 times the unscaled dual objective). Failure raises;
  a partial optimization is never silently returned as a statistic. The
  positive dual contains ||mu_y - E_x[v k(x,.)]||^2/(2 lambda), including the
  mu_y term missing from the extracted paper's displayed dual. No optimizer
  code was copied from a library. All permutations use identical tolerances.
* DrMMD uses the released directional closed form, including (1+lambda)/lambda,
  and agrees with the regularized chi-square definition of Appendix A.7.
* The released plug-in variational KL is retained as "plugin_kl", an optional
  diagnostic, separate from KALE and excluded from the default tests. Its
  witness is 1+log(max(r_hat, ratio_floor)); the default floor is 1e-3 and
  clamp counts are returned. It reuses ratio-fit samples for expectations.
* Hockey-Stick uses the released plug-in indicator witness 1(r_hat > gamma),
  strict inequality, and f*(u)=gamma*u. It also reuses ratio-fit samples.
* The released ratio is 1+2(1+lambda)/lambda times the chi-square bracket;
  paper Eq.4 instead scales the bracket by 1/lambda. "upstream" remains the
  explicit default for HS and the diagnostic; "paper" selects Eq.4. Neither
  setting affects KALE or DrMMD.
* The symmetric test statistic is the maximum over both directions. Gaussian
  kernels use exp(-d^2/(2 bw^2)). Bandwidths use pooled lower-median distance
  times (0.5,1,2), with positive-distance median then 1 as zero fallbacks;
  lambda uses (1e-3,1e-2,1e-1). These grids are the study's declared choices.
* Algorithm 1 fuses over configurations with kappa=sqrt(n(n-1)), uniform
  weights and std=sqrt(sum_pooled K^2/(n(n-1))). Identity is column zero;
  the individual p-value is (1+#{B reference permutations >= observed})/(B+1).
* f-Agg implements Algorithm 2's independent B EXTRA permutations, strict
  empirical inverse-CDF thresholds and 64-step bisection. Its Monte Carlo
  null rejection estimate is (1+extra rejections)/(B+1), an explicit
  conservative plus-one choice. The reported adjusted p is the smallest
  significance level at which the observed min-p crossing is accepted.
  This is Monte Carlo calibration, not an assertion of exact conditional
  calibration at finite B. Both ensembles and optimizer receipts are saved.
  The released single-ensemble jittered min-p helper remains available as
  fagg_pvalue for diagnostic compatibility, and is not used by the suite.

Layer survival and information
------------------------------
The independence test compares joint (Z,F) with product (Z,F') using a
Gaussian kernel on Z times delta(F=F'). Default disjoint halves use a cyclic
label derangement in the product half; under independence pooled rows are iid.
Under dependence the product rows have product marginals but reuse the source
half. split="thirds" uses three disjoint subsets for iid product rows too.
The product sample is X (denominator), the joint sample Y. Returned directional
yx values therefore target D(P_joint || P_product). KALE values are nat-based
regularized objectives and their division by log(2), NOT exact MI. DrMMD's
log1p is descriptive, NOT an MI bound. The primary grid point is (1,1e-2).
Frozen calibration includes public order as an observed one-hot feature:
I(F;Z,order)=I(F;Z|order), since payload and order are independent. Its exact
posterior reference is recomputed from the same saved, quantized codewords.

Relative MMD uses unbiased MMD U-statistics and first-order Hoeffding joint
covariance (Bounliphone et al. 2016 asymptotic normal test). The shared Kxx
term cancels. This implementation is a derivation from that asymptotic law,
not a line-by-line port of the printed finite-sample covariance. The
first-order approximation is unreliable when its variance is degenerate.

combine_pvalues uses exact Fisher survival for independent p-values via an
integer-shape gamma finite sum; the optional harmonic rule uses SciPy's Landau
survival function. Seeds, never repeated rows or checkpoints, are replications.

"""

from __future__ import annotations

import argparse
import math
import time
from typing import Iterable, Sequence

import torch

UPSTREAM = {
    "url": "https://github.com/google-research/google-research/tree/master/f_divergence_tests",
    "commit": "b00f530f02442ee98b5b20c9f42a1c7767b57125",
    "paper": "arXiv:2601.19755v1",
}

DEFAULT_BW_MULTS = (0.5, 1.0, 2.0)
DEFAULT_LAMS = (1e-3, 1e-2, 1e-1)
PRIMARY_CONFIG = (1.0, 1e-2)  # (bw_mult, lam), declared a priori
INFO_LABEL = "regularized estimate, not exact MI"
_KNOWN_STATS = ("kale", "drmmd", "hs", "plugin_kl")
STATISTIC_DEFINITIONS = {
    "kale": "Appendix A.7 KALE: (1+lambda) regularized KL variational supremum, positive convex dual solved with certified primal-dual gap",
    "plugin_kl": "diagnostic only: clamped released-code plug-in variational KL; NOT KALE",
    "drmmd": "DrMMD directional closed form (paper A.7), regularized chi-square discrepancy",
    "hs": "plug-in Hockey-Stick witness; symmetric maximum used for testing",
}
AGGREGATION_PROCEDURE = "paper Algorithm 2: independent extra permutations and threshold bisection; empirical inverse-CDF quantiles, conservative plus-one Monte Carlo calibration"


# --------------------------------------------------------------------------- kernels
def _to_tensor(a, device, dtype) -> torch.Tensor:
    t = torch.as_tensor(a)
    if t.ndim == 1:
        t = t[:, None]
    if t.ndim != 2:
        raise ValueError("test observations must be a matrix of rows and features")
    t = t.to(device=device, dtype=dtype)
    if not bool(torch.isfinite(t).all()):
        raise ValueError("test observations contain non-finite values")
    return t


def _sqdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d2 = (a * a).sum(-1)[:, None] + (b * b).sum(-1)[None, :] - 2.0 * (a @ b.T)
    return d2.clamp_min_(0.0)


def gaussian_kernel(d2: torch.Tensor, bw: float) -> torch.Tensor:
    """Upstream Gaussian kernel exp(-(d/bw)^2 / 2) from squared distances."""
    return torch.exp(-d2 / (2.0 * float(bw) ** 2))


def median_bandwidth(d2: torch.Tensor) -> float:
    """Lower median of pairwise distances over i<j, with positive/constant fallbacks."""
    n = d2.shape[0]
    iu = torch.triu_indices(n, n, 1, device=d2.device)
    d = d2[iu[0], iu[1]].sqrt()
    med = float(d.median())
    if med <= 0.0:
        pos = d[d > 0]
        med = float(pos.median()) if pos.numel() else 1.0
    return med


# ------------------------------------------------------------- statistics on blocks
def _scale(lam: float, ratio_scaling: str) -> float:
    if ratio_scaling == "upstream":
        return 2.0 * (1.0 + lam) / lam
    if ratio_scaling == "paper":
        return 1.0 / lam
    raise ValueError(f"ratio_scaling must be 'upstream' or 'paper', got {ratio_scaling!r}")


def _kale_dual(Kxx, Kyy, Kxy, lam, max_iter=100, gap_rtol=1e-7, gap_atol=1e-9):
    """A.7 KALE(P_y || P_x), solved through the positive convex dual.

    With v_i > 0 on the denominator sample, minimize
      mean(v log v - v + 1) + ||mu_y - mean(v_i k(x_i,.))||^2/(2 lambda).
    This follows by Fenchel duality from the A.7 supremum, including its
    (1+lambda) factor. The mu_y term is essential (absent in the extracted
    paper's printed dual). h=(mu_y-mean(v_i k(x_i,.)))/lambda supplies a
    feasible primal witness. Damped Newton uses batched solves and an Armijo
    line search; every permutation must satisfy the same primal-dual gap.
    Double precision is used for optimization, including on float32 kernels.
    """
    Kxx = Kxx.double()
    n = Kxx.shape[-1]
    a = Kxy.double().mean(-1)
    yy = Kyy.double().mean((-2, -1))
    v = torch.ones_like(a)

    def evaluate(v, with_primal=True):
        kv = (Kxx @ v[..., None])[..., 0] / n
        norm = (yy - 2 * (a * v).mean(-1) + (v * kv).mean(-1)).clamp_min(0)
        hx = (a - kv) / lam
        dual = (v * v.log() - v + 1).mean(-1) + norm / (2 * lam)
        if not with_primal:
            return dual
        hy_mean = (yy - (a * v).mean(-1)) / lam
        primal = 1 + hy_mean - hx.exp().mean(-1) - norm / (2 * lam)
        return dual, primal, hx

    for iteration in range(max_iter + 1):
        dual, primal, hx = evaluate(v)
        gap = dual - primal
        tol = gap_atol + gap_rtol * dual.abs()
        done = torch.isfinite(gap) & (gap >= -tol) & (gap <= tol)
        if bool(done.all()):
            return {"kale": (1 + lam) * primal,
                    "kale_dual": (1 + lam) * dual,
                    "kale_gap": (1 + lam) * gap.clamp_min(0),
                    "kale_iterations": torch.full_like(dual, iteration, dtype=torch.long)}
        if iteration == max_iter:
            raise RuntimeError("KALE Newton solve did not reach the declared primal-dual gap")
        grad = v.log() - hx  # n times the gradient of the dual
        hess = Kxx / (lam * n) + torch.diag_embed(1 / v)
        L, info = torch.linalg.cholesky_ex(hess)
        if bool((info != 0).any()):
            raise RuntimeError("KALE positive-dual Newton Hessian failed Cholesky")
        step = torch.cholesky_solve(grad[..., None], L)[..., 0]
        step = torch.where(done[..., None], torch.zeros_like(step), step)
        # Keep all iterates strictly inside the positive orthant.
        bound = torch.where(step > 0, 0.99 * v / step.clamp_min(1e-300), torch.full_like(v, float("inf")))
        rate = bound.amin(-1).clamp_max(1)
        slope = (grad * step).mean(-1)
        accepted = done.clone()
        next_v = v.clone()
        for _ in range(60):
            candidate = v - rate[..., None] * step
            candidate_dual = evaluate(candidate, with_primal=False)
            ok = torch.isfinite(candidate_dual) & (candidate_dual <= dual - 1e-4 * rate * slope)
            take = ok & ~accepted
            next_v = torch.where(take[..., None], candidate, next_v)
            accepted |= ok
            if bool(accepted.all()):
                break
            rate = torch.where(accepted, rate, rate * 0.5)
        if not bool(accepted.all()):
            raise RuntimeError("KALE Newton line search failed")
        v = next_v


def _directional(Kxx, Kyy, Kxy, lam, want, gamma=None, ratio_floor=1e-3,
                 ratio_scaling="upstream"):
    """All requested directional statistics D(P_y || P_x), x = denominator.

    DrMMD, the plug-in diagnostic and HS share a Cholesky. KALE has its own
    positive convex optimization. Leading batch dimensions are supported.
    """
    m = Kxx.shape[-1]
    eye = torch.eye(m, dtype=Kxx.dtype, device=Kxx.device)
    L, info = torch.linalg.cholesky_ex(Kxx + (m * lam) * eye)
    if bool((info != 0).any()):
        raise RuntimeError("Cholesky of K_xx + m*lam*I failed")
    a = Kxy.mean(-1)  # k_xy.mean(axis=1)
    b = Kxx.mean(-1)  # k_xx.mean(axis=1)
    sol = torch.cholesky_solve(torch.stack([a, b], -1), L)
    sa, sb = sol[..., 0], sol[..., 1]
    out = {}
    if "kale" in want:
        out.update(_kale_dual(Kxx, Kyy, Kxy, lam))
    if "drmmd" in want:
        part1 = Kyy.mean((-2, -1)) + Kxx.mean((-2, -1)) - 2.0 * Kxy.mean((-2, -1))
        part2 = -(a * sa).sum(-1)
        part3 = (b * sa).sum(-1) * 2.0
        part4 = -(b * sb).sum(-1)
        out["drmmd"] = (part1 + part2 + part3 + part4) / lam * (1.0 + lam)
    if "plugin_kl" in want or "hs" in want:
        c = _scale(lam, ratio_scaling)
        w = (sb - sa)[..., None]
        r_x = 1.0 + c * ((a - b) + (Kxx @ w)[..., 0])
        r_y = 1.0 + c * ((Kyy.mean(-1) - Kxy.mean(-2)) + (Kxy.transpose(-1, -2) @ w)[..., 0])
        if "plugin_kl" in want:
            rcx = r_x.clamp_min(ratio_floor)
            rcy = r_y.clamp_min(ratio_floor)
            g_y = 1.0 + torch.log(rcy)
            fstar_x = torch.exp((1.0 + torch.log(rcx)) - 1.0)
            out["plugin_kl"] = g_y.mean(-1) - fstar_x.mean(-1)
            out["plugin_kl_clamped"] = (r_x < ratio_floor).sum(-1) + (r_y < ratio_floor).sum(-1)
        if "hs" in want:
            if gamma is None:
                raise ValueError("hs needs gamma")
            gy = (r_y > gamma).to(Kxx.dtype)
            gx = (r_x > gamma).to(Kxx.dtype)
            out["hs"] = gy.mean(-1) - gamma * gx.mean(-1)
    return out


def _sym(Kxx, Kyy, Kxy, lam, name, symmetric, **kw):
    d = _directional(Kxx, Kyy, Kxy, lam, {name}, **kw)
    if not symmetric:
        return d
    e = _directional(Kyy, Kxx, Kxy.transpose(-1, -2), lam, {name}, **kw)
    out = {name: torch.maximum(d[name], e[name])}
    if name == "plugin_kl":
        out["plugin_kl_clamped"] = d["plugin_kl_clamped"] + e["plugin_kl_clamped"]
    return out


def drmmd(Kxx, Kyy, Kxy, lam, symmetric=True):
    """DrMMD (upstream closed form). Directional = D(P_y || P_x); symmetric = max."""
    return _sym(Kxx, Kyy, Kxy, lam, "drmmd", symmetric)["drmmd"]


def kale(Kxx, Kyy, Kxy, lam, symmetric=True):
    """Appendix A.7 regularized KL, optimized to a certified primal-dual gap."""
    return _sym(Kxx, Kyy, Kxy, lam, "kale", symmetric)["kale"]


def plugin_kl(Kxx, Kyy, Kxy, lam, symmetric=True, ratio_floor=1e-3,
              ratio_scaling="upstream", return_clamped=False):
    """Released plug-in KL diagnostic, kept separate from KALE."""
    out = _sym(Kxx, Kyy, Kxy, lam, "plugin_kl", symmetric, ratio_floor=ratio_floor,
               ratio_scaling=ratio_scaling)
    return (out["plugin_kl"], out["plugin_kl_clamped"]) if return_clamped else out["plugin_kl"]


def hockey_stick(Kxx, Kyy, Kxy, lam, gamma, symmetric=True, ratio_scaling="upstream"):
    """Hockey-Stick HS_gamma, gamma = e^eps (upstream / paper Eq. (9), strict >)."""
    return _sym(Kxx, Kyy, Kxy, lam, "hs", symmetric, gamma=gamma,
                ratio_scaling=ratio_scaling)["hs"]


def ratio_on(z, x, y, bw, lam, ratio_scaling="upstream", dtype=torch.float32, device=None):
    """Estimate dP_y/dP_x at points z (upstream `likelihood_ratio_yx_on_z`)."""
    device = device or (z.device if torch.is_tensor(z) else "cpu")
    z, x, y = (_to_tensor(t, device, dtype) for t in (z, x, y))
    k_zx = gaussian_kernel(_sqdist(z, x), bw)
    k_zy = gaussian_kernel(_sqdist(z, y), bw)
    k_xx = gaussian_kernel(_sqdist(x, x), bw)
    k_xy = gaussian_kernel(_sqdist(x, y), bw)
    m = k_xx.shape[0]
    L = torch.linalg.cholesky(k_xx + (m * lam) * torch.eye(m, dtype=dtype, device=device))
    first = k_zy.mean(1) - k_zx.mean(1)
    second = -(k_zx @ torch.cholesky_solve(k_xy.mean(1)[:, None], L))[:, 0]
    third = (k_zx @ torch.cholesky_solve(k_xx.mean(1)[:, None], L))[:, 0]
    return (first + second + third) * _scale(lam, ratio_scaling) + 1.0


# ---------------------------------------------------------------- fuse and f-Agg
def fuse(T: torch.Tensor, std: torch.Tensor, n: int) -> torch.Tensor:
    """Upstream fuse: T is (C, B+1), std (C,). Returns (B+1,)."""
    lam_reg = math.sqrt(float(n * (n - 1.0)))
    C = T.shape[0]
    return (torch.logsumexp(lam_reg * T / std[:, None], dim=0) - math.log(C)) / lam_reg


def fagg_pvalue(fused_all: torch.Tensor, jitter: torch.Tensor) -> float:
    """Upstream min-p aggregation. fused_all (K, B+1), column 0 = observed."""
    p_all = (fused_all[:, None, :] >= fused_all[:, :, None]).to(torch.float64).mean(-1)
    pmin = p_all.min(0).values + jitter.to(torch.float64)
    s = 1.0 - pmin
    return float((s >= s[0]).to(torch.float64).mean())


def fagg_extra_permutations(reference, extra, alpha):
    """Algorithm 2 with B independent extra permutations for calibration.

    Empirical quantiles are inverse empirical CDFs (strict rejection as in
    Algorithm 2). Rank comparisons below avoid rounding at quantile jumps.
    For a statistic t, p(t)=#{reference >= t}/(B+1); rejection at level u is
    equivalent to p(t) <= u, except u=1 where strictness is handled directly.
    The null rejection probability estimate uses (1+count)/(B_extra+1), a
    declared conservative finite-Monte-Carlo correction. The reported adjusted
    p is the smallest alpha at which the observed statistic can reject.
    """
    reference, extra = reference.double().cpu(), extra.double().cpu()
    B = extra.shape[1]
    observed_p = (reference >= reference[:, :1]).double().mean(1).min()
    extra_p = (reference[:, None, :] >= extra[:, :, None]).double().mean(-1).min(0).values
    # At u<1 the rank and empirical-quantile comparisons agree, including ties.
    risk = lambda u: float((1 + (extra_p <= u).sum()) / (B + 1))
    p = risk(observed_p) if float(observed_p) < 1 else 1.0
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = (lo + hi) / 2
        if risk(mid) <= alpha:
            lo = mid
        else:
            hi = mid
    # Decision via the exact rank crossing avoids bisection rounding at a jump.
    return dict(p_value=p, reject=p <= alpha, threshold_u=lo,
                threshold_bracket=[lo, hi], calibration_feasible_at_zero=risk(0.0) <= alpha,
                observed_min_p=float(observed_p),
                extra_min_p=extra_p, extra_permutations=B,
                calibration="(1 + extra rejections)/(B_extra+1); 64 bisection steps",
                procedure=AGGREGATION_PROCEDURE)


# ---------------------------------------------------------------------- engine
def _auto_chunk(n, itemsize, budget=1 << 30):
    return max(1, int(budget // (8 * n * n * itemsize)))


def _engine(D2, mask, n, stats, n_perm, alpha, gen, bw_mults, lams, gamma,
            ratio_floor, ratio_scaling, perm_chunk):
    """Fused permutation test on a pooled sample (first n = X, last n = Y)."""
    t0 = time.perf_counter()
    dev, dt = D2.device, D2.dtype
    if not bool(torch.isfinite(D2).all()):
        raise ValueError("kernel distances contain non-finite values")
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    stats = tuple(stats)
    bw_mults, lams = tuple(bw_mults), tuple(lams)
    if n < 2 or int(n_perm) != n_perm or n_perm < 1 or not 0 < alpha < 1:
        raise ValueError("need at least two samples per side, a positive integer permutation count and alpha in (0,1)")
    if not stats or len(set(stats)) != len(stats):
        raise ValueError("statistics must be nonempty and unique")
    if not bw_mults or not lams or any(not math.isfinite(float(v)) or v <= 0 for v in (*bw_mults, *lams)):
        raise ValueError("bandwidth multipliers and regularizers must be finite and positive")
    if not math.isfinite(ratio_floor) or ratio_floor <= 0 or (perm_chunk is not None and (int(perm_chunk) != perm_chunk or perm_chunk < 1)):
        raise ValueError("ratio floor must be positive and permutation chunk must be a positive integer")
    for s in stats:
        if s not in _KNOWN_STATS:
            raise ValueError(f"unknown statistic {s!r}")
    if "hs" in stats and (gamma is None or not math.isfinite(gamma) or gamma <= 0):
        raise ValueError("statistic 'hs' requires a finite positive gamma")
    med = median_bandwidth(D2)
    bws = [med * float(mu) for mu in bw_mults]
    configs = [(float(mu), bw, float(lam)) for mu, bw in zip(bw_mults, bws) for lam in lams]
    C, B = len(configs), int(n_perm)
    Ks = []
    for bw in bws:
        K = gaussian_kernel(D2, bw)
        if mask is not None:
            K = K * mask
        Ks.append(K)
    std_bw = [torch.sqrt((K ** 2).sum() / (n * (n - 1.0))) for K in Ks]
    std = torch.stack([std_bw[i] for i in range(len(bws)) for _ in lams])

    # randperm avoids biased tie ordering from sorting finite-precision uniforms.
    perms = torch.stack([torch.randperm(2 * n, generator=gen) for _ in range(2 * B)])
    perms = torch.cat([torch.arange(2 * n)[None, :], perms], 0).to(dev)  # col 0 = identity
    sym = {s: torch.empty(C, 2 * B + 1, dtype=torch.float64, device=dev) for s in stats}
    dyx = {s: torch.empty(C, dtype=torch.float64, device=dev) for s in stats}  # D(P_Y||P_X) at identity
    dxy = {s: torch.empty(C, dtype=torch.float64, device=dev) for s in stats}  # D(P_X||P_Y) at identity
    clamped = torch.zeros(C, dtype=torch.long, device=dev)
    clamped_yx = torch.zeros_like(clamped)
    kale_gap = torch.zeros(C, dtype=torch.float64, device=dev)
    kale_iterations = torch.zeros(C, dtype=torch.long, device=dev)
    chunk = perm_chunk or _auto_chunk(n, 16)  # includes float64 KALE Newton workspaces
    sync()
    t1 = time.perf_counter()
    want = set(stats)
    kw = dict(gamma=gamma, ratio_floor=ratio_floor, ratio_scaling=ratio_scaling)
    for start in range(0, 2 * B + 1, chunk):
        idx = perms[start:start + chunk]
        ix, iy = idx[:, :n], idx[:, n:]
        for bi, K in enumerate(Ks):
            Kxx = K[ix[:, :, None], ix[:, None, :]]
            Kyy = K[iy[:, :, None], iy[:, None, :]]
            Kxy = K[ix[:, :, None], iy[:, None, :]]
            for li, lam in enumerate(lams):
                c = bi * len(lams) + li
                d1 = _directional(Kxx, Kyy, Kxy, lam, want, **kw)
                d2 = _directional(Kyy, Kxx, Kxy.transpose(-1, -2), lam, want, **kw)
                for s in stats:
                    sym[s][c, start:start + idx.shape[0]] = torch.maximum(d1[s], d2[s])
                if start == 0:
                    for s in stats:
                        dyx[s][c], dxy[s][c] = d1[s][0], d2[s][0]
                    if "plugin_kl" in want:
                        clamped[c] = d1["plugin_kl_clamped"][0] + d2["plugin_kl_clamped"][0]
                        clamped_yx[c] = d1["plugin_kl_clamped"][0]
                if "kale" in want:
                    kale_gap[c] = torch.maximum(kale_gap[c], torch.maximum(d1["kale_gap"].max(), d2["kale_gap"].max()))
                    kale_iterations[c] = torch.maximum(kale_iterations[c], torch.maximum(d1["kale_iterations"].max(), d2["kale_iterations"].max()))
            del Kxx, Kyy, Kxy
    sync()
    t2 = time.perf_counter()

    res = {"n_per_side": n, "n_perm": B, "n_perm_extra": B, "n_perm_total": 2 * B, "alpha": alpha, "device": str(dev), "dtype": str(dt),
           "median_bw": med, "bandwidths": bws, "bw_mults": list(map(float, bw_mults)),
           "lams": list(map(float, lams)), "configs": configs, "gamma": gamma,
           "ratio_floor": ratio_floor, "ratio_scaling": ratio_scaling,
           "statistic_definitions": {s: STATISTIC_DEFINITIONS[s] for s in stats},
           "expectation_sample_split": "KALE and DrMMD are empirical A.7 regularized discrepancies; HS/plugin_kl reuse ratio-fit samples (released code, not Eq.3 splitting)",
           "std": std.cpu(), "stats": {}}
    fused_rows = []
    for s in stats:
        if not bool(torch.isfinite(sym[s]).all()):
            raise RuntimeError(f"non-finite {s} statistic; refusing a permutation p-value")
        f_all = fuse(sym[s], std, n)
        fused_rows.append(f_all)
        p = float((f_all[:B + 1] >= f_all[0]).to(torch.float64).mean())
        entry = {"fused_obs": float(f_all[0]), "fused_perm": f_all[1:B + 1].cpu(),
                 "fused_extra_perm": f_all[B + 1:].cpu(),
                 "estimator": STATISTIC_DEFINITIONS[s],
                 "p_value": p, "reject": p <= alpha,
                 "config_obs": sym[s][:, 0].cpu(),
                 "config_directional_yx": dyx[s].cpu(),
                 "config_directional_xy": dxy[s].cpu()}
        if s == "kale":
            entry.update(max_primal_dual_gap=kale_gap.cpu(), max_newton_iterations=kale_iterations.cpu(),
                         optimizer="positive convex dual, float64 batched damped Newton",
                         gap_rtol=1e-7, gap_atol=1e-9, max_iter=100)
        if s == "plugin_kl":
            entry["n_ratio_clamped"] = clamped.cpu()
            entry["n_ratio_clamped_directional_yx"] = clamped_yx.cpu()
        res["stats"][s] = entry
    fused = torch.stack(fused_rows).cpu()
    res["fagg"] = dict(stats=list(stats), **fagg_extra_permutations(fused[:, :B + 1], fused[:, B + 1:], alpha))
    t3 = time.perf_counter()
    res["timing"] = {"setup_s": t1 - t0, "permutations_s": t2 - t1, "total_s": t3 - t0,
                     "perm_chunk": chunk}
    return res


def _default_device(*arrays):
    for a in arrays:
        if torch.is_tensor(a):
            return a.device
    return torch.device("cpu")


def _gen(generator):
    return generator if generator is not None else torch.Generator().manual_seed(0)


def _subsample(t, n, gen):
    if t.shape[0] == n:
        return t
    idx = torch.randperm(t.shape[0], generator=gen)[:n].to(t.device)
    return t[idx]


def fdiv_test(X, Y, stats=("kale", "drmmd"), n_perm=200, alpha=0.05, generator=None,
              bw_mults=DEFAULT_BW_MULTS, lams=DEFAULT_LAMS, gamma=None, n_per_side=1000,
              device=None, dtype=torch.float32, ratio_floor=1e-3, ratio_scaling="upstream",
              perm_chunk=None):
    """Fused Algorithm 1 tests plus Algorithm 2 extra-permutation f-Agg.

    KALE means the optimized Appendix A.7 regularized KL. The optional
    plugin_kl diagnostic is distinct. f-Agg uses independent extra permutations
    and bisection, with the declared plus-one Monte Carlo correction.

    Returns a dict. Per statistic it holds fused_obs, fused_perm, p_value,
    reject, and config_obs (symmetric values). It also holds
    config_directional_yx = D(P_Y||P_X) and config_directional_xy = D(P_X||P_Y),
    and for KALE optimizer convergence receipts. The top level adds 'fagg', 'bandwidths',
    'configs' (bw_mult, bw, lam) and 'timing'.
    """
    gen = _gen(generator)
    device = torch.device(device) if device is not None else _default_device(X, Y)
    X, Y = _to_tensor(X, device, dtype), _to_tensor(Y, device, dtype)
    if X.shape[1] != Y.shape[1]:
        raise ValueError("both samples must have the same feature dimension")
    n = min(X.shape[0], Y.shape[0], n_per_side or 10 ** 12)
    X, Y = _subsample(X, n, gen), _subsample(Y, n, gen)
    P = torch.cat([X, Y], 0)
    D2 = _sqdist(P, P)
    D2.fill_diagonal_(0.0)
    return _engine(D2, None, n, stats, n_perm, alpha, gen, bw_mults, lams, gamma,
                   ratio_floor, ratio_scaling, perm_chunk)


def hs_test(X, Y, eps, n_perm=200, alpha=0.05, generator=None, **kw):
    """Hockey-Stick HS_{e^eps} two-sample test (fused over the grid).

    Adds 'hs' with per-config symmetric, D(P_Y||P_X) and D(P_X||P_Y) estimates.
    """
    gamma = math.exp(eps)
    res = fdiv_test(X, Y, stats=("hs",), n_perm=n_perm, alpha=alpha, generator=generator,
                    gamma=gamma, **kw)
    e = res["stats"]["hs"]
    res["hs"] = {"eps": eps, "gamma": gamma, "p_value": e["p_value"],
                 "per_config": [{"bw_mult": c[0], "bw": c[1], "lam": c[2],
                                 "hs_sym": float(e["config_obs"][i]),
                                 "hs_Y_given_X": float(e["config_directional_yx"][i]),
                                 "hs_X_given_Y": float(e["config_directional_xy"][i])}
                                for i, c in enumerate(res["configs"])],
                 "note": "HS_gamma(P||Q) = sup_g E_P g - gamma E_Q g; 'hs_Y_given_X' = HS(P_Y||P_X)"}
    return res


def independence_test(Z, labels, stats=("kale", "drmmd"), n_perm=200, alpha=0.05,
                      generator=None, bw_mults=DEFAULT_BW_MULTS, lams=DEFAULT_LAMS,
                      n_per_side=1000, split="halves", primary=PRIMARY_CONFIG, device=None,
                      dtype=torch.float32, ratio_floor=1e-3, ratio_scaling="upstream",
                      perm_chunk=None):
    """Layer-survival test of P(Z, F) vs P(Z)P(F) plus decoder-free information values.

    Construction and kernel: see the module docstring. The pooled sample is
    product first (X), then joint (Y). config_directional_yx is therefore
    D(P_joint || P_product).
    """
    gen = _gen(generator)
    device = torch.device(device) if device is not None else _default_device(Z)
    Z = _to_tensor(Z, device, dtype)
    f = torch.as_tensor(labels).reshape(-1).to(device)
    if not bool(torch.isfinite(f).all()):
        raise ValueError("layer labels contain non-finite values")
    N = Z.shape[0]
    if f.shape[0] != N:
        raise ValueError("Z and labels must have the same number of rows")
    parts = {"halves": 2, "thirds": 3}.get(split)
    if parts is None:
        raise ValueError("split must be 'halves' or 'thirds'")
    n = min(N // parts, n_per_side or 10 ** 12)
    if n < 2:
        raise ValueError("not enough rows")
    order = torch.randperm(N, generator=gen).to(device)
    A = order[:n]
    if split == "halves":
        Bz = order[n:2 * n]
        Bf = torch.roll(Bz, shifts=-1)  # cyclic-shift derangement within B
    else:
        Bz, Bf = order[n:2 * n], order[2 * n:3 * n]
    Pz = torch.cat([Z[Bz], Z[A]], 0)
    Pf = torch.cat([f[Bf], f[A]], 0)
    D2 = _sqdist(Pz, Pz)
    D2.fill_diagonal_(0.0)
    mask = (Pf[:, None] == Pf[None, :]).to(dtype)
    res = _engine(D2, mask, n, stats, n_perm, alpha, gen, bw_mults, lams, None,
                  ratio_floor, ratio_scaling, perm_chunk)
    res["construction"] = {
        "split": split, "n_rows": N, "n_per_side": n,
        "joint": "(z_i, f_i), i in half A",
        "product": ("(z_B[k], f_B[(k+1) mod n]) cyclic derangement within half B"
                    if split == "halves" else "(z_B1[k], f_B2[k]) from two disjoint thirds"),
        "kernel": "Gaussian(z; median-heuristic bw on pooled z) x delta(f = f')",
        "pooled_order": "product first (X), joint second (Y)"}
    pc = min(range(len(res["configs"])),
             key=lambda i: (abs(math.log(res["configs"][i][0] / primary[0])),
                            abs(math.log(res["configs"][i][2] / primary[1]))))
    info = {"label": INFO_LABEL, "primary_config": res["configs"][pc]}
    ln2 = math.log(2.0)
    for s in stats:
        if s == "hs":
            continue
        vals = res["stats"][s]["config_directional_yx"]
        rows = []
        for i, c in enumerate(res["configs"]):
            v = float(vals[i])
            row = {"bw_mult": c[0], "bw": c[1], "lam": c[2]}
            if s in ("kale", "plugin_kl"):
                row.update(nats=v, bits=v / ln2)
                if s == "plugin_kl":
                    row["n_ratio_clamped"] = int(res["stats"][s]["n_ratio_clamped_directional_yx"][i])
            else:
                l1p = math.log1p(v) if v > -1 else float("nan")
                row.update(value=v, log1p_nats=l1p, log1p_bits=l1p / ln2)
            rows.append(row)
        info[s] = {"per_config": rows, "primary": rows[pc],
                   "estimator": STATISTIC_DEFINITIONS[s],
                   "quantity": ("KALE regularized KL(P_ZF || P_Z P_F), not exact MI" if s == "kale" else
                                "plug-in KL diagnostic, not calibrated MI" if s == "plugin_kl" else
                                "DrMMD(P_ZF || P_Z P_F), regularized chi-square; log1p is descriptive, not an MI bound")}
    res["information"] = info
    return res


# --------------------------------------------------------------- relative MMD test
def relative_mmd_test(X, Y, Z, bw=None, device=None, dtype=torch.float64):
    """Three-sample relative MMD test (Bounliphone et al. 2016); see module docstring.

    H0: MMD(X,Y) <= MMD(X,Z). A small p_value means Z is closer to X than Y is.
    """
    device = torch.device(device) if device is not None else _default_device(X, Y, Z)
    X, Y, Z = (_to_tensor(t, device, dtype) for t in (X, Y, Z))
    m, n, r = X.shape[0], Y.shape[0], Z.shape[0]
    if min(m, n, r) < 2 or not X.shape[1] == Y.shape[1] == Z.shape[1]:
        raise ValueError("relative MMD needs at least two rows per sample and matching feature dimensions")
    if bw is None:
        P = torch.cat([X, Y, Z], 0)
        D2 = _sqdist(P, P)
        D2.fill_diagonal_(0.0)
        bw = median_bandwidth(D2)
    k = lambda A, B_: gaussian_kernel(_sqdist(A, B_), bw)
    Kxx, Kyy, Kzz, Kxy, Kxz = k(X, X), k(Y, Y), k(Z, Z), k(X, Y), k(X, Z)

    def offmean_rows(K):
        s = K.shape[0]
        return (K.sum(1) - K.diagonal()) / (s - 1)

    a = offmean_rows(Kxx)            # E_x' k(x_i, x')
    bxy, bxz = Kxy.mean(1), Kxz.mean(1)
    uxx, uyy, uzz = a.mean(), offmean_rows(Kyy).mean(), offmean_rows(Kzz).mean()
    mmd_xy = uxx + uyy - 2 * Kxy.mean()
    mmd_xz = uxx + uzz - 2 * Kxz.mean()
    hy = offmean_rows(Kyy) - Kxy.mean(0)
    hz = offmean_rows(Kzz) - Kxz.mean(0)
    var = lambda v: v.var(unbiased=True)
    cov = lambda u, v: ((u - u.mean()) * (v - v.mean())).sum() / (u.numel() - 1)
    s_xy = 4 / m * var(a - bxy) + 4 / n * var(hy)
    s_xz = 4 / m * var(a - bxz) + 4 / r * var(hz)
    s_c = 4 / m * cov(a - bxy, a - bxz)
    # The shared Kxx term cancels exactly. Compute its residual variance
    # directly rather than subtracting nearly equal covariance estimates.
    v = float(4 / m * var(bxz - bxy) + 4 / n * var(hy) + 4 / r * var(hz))
    diff = float((uyy - uzz) - 2 * (Kxy.mean() - Kxz.mean()))
    stat = diff / math.sqrt(v) if v > 0 else (math.inf if diff > 0 else -math.inf if diff < 0 else 0.0)
    return {"mmd2_xy": float(mmd_xy), "mmd2_xz": float(mmd_xz), "diff": diff,
            "sigma2_xy": float(s_xy), "sigma2_xz": float(s_xz), "sigma_xyxz": float(s_c),
            "var_diff": v, "statistic": stat,
            "degenerate_first_order_variance": v <= 0,
            "p_value": 0.5 * math.erfc(stat / math.sqrt(2)), "p_value_reverse": 0.5 * math.erfc(-stat / math.sqrt(2)),
            "bw": float(bw),
            "h0": "MMD(X,Y) <= MMD(X,Z); small p => Z closer to X than Y",
            "version": "asymptotic normal, first-order Hoeffding joint covariance (derived)"}


# ------------------------------------------------------------------ combining p's
def combine_pvalues(ps: Iterable[float], rule: str = "fisher") -> float:
    """Combine independent p-values. Fisher is exact for integer gamma shape, with no SciPy dependency.

    chi2.sf(2*x, 2*k) = exp(-x) * sum_{j=0}^{k-1} x**j/j!.
    Evaluate this finite sum in log space to preserve extreme tails without overflowing.
    The optional local harmonic rule retains SciPy's Landau survival function unchanged.
    """
    raw = [float(value) for value in ps]
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in raw):
        raise ValueError("p-values must be finite numbers in [0,1]")
    p = [max(value, 1e-300) for value in raw]
    k = len(p)
    if k == 0:
        raise ValueError("no p-values")
    if rule == "fisher":
        x = -math.fsum(math.log(value) for value in p)
        if x == 0:
            return 1.0
        if math.isnan(x):
            return math.nan
        terms, term = [0.0], 0.0
        for j in range(1, k):
            term += math.log(x) - math.log(j)
            terms.append(term)
        peak = max(terms)
        return min(1.0, math.exp(-x + peak + math.log(math.fsum(math.exp(t - peak) for t in terms))))
    if rule == "harmonic":
        from scipy import stats as st
        hmp = k / math.fsum(1.0 / value for value in p)
        return float(min(1.0, st.landau.sf(1.0 / hmp, loc=math.log(k) + 0.874, scale=math.pi / 2)))
    raise ValueError("rule must be 'fisher' or 'harmonic'")


# ----------------------------------------------------------------------- timing
def _timing_main(argv: Sequence[str] | None = None):
    ap = argparse.ArgumentParser(description="Timing harness for r2_fdiv")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--perm", type=int, default=200)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--float64", action="store_true")
    args = ap.parse_args(argv)
    if not args.time:
        ap.print_help()
        return
    dev = torch.device(args.device)
    dt = torch.float64 if args.float64 else torch.float32
    g = torch.Generator().manual_seed(1)
    n, d = args.n, args.dim
    # Synthetic data: 4 codewords + noise (independence); mean shift (two-sample).
    f = torch.randint(0, 4, (2 * n,), generator=g)
    code = torch.randn(4, d, generator=g)
    Zs = code[f] + 1.5 * torch.randn(2 * n, d, generator=g)
    X = torch.randn(n, d, generator=g)
    Y = torch.randn(n, d, generator=g) + 0.1
    # warm-up on a tiny problem (CUDA context, kernels)
    fdiv_test(X[:50], Y[:50], n_perm=5, device=dev, dtype=dt, generator=torch.Generator().manual_seed(0))
    for name, fn in (
        ("independence", lambda: independence_test(Zs, f, n_perm=args.perm, n_per_side=n, device=dev,
                                                   dtype=dt, generator=torch.Generator().manual_seed(2))),
        ("two_sample", lambda: fdiv_test(X, Y, n_perm=args.perm, n_per_side=n, device=dev, dtype=dt,
                                         generator=torch.Generator().manual_seed(3)))):
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        t = time.perf_counter()
        r = fn()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        wall = time.perf_counter() - t
        peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else float("nan")
        ps = {s: round(v["p_value"], 4) for s, v in r["stats"].items()}
        print(f"{name}: n={r['n_per_side']}/side B={r['n_perm']} configs={len(r['configs'])} "
              f"stats={list(r['stats'])} device={dev} dtype={dt} wall={wall:.2f}s "
              f"peak_alloc={peak:.0f}MiB chunk={r['timing']['perm_chunk']} p={ps} "
              f"fagg_p={r['fagg']['p_value']:.4f}")


if __name__ == "__main__":
    _timing_main()
