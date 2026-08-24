"""Closed-form MMSE denoiser for a finite empirical patch prior.

This is the whole reason no training is needed.

With prior  p(x) = (1/N) sum_i delta(x - x_i)  and Gaussian corruption
y = x + sigma*eps, the smoothed density is an equal-weight Gaussian mixture
centred on the bank patches, and Tweedie's formula makes the posterior mean
exact in closed form:

    D(y) = E[x | y] = sum_i w_i x_i,    w_i = softmax_i( -||y - x_i||^2 / 2 sigma^2 )

The score follows directly:  grad log p_sigma(y) = (D(y) - y) / sigma^2.

No gradient descent, no network -- just a softmax over distances. This is also
exactly the Non-Local Means formula, which is why the paper describes the method
as connecting to classical patch-based restoration.
"""

from __future__ import annotations

import numpy as np

from .patches import PatchBank, extract_patches, reconstruct_from_patches


def _neg_two_yx_plus_xx(Z: np.ndarray, bank: PatchBank) -> np.ndarray:
    """||z - z_i||^2 up to a per-row constant, via one BLAS gemm.

    `Z` must already be in the bank's distance space (see `PatchBank.project`).
    The dropped ||z||^2 term is constant along each row, and both softmax and
    argmin are invariant to a per-row shift, so omitting it is exact for our use
    and saves a full pass over the distance matrix.
    """
    return bank.sq_norms[None, :] - 2.0 * (Z @ bank.Z.T)


def denoise_patches(
    Y: np.ndarray,
    bank: PatchBank,
    sigma: float,
    topk: int | None = 16,
    chunk: int = 2048,
) -> np.ndarray:
    """Posterior mean E[x | y] for each row of `Y`.

    `topk` restricts the weighted average to the k nearest bank patches. The
    weights decay exponentially in squared distance, so far-away patches
    contribute nothing measurable; k=16 keeps the result while cutting the cost.
    Pass `topk=None` for the exact full-bank sum.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    Y = np.ascontiguousarray(Y, dtype=np.float32)
    # Distances are computed in the bank's (possibly PCA-reduced) space; the
    # weighted average that follows still uses the full-dimensional patches.
    Zq = bank.project(Y)
    out = np.empty_like(Y)
    inv_two_sigma_sq = 1.0 / (2.0 * sigma * sigma)

    for start in range(0, Y.shape[0], chunk):
        block = Zq[start : start + chunk]
        d2 = _neg_two_yx_plus_xx(block, bank)

        neighbours = None
        if topk is not None and topk < len(bank):
            idx = np.argpartition(d2, topk - 1, axis=1)[:, :topk]
            d2 = np.take_along_axis(d2, idx, axis=1)
            neighbours = bank.X[idx]  # (b, k, d)

        logits = -d2 * inv_two_sigma_sq
        logits -= logits.max(axis=1, keepdims=True)  # log-sum-exp guard
        weights = np.exp(logits)
        weights /= weights.sum(axis=1, keepdims=True)

        if neighbours is None:
            out[start : start + chunk] = weights @ bank.X
        else:
            out[start : start + chunk] = np.einsum("bk,bkd->bd", weights, neighbours)

    return out


def effective_support(
    Y: np.ndarray,
    bank: PatchBank,
    sigma: float,
    topk: int | None = 16,
    sample: int = 256,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """N_eff = 1 / sum(w_i^2) per query -- how many bank patches actually contribute.

    A direct measure of how much averaging the denoiser is doing, and therefore of
    where blur comes from. N_eff near 1 means a single source patch dominates
    (sharp, but at risk of copying); a large N_eff means broad averaging across
    differently aligned patches, whose boundaries smear even though every patch
    in the average is itself sharp.

    At the highest noise level all weights are equal by construction, so N_eff
    equals the bank size; the useful question is how fast it concentrates.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    if Y.shape[0] > sample:
        Y = Y[rng.choice(Y.shape[0], size=sample, replace=False)]

    Zq = bank.project(np.ascontiguousarray(Y, dtype=np.float32))
    d2 = _neg_two_yx_plus_xx(Zq, bank)
    if topk is not None and topk < len(bank):
        idx = np.argpartition(d2, topk - 1, axis=1)[:, :topk]
        d2 = np.take_along_axis(d2, idx, axis=1)

    logits = -d2 / (2.0 * sigma * sigma)
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    return 1.0 / (weights**2).sum(axis=1)


def denoise_image(
    img: np.ndarray,
    bank: PatchBank,
    sigma: float,
    stride: int = 1,
    topk: int | None = 16,
    window: np.ndarray | None = None,
) -> np.ndarray:
    """Decompose into overlapping patches, denoise each, aggregate back together.

    The decompose/denoise/aggregate cycle is one EPLL step with an empirical
    prior -- the image-level denoiser the sampler calls at every diffusion step.
    `window` controls the aggregation weighting; see `reconstruct_from_patches`.
    """
    Y = extract_patches(img, bank.size, stride)
    denoised = denoise_patches(Y, bank, sigma, topk=topk)
    return reconstruct_from_patches(denoised, img.shape, bank.size, stride, window)
