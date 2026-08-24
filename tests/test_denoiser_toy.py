"""L3 gate: the hand-checkable toy case.

The task document asks for one tiny example whose result can be computed on
paper, kept forever as a regression test. Every later optimisation -- PCA
projection, top-k truncation, chunking, strided queries -- must still reproduce
it exactly. That is what makes those accelerations trustworthy: not an argument
that they should be equivalent, but a number that says they are.

The setup, worked by hand
-------------------------
Bank of three 1x1 "patches" (d=1), so every quantity is a scalar:

    x1 = 0.0    x2 = 1.0    x3 = 2.0

Query y = 0.5, sigma = 1.0. Weights are softmax over -||y - x||^2 / (2 sigma^2):

    ||y - x1||^2 = 0.25   ->  -0.125
    ||y - x2||^2 = 0.25   ->  -0.125
    ||y - x3||^2 = 2.25   ->  -1.125

    exp(-0.125) = 0.8824969
    exp(-0.125) = 0.8824969
    exp(-1.125) = 0.3246525
    sum         = 2.0896463

    w1 = w2 = 0.4223  w3 = 0.1554

    D(y) = 0 * 0.4223 + 1 * 0.4223 + 2 * 0.1554 = 0.7330

By symmetry x1 and x2 must share a weight exactly, which makes an arithmetic
slip in the softmax immediately visible.
"""

import numpy as np

from sid.denoiser import denoise_patches, effective_support
from sid.patches import PatchBank

BANK_VALUES = [0.0, 1.0, 2.0]
QUERY = 0.5
SIGMA = 1.0

# Computed by hand above; also re-derived independently in the brute-force test.
EXPECTED_WEIGHTS = [0.42232, 0.42232, 0.15536]
EXPECTED_OUTPUT = 0.73304


def toy_bank():
    X = np.array(BANK_VALUES, dtype=np.float32).reshape(3, 1)
    return PatchBank(X=X, size=1)


def test_toy_denoiser_matches_the_hand_calculation():
    out = denoise_patches(
        np.array([[QUERY]], dtype=np.float32), toy_bank(), sigma=SIGMA, topk=None
    )
    assert abs(float(out[0, 0]) - EXPECTED_OUTPUT) < 1e-4, float(out[0, 0])


def test_toy_weights_match_and_are_symmetric():
    """Re-derive the weights independently of the implementation."""
    x = np.array(BANK_VALUES)
    logits = -((QUERY - x) ** 2) / (2 * SIGMA**2)
    weights = np.exp(logits - logits.max())
    weights /= weights.sum()

    np.testing.assert_allclose(weights, EXPECTED_WEIGHTS, atol=1e-5)
    assert weights[0] == weights[1], "equidistant bank patches must weigh identically"
    np.testing.assert_allclose((weights * x).sum(), EXPECTED_OUTPUT, atol=1e-5)


def test_brute_force_loop_agrees_with_the_vectorised_denoiser():
    """The same posterior computed with an explicit Python loop, no BLAS."""
    bank = toy_bank()
    numerator, denominator = 0.0, 0.0
    for value in BANK_VALUES:
        w = np.exp(-((QUERY - value) ** 2) / (2 * SIGMA**2))
        numerator += w * value
        denominator += w
    brute = numerator / denominator

    vectorised = float(
        denoise_patches(np.array([[QUERY]], np.float32), bank, sigma=SIGMA, topk=None)[0, 0]
    )
    assert abs(brute - vectorised) < 1e-5


def test_toy_neff_matches_the_hand_calculation():
    """N_eff = 1 / sum(w^2) = 1 / (0.42232^2 + 0.42232^2 + 0.15536^2)."""
    expected = 1.0 / sum(w**2 for w in EXPECTED_WEIGHTS)
    got = float(effective_support(np.array([[QUERY]], np.float32), toy_bank(), SIGMA, topk=None)[0])
    assert abs(got - expected) < 1e-3, (got, expected)


def test_accelerations_preserve_the_toy_result():
    """Every speed-up must reproduce the hand calculation exactly.

    top-k truncation with k = bank size, and chunking smaller than the query
    count, are the two paths that could silently change the answer.
    """
    bank = toy_bank()
    queries = np.array([[QUERY]] * 5, dtype=np.float32)

    exact = denoise_patches(queries, bank, sigma=SIGMA, topk=None)
    full_topk = denoise_patches(queries, bank, sigma=SIGMA, topk=len(bank))
    chunked = denoise_patches(queries, bank, sigma=SIGMA, topk=None, chunk=2)

    np.testing.assert_allclose(exact, full_topk, atol=1e-6)
    np.testing.assert_allclose(exact, chunked, atol=1e-6)
    assert abs(float(exact[0, 0]) - EXPECTED_OUTPUT) < 1e-4


def test_truncating_to_the_nearest_patch_alone_is_the_copying_failure():
    """topk=1 is pure retrieval: the output is a source patch, verbatim.

    This is the copying failure in its purest form, and the reason topk is a
    quality knob and not only a speed knob.
    """
    bank = toy_bank()
    out = float(
        denoise_patches(np.array([[0.6]], np.float32), bank, sigma=SIGMA, topk=1)[0, 0]
    )
    assert out in BANK_VALUES, out
    assert out == 1.0, "0.6 is nearest to the bank patch at 1.0"
