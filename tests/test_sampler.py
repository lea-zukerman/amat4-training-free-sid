import numpy as np

from sid.patches import build_banks
from sid.pyramid import build_pyramid, detail_sigmas, resize
from sid.sampler import SamplerConfig, sample, sigma_schedule


def setup(size=5):
    """A structured test image, so banks carry real texture rather than pure noise."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:64, 0:64]
    img = (0.5 + 0.4 * np.sin(x / 4.0) * np.cos(y / 5.0)).astype(np.float32)
    img = np.clip(img + rng.normal(0, 0.01, img.shape), 0, 1).astype(np.float32)

    pyramid = build_pyramid(img, factor=0.75, min_size=24)
    banks = build_banks(pyramid, size=size, n_components=None)
    return img, banks, [lv.shape for lv in pyramid], detail_sigmas(pyramid)


def test_detail_sigmas_measure_how_much_fine_detail_an_image_has():
    """The per-level noise budget must be read off the image, not assumed.

    A fixed geometric decay gave the finest level the *smallest* budget. For real
    SEM images that is backwards -- their finest level carries the most new
    information -- and the result was a blurred upsample of a coarse grid. These
    two images differ only in high-frequency content, so their finest detail
    sigmas must differ accordingly.
    """
    y, x = np.mgrid[0:64, 0:64]
    smooth = (0.5 + 0.4 * np.sin(x / 9.0) * np.cos(y / 9.0)).astype(np.float32)
    grainy = np.clip(
        smooth + np.random.default_rng(0).normal(0, 0.08, smooth.shape), 0, 1
    ).astype(np.float32)

    smooth_sigmas = detail_sigmas(build_pyramid(smooth, min_size=24))
    grainy_sigmas = detail_sigmas(build_pyramid(grainy, min_size=24))

    assert np.all(smooth_sigmas > 0) and np.all(grainy_sigmas > 0)
    assert grainy_sigmas[-1] > 3 * smooth_sigmas[-1], (
        f"finest budget barely moved: {grainy_sigmas[-1]:.4f} vs {smooth_sigmas[-1]:.4f}"
    )


def test_detail_sigmas_start_from_pure_noise_at_the_coarsest_level():
    sigmas = detail_sigmas(build_pyramid(np.zeros((64, 64), np.float32), min_size=24), sigma_max=0.7)
    assert sigmas[0] == 0.7


def test_fine_headroom_lets_the_finest_level_change_what_it_receives():
    """Extra budget at the finest level is the knob that fixed contrast.

    On a source whose structure lives at full resolution, the coarse levels hand
    up a layout the fine level must be able to *correct* rather than merely
    decorate. Measured on the real source, this took fine contrast from 0.61 to
    1.00 of the source with copying still at 0.0000.

    The fixture here is high-frequency on purpose: on a smooth image the coarse
    levels already carry everything, extra fine budget has nothing to recover,
    and the knob is correctly a no-op.
    """
    rng = np.random.default_rng(12)
    y, x = np.mgrid[0:64, 0:64]
    img = np.clip(
        0.5 + 0.35 * np.sign(np.sin(x / 2.0)) + rng.normal(0, 0.05, (64, 64)), 0, 1
    ).astype(np.float32)

    pyramid = build_pyramid(img, factor=0.75, min_size=24)
    banks = build_banks(pyramid, size=5, n_components=None)
    shapes = [lv.shape for lv in pyramid]
    sigmas = detail_sigmas(pyramid)

    plain = sample(banks, shapes, seed=4, config=SamplerConfig(steps_per_level=6),
                   level_sigmas=sigmas)
    lifted = sample(banks, shapes, seed=4,
                    config=SamplerConfig(steps_per_level=6, fine_headroom=25.0),
                    level_sigmas=sigmas)

    assert not np.allclose(plain, lifted), "fine_headroom must change the trajectory"
    assert lifted.min() >= 0.0 and lifted.max() <= 1.0
    assert lifted.std() > 0.05, "output must not collapse"


def test_fine_headroom_none_matches_plain_headroom():
    """The default must be a no-op, so the knob cannot change results silently."""
    img, banks, shapes, sigmas = setup()
    cfg_a = SamplerConfig(steps_per_level=5, headroom=3.0, fine_headroom=None)
    cfg_b = SamplerConfig(steps_per_level=5, headroom=3.0, fine_headroom=3.0)

    a = sample(banks, shapes, seed=9, config=cfg_a, level_sigmas=sigmas)
    b = sample(banks, shapes, seed=9, config=cfg_b, level_sigmas=sigmas)
    np.testing.assert_allclose(a, b)


def test_sample_contrast_is_close_to_the_source():
    """A sampler whose fine levels do no work returns a washed-out upsample."""
    img, banks, shapes, sigmas = setup()
    out = sample(banks, shapes, seed=5, config=SamplerConfig(steps_per_level=8), level_sigmas=sigmas)
    ratio = out.std() / img.std()
    assert 0.6 < ratio < 1.6, f"contrast ratio {ratio:.2f} is far from the source"


def test_sigma_schedule_is_descending_and_hits_endpoints():
    sigmas = sigma_schedule(0.5, 0.02, 10)
    assert len(sigmas) == 10
    assert np.all(np.diff(sigmas) < 0)
    assert np.isclose(sigmas[0], 0.5)
    assert np.isclose(sigmas[-1], 0.02)


def test_sample_returns_finest_shape_in_unit_range():
    _, banks, shapes, sigmas = setup()
    out = sample(banks, shapes, seed=0, config=SamplerConfig(steps_per_level=4), level_sigmas=sigmas)

    assert out.shape == shapes[-1]
    assert np.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_same_seed_is_deterministic():
    _, banks, shapes, sigmas = setup()
    cfg = SamplerConfig(steps_per_level=4)
    a = sample(banks, shapes, seed=7, config=cfg, level_sigmas=sigmas)
    b = sample(banks, shapes, seed=7, config=cfg, level_sigmas=sigmas)
    np.testing.assert_allclose(a, b)


def test_different_seeds_give_different_images():
    _, banks, shapes, sigmas = setup()
    cfg = SamplerConfig(steps_per_level=4)
    a = sample(banks, shapes, seed=1, config=cfg, level_sigmas=sigmas)
    b = sample(banks, shapes, seed=2, config=cfg, level_sigmas=sigmas)
    assert np.abs(a - b).mean() > 0.01, "seeds must produce genuinely different images"


def test_output_is_not_flat():
    """A collapsed sampler returns a near-constant image; that is a silent failure."""
    _, banks, shapes, sigmas = setup()
    out = sample(banks, shapes, seed=3, config=SamplerConfig(steps_per_level=6), level_sigmas=sigmas)
    assert out.std() > 0.05


def test_coarse_layout_survives_to_the_finest_level():
    """Re-noising each level back to sigma_max would erase the coarse structure.

    Downsampling the finished sample to the coarsest grid must still correlate
    with the state the sampler had settled on at that grid.
    """
    _, banks, shapes, sigmas = setup()
    cfg = SamplerConfig(steps_per_level=5)
    out = sample(banks, shapes, seed=11, config=cfg, level_sigmas=sigmas)
    coarse = sample(banks[:1], shapes[:1], seed=11, config=cfg, level_sigmas=sigmas[:1])

    from sid.pyramid import resize

    reduced = resize(out, shapes[0])
    corr = np.corrcoef(reduced.ravel(), coarse.ravel())[0, 1]
    assert corr > 0.5, f"coarse layout was lost (corr={corr:.2f})"
