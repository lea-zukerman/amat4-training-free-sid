"""The chokepoint test: real hidden-test data must not reach a patch bank.

`0384c4e782` is the image that was actually used for calibration in this project
before the hidden-test rule was known. It is in EMPS `test.csv`. Keeping it named
here means the specific mistake that happened cannot happen again silently.
"""

from sid.manifest import HiddenTestLeak, load_manifest
from sid.pipeline import prepare_source
from sid.source import rank_sources

CONTAMINATED = "0384c4e782"  # in test.csv -- used for calibration by mistake
CLEAN = "f32c7bd62b"  # in train.csv, no hidden DOI sibling


def test_the_image_that_contaminated_this_project_is_hidden_test_data():
    manifest = load_manifest()
    assert manifest[CONTAMINATED].is_hidden


def test_prepare_source_refuses_that_image():
    try:
        prepare_source(CONTAMINATED, working_size=64)
    except HiddenTestLeak:
        return
    raise AssertionError("prepare_source accepted hidden test data")


def test_prepare_source_accepts_the_clean_replacement():
    img = prepare_source(CLEAN, working_size=64)
    assert img.shape == (64, 64)
    assert 0.0 <= img.min() and img.max() <= 1.0


def test_escape_hatch_is_explicit_and_opt_in():
    """Inspecting hidden data is allowed; doing it by accident is not."""
    img = prepare_source(CONTAMINATED, working_size=64, allow_hidden=True)
    assert img.shape == (64, 64)


def test_ranking_never_offers_hidden_data_as_a_source():
    manifest = load_manifest()
    ranked = rank_sources(limit=120)
    assert ranked, "ranking returned nothing"
    assert not any(manifest[r["stem"]].is_hidden for r in ranked)
