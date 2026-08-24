"""Layer 1 gate tests.

The hidden-test assertion is tested against a deliberately contaminated record.
An assertion that has never failed has not been tested.
"""

import numpy as np

from sid.manifest import (
    HiddenTestLeak,
    ModalityClaimError,
    Record,
    assert_no_sem_claim,
    assert_not_hidden,
    eligible_sources,
    groups,
    hidden_dois,
    load_manifest,
    summarise,
)


def fake_manifest():
    """Two DOI groups: one clean, one contaminated by a hidden test image."""
    return {
        "clean_a": Record("clean_a", "10.1/clean", "train"),
        "clean_b": Record("clean_b", "10.1/clean", "train"),
        "hidden_a": Record("hidden_a", "10.2/mixed", "test"),
        "sibling_a": Record("sibling_a", "10.2/mixed", "train"),
    }


def test_groups_collapse_images_by_doi():
    by_doi = groups(fake_manifest())
    assert set(by_doi) == {"10.1/clean", "10.2/mixed"}
    assert sorted(by_doi["10.1/clean"]) == ["clean_a", "clean_b"]


def test_clean_train_image_passes():
    assert_not_hidden("clean_a", fake_manifest())  # must not raise


def test_assertion_fires_on_a_contaminated_record():
    """The direct case: a hidden-test image used as a generator source."""
    try:
        assert_not_hidden("hidden_a", fake_manifest())
    except HiddenTestLeak as exc:
        assert "hidden test split" in str(exc)
        return
    raise AssertionError("assertion did not fire on hidden test data")


def test_assertion_fires_on_a_doi_sibling_of_hidden_data():
    """The subtle case: a TRAIN image that shares a DOI with a test image.

    Same paper means same specimen, so using it leaks the test set just as
    surely as using the test image itself. Filename-level checks miss this.
    """
    try:
        assert_not_hidden("sibling_a", fake_manifest())
    except HiddenTestLeak as exc:
        assert "shares DOI" in str(exc)
        return
    raise AssertionError("assertion did not fire on a DOI sibling of hidden data")


def test_eligible_sources_exclude_hidden_groups():
    assert eligible_sources(fake_manifest()) == ["clean_a", "clean_b"]


def test_hidden_dois_are_group_level():
    assert hidden_dois(fake_manifest()) == {"10.2/mixed"}


def test_sem_claim_is_rejected():
    try:
        assert_no_sem_claim("Synthetic SEM images generated from one source.")
    except ModalityClaimError:
        return
    raise AssertionError("SEM claim was not rejected")


def test_sem_is_caught_with_punctuation_attached():
    try:
        assert_no_sem_claim("The generator reproduces SEM, at least visually.")
    except ModalityClaimError:
        return
    raise AssertionError("SEM claim with trailing punctuation was not rejected")


def test_electron_microscopy_claim_is_accepted():
    assert_no_sem_claim("Synthetic electron microscopy images from a single source.")


def test_words_containing_sem_are_not_false_positives():
    """'assemble' and 'semantic' contain the letters but make no modality claim."""
    assert_no_sem_claim("We assemble semantic segmentation results per group.")


def test_real_emps_manifest_matches_the_documented_counts():
    """The published facts: 465 images, 322 DOI groups, 366/99 split."""
    stats = summarise()
    assert stats["images"] == 465
    assert stats["doi_groups"] == 322
    assert stats["train_images"] == 366
    assert stats["test_images"] == 99
    assert stats["eligible_sources"] <= 366


def test_real_manifest_has_no_doi_overlap_between_splits():
    manifest = load_manifest()
    train_dois = {r.doi for r in manifest.values() if r.split == "train"}
    test_dois = {r.doi for r in manifest.values() if r.is_hidden}
    assert not (train_dois & test_dois), "author split must be DOI-disjoint"
