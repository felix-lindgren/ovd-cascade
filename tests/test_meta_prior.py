"""Reranker rows of other datasets: the shipped file, their weighting, and when Cascade uses them."""

import numpy as np
import pytest
from test_cascade import _dataset, _extractor_cfg

from ovd_cascade.cascade import PRIOR_MAX_IMAGES, Cascade, CascadeConfig
from ovd_cascade.meta import PRIOR_SETS, fit_meta, load_meta_prior, predict_meta


def test_shipped_rows_match_the_feature_columns():
    parts = load_meta_prior()
    assert len(parts) == len(PRIOR_SETS)
    for X, y in parts:
        assert X.shape == (4000, 14) and np.isfinite(X).all()
        assert set(np.unique(y)) == {0.0, 1.0}
    assert len(load_meta_prior(["flir200"])) == 1
    with pytest.raises(ValueError, match="unknown prior sets"):
        load_meta_prior(["voc"])


@pytest.mark.parametrize("kind", ["logreg", "gbdt"])
def test_every_part_weighs_the_same_whatever_its_size(kind):
    """Repeating a prior's rows must not change the fit: only its share of the total weight counts."""
    rng = np.random.default_rng(0)
    draw = lambda n, w: (lambda X: (X, (X @ w + 0.3 * rng.normal(size=n) > 0).astype(np.float32)))(rng.normal(size=(n, 3)))  # noqa: E731
    own, prior = draw(200, np.array([1.0, 0, 0])), draw(300, np.array([0, 1.0, 0]))
    X = rng.normal(size=(50, 3))
    if kind == "gbdt":  # duplicated rows move its bins and leaf counts, so only check that the prior matters
        a, b = (predict_meta(fit_meta(*own, model_type=kind, prior=p), X) for p in (None, [prior]))
        assert float((a - b).abs().max()) > 0.1
        return
    big = tuple(np.concatenate([t] * 20) for t in prior)
    a, b = (predict_meta(fit_meta(*own, prior=[p]), X) for p in (prior, big))
    assert float((a - b).abs().max()) < 0.02
    coef = fit_meta(*own, prior=[prior])["clf"].coef_[0]
    assert coef[0] > 1 and coef[1] > 1  # it learned from both


def test_auto_only_for_small_supports_with_the_settings_the_rows_were_made_with():
    cfg = CascadeConfig(["a"])
    assert cfg.uses_prior(5) and cfg.uses_prior(PRIOR_MAX_IMAGES) and not cfg.uses_prior(PRIOR_MAX_IMAGES + 1)
    assert CascadeConfig(["a"], meta_prior=True).uses_prior(500)
    for change in (dict(meta_prior=False), dict(prior_sets=[]), dict(use_falcon=False), dict(multi_label=True),
                   dict(open_labels=False), dict(meta_features="base"), dict(mode="flame"), dict(objectness_power=1.0),
                   dict(extractor={**cfg.extractor, "owl_size": "base"})):
        assert not CascadeConfig(["a"], **change).uses_prior(5), change
    for bad in (dict(meta_prior="yes"), dict(prior_sets=["voc"]), dict(meta_prior=True, meta_features="base")):
        with pytest.raises(ValueError):
            CascadeConfig(["a"], **bad)


def test_cascade_fits_with_the_prior_and_reloads(tmp_path):
    records, gt = _dataset(n_images=8)
    fit = lambda **kw: Cascade(CascadeConfig(["a", "b"], inner_folds=3, extractor=_extractor_cfg(), **kw), device="cpu").fit_records(records, gt, [0, 1, 2, 3])  # noqa: E731
    off, on = fit(), fit(meta_prior=True, prior_sets=["dior200", "coco100"])  # base extractor: 'auto' stays off
    assert off.fit_info["meta_prior"] is None and on.fit_info["meta_prior"] == ["dior200", "coco100"]
    a, b = off.detect_record(records[6], top_k=None), on.detect_record(records[6], top_k=None)
    assert float((a[1] - b[1]).abs().max()) > 1e-3
    on.save(tmp_path / "c.pt")
    again = Cascade.load(tmp_path / "c.pt", device="cpu")
    assert again.config == on.config
    np.testing.assert_allclose(again.detect_record(records[6], top_k=None)[1], b[1], atol=1e-6)


def test_checkpoints_without_the_new_settings_still_load(tmp_path):
    import torch

    records, gt = _dataset(n_images=6)
    cas = Cascade(CascadeConfig(["a", "b"], inner_folds=3, extractor=_extractor_cfg()), device="cpu").fit_records(records, gt)
    state = cas.state_dict()
    del state["config"]["meta_prior"], state["config"]["prior_sets"]
    torch.save(state, tmp_path / "old.pt")
    old = Cascade.load(tmp_path / "old.pt", device="cpu")
    np.testing.assert_array_equal(old.detect_record(records[5])[1], cas.detect_record(records[5])[1])
