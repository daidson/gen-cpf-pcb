"""scikit-learn backend checks; skipped when scikit-learn is absent.

Adapter-shape and consistency checks only, NOT a PWOOD parity test. Imports
only numpy and ``gen_cpf_pcb.cpf_rule``, so it can also run as a plain script:
``python -B tests/test_cpf_sklearn.py`` with an interpreter that has sklearn.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gen_cpf_pcb import cpf_rule as cr  # noqa: E402

try:
    import sklearn  # noqa: F401
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False

try:
    import pytest

    pytestmark = pytest.mark.skipif(not HAVE_SKLEARN, reason="scikit-learn not installed")
except ImportError:  # plain-script mode
    pytest = None

SETTINGS = cr.GmmSettings(tol=1e-3, reg_covar=1e-6, max_iter=100, random_state=0)


def backend(random_state=0):
    return cr.SklearnGmm(cr.GmmSettings(1e-3, 1e-6, 100, random_state))


def bimodal(seed=1):
    rng = np.random.default_rng(seed)
    scores = np.concatenate([rng.uniform(0.02, 0.2, 25), rng.normal(0.75, 0.08, 15)])
    return [float(np.float32(s)) for s in np.clip(scores, 0.011, 1.0)]


def test_fit_result_matches_a_fresh_sklearn_model():
    from sklearn.mixture import GaussianMixture

    scores = bimodal()
    fit = backend().fit(np.array(scores))
    x = np.array(scores, dtype=np.float64).reshape(-1, 1)
    model = GaussianMixture(2, covariance_type="full", tol=1e-3, reg_covar=1e-6, max_iter=100,
                            n_init=1, weights_init=[0.5, 0.5],
                            means_init=[[x.min()], [x.max()]],
                            precisions_init=[[[1.0]], [[1.0]]], random_state=0).fit(x)
    assert np.array_equal(fit.labels, model.predict(x))
    assert np.array_equal(fit.log_density, model.score_samples(x))
    assert fit.means == (float(model.means_[0, 0]), float(model.means_[1, 0]))
    assert fit.converged == bool(model.converged_) and fit.n_iter == int(model.n_iter_)


def test_random_state_does_not_change_the_fit():
    scores = np.array(bimodal(2))
    a, b = backend(0).fit(scores), backend(12345).fit(scores)
    assert np.array_equal(a.labels, b.labels) and np.array_equal(a.log_density, b.log_density)
    assert a.means == b.means and a.variances == b.variances and a.n_iter == b.n_iter


def test_reference_cases():
    b = backend()
    assert cr.reference_high([0.5] * 10, b)["branch"] == "component1_empty"
    assert cr.reference_high([0.3, 0.4, 0.5], b)["branch"] == "n_below_4"
    two = cr.reference_high([0.3] * 5 + [0.7] * 5, b)
    assert two["branch"] == "fit" and two["threshold"] == float(np.float32(0.7))
    assert not cr.strict_above([0.3] * 5 + [0.7] * 5, two["threshold"]).any()
    mixed = cr.reference_high(bimodal(), b)
    assert mixed["branch"] == "fit" and mixed["threshold"] in bimodal()


def test_reference_equivalent_adaptation_matches_reference_with_sklearn():
    """Internal consistency with the real backend; not a PWOOD parity test."""
    config = cr.CpfConfig.from_dict({**cr.REFERENCE_EQUIVALENT, "grouping": "tile"})
    b = backend()
    rng = np.random.default_rng(5)
    for _ in range(60):
        n = int(rng.integers(1, 40))
        scores = [float(np.float32(s)) for s in rng.uniform(0.011, 1.0, n)]
        decision = cr.decide_group("g", scores, config, b)
        reference = cr.reference_high(scores, b)
        assert decision.threshold == reference["threshold"], (n, scores)


def test_warnings_are_captured():
    fit = backend().fit(np.array([0.5] * 6 + [0.50000006]))
    assert isinstance(fit.warnings, tuple)


if __name__ == "__main__":
    if not HAVE_SKLEARN:
        sys.exit("scikit-learn not installed")
    import sklearn

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for test in tests:
        test()
        print("PASSED", test.__name__)
    print(f"{len(tests)} passed with scikit-learn {sklearn.__version__}, numpy {np.__version__}")
