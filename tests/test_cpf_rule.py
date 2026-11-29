"""Reference high rule and its adaptation, with a scripted backend (no sklearn)."""

from __future__ import annotations

import numpy as np
import pytest

from gen_cpf_pcb import cpf_rule as cr
from gen_cpf_pcb.cpf_rule import CpfConfig, CpfError, FitResult
from pool_fixtures import BELOW_025, MidpointGmm, config_dict, config_from


class Scripted:
    """Backend returning a prescribed fit for any input."""

    def __init__(self, labels, density, means=(0.1, 0.8), converged=True):
        self.labels, self.density = np.asarray(labels), np.asarray(density, dtype=np.float64)
        self.means, self.converged = means, converged

    def describe(self):
        return {"backend": "scripted"}

    def fit(self, scores):
        assert len(scores) == len(self.labels)
        return FitResult(self.means, (0.01, 0.01), (0.5, 0.5), self.converged, 3, -1.0,
                         self.labels, self.density)


# ---------------------------------------------------------------- comparisons


def test_fixed_control_is_inclusive_in_float32():
    assert cr.fixed_accepts(0.25)
    assert not cr.fixed_accepts(BELOW_025)
    assert cr.fixed_accepts(float(np.nextafter(np.float32(0.25), np.float32(1))))
    # a float64 value that rounds to float32 0.25 is accepted, as a float32 tensor would be
    assert 0.249999995 < 0.25 and cr.fixed_accepts(0.249999995)


def test_strict_comparison_is_done_in_float32():
    scores = np.array([float(np.float32(0.1)), 0.5, 0.25], dtype=np.float64)
    assert scores[0] > 0.1  # float64 would accept it
    assert cr.strict_above(scores, 0.1).tolist() == [False, True, True]
    assert cr.strict_above(scores, 0.25).tolist() == [False, True, False]


# ---------------------------------------------------------------- reference


def test_reference_below_four_scores_returns_002():
    out = cr.reference_high([0.9, 0.8, 0.7], MidpointGmm())
    assert out["branch"] == "n_below_4" and out["threshold"] == float(np.float32(0.02))


def test_reference_empty_component_returns_002():
    out = cr.reference_high([0.5] * 6, MidpointGmm())
    assert out["branch"] == "component1_empty"
    assert out["threshold"] == float(np.float32(0.02))


def test_reference_threshold_is_the_component1_score_of_max_mixture_density():
    scores = [0.1, 0.2, 0.6, 0.7, 0.9, 0.15]
    labels = [0, 0, 1, 1, 1, 0]
    density = [5.0, 5.0, 1.0, 3.0, 2.0, 9.0]  # component 0 densities are ignored
    out = cr.reference_high(scores, Scripted(labels, density))
    assert out["branch"] == "fit" and out["threshold"] == float(np.float32(0.7))


def test_reference_density_ties_keep_the_first_index():
    scores = [0.1, 0.2, 0.9, 0.6, 0.7]
    labels = [0, 0, 1, 1, 1]
    out = cr.reference_high(scores, Scripted(labels, [0, 0, 4.0, 4.0, 1.0]))
    assert out["threshold"] == float(np.float32(0.9))  # input order decides equal densities


def test_reference_propagates_backend_errors():
    with pytest.raises(ValueError):
        cr.reference_high([0.1, 0.2, 0.3, 0.4], MidpointGmm(fail=True))


# ---------------------------------------------------------------- adaptation


def test_empty_group_is_not_a_fallback():
    d = cr.decide_group("g", [], config_from(), MidpointGmm())
    assert d.status == "empty" and d.reason is None and d.outcome == "empty_group"
    assert d.record()["accepted"] == 0


@pytest.mark.parametrize("action,accepted", [
    ({"threshold": 0.02}, [True, True, False]),
    ("accept_all", [True, True, True]),
    ("reject_all", [False, False, False]),
])
def test_low_n_actions(action, accepted):
    scores = [0.5, 0.03, float(np.float32(0.02))]
    d = cr.decide_group("g", scores, config_from(low_n=action), MidpointGmm())
    assert d.status == "fallback" and d.reason == "low_n"
    assert d.accepted.tolist() == accepted
    assert d.record()["action"] == (action if isinstance(action, str) else
                                    {"threshold": float(np.float32(0.02))})


def test_threshold_fallback_is_not_accept_all():
    scores = [0.011, 0.015, 0.03]  # floor 0.01 < scores, but two are below 0.02
    d = cr.decide_group("g", scores, config_from(low_n={"threshold": 0.02}), MidpointGmm())
    assert d.accepted.tolist() == [False, False, True]
    assert d.record()["rejected"] == 2


def test_error_action_stops_the_run():
    with pytest.raises(CpfError) as info:
        cr.decide_group("g", [0.5], config_from(low_n="error"), MidpointGmm())
    assert info.value.diagnostics[0]["reason"] == "low_n"


def test_fit_error_is_recorded_and_routed():
    d = cr.decide_group("g", [0.1, 0.2, 0.3, 0.9], config_from(fit_error="reject_all"),
                        MidpointGmm(fail=True))
    assert d.reason == "fit_error" and "scripted failure" in d.error
    with pytest.raises(CpfError):
        cr.decide_group("g", [0.1, 0.2, 0.3, 0.9], config_from(), MidpointGmm(fail=True))


@pytest.mark.parametrize("flag,backend", [("not_converged", MidpointGmm(converged=False)),
                                          ("label_swapped", MidpointGmm(swap=True))])
def test_flags_use_fit_or_fall_back(flag, backend):
    scores = [0.1, 0.2, 0.8, 0.9]
    used = cr.decide_group("g", scores, config_from(), backend)
    assert used.status == "fit" and flag in used.flags
    fallback = cr.decide_group("g", scores, config_from(**{flag: "reject_all"}), backend)
    assert fallback.status == "fallback" and fallback.reason == flag
    assert not fallback.accepted.any() and fallback.fit is not None


def test_empty_component_and_ties():
    d = cr.decide_group("g", [0.5] * 5, config_from(), MidpointGmm())
    assert d.reason == "empty_component" and d.accepted.all()  # 0.5 > 0.02
    ties = cr.decide_group("g", [0.3, 0.3, 0.3, 0.7, 0.7, 0.7], config_from(), MidpointGmm())
    assert ties.status == "fit" and ties.threshold == float(np.float32(0.7))
    assert ties.outcome == "fit_none_accepted"  # strict >: scores equal to the threshold fail
    assert ties.record()["high_equals_middle"] is True


def test_n_min_is_a_parameter():
    scores = [0.1, 0.2, 0.8, 0.9]
    assert cr.decide_group("g", scores, config_from(n_min=5), MidpointGmm()).reason == "low_n"
    assert cr.decide_group("g", scores, config_from(n_min=4), MidpointGmm()).status == "fit"


def test_reference_equivalent_adaptation_matches_reference_function():
    """Internal consistency with the scripted backend; not a PWOOD parity test."""
    rng = np.random.default_rng(3)
    config = config_from()
    for _ in range(300):
        n = int(rng.integers(0, 12))
        scores = np.round(rng.uniform(0.02, 1, n), int(rng.integers(1, 4))).astype(np.float32)
        scores = [float(s) for s in scores]
        decision = cr.decide_group("g", scores, config, MidpointGmm())
        if n == 0:
            assert decision.status == "empty"
            continue
        reference = cr.reference_high(scores, MidpointGmm())
        assert decision.threshold == reference["threshold"]
        assert decision.accepted.tolist() == cr.strict_above(scores, reference["threshold"]
                                                             ).tolist()


# ---------------------------------------------------------------- config


@pytest.mark.parametrize("change", [
    {"grouping": "class"}, {"n_min": 0}, {"n_min": True}, {"policy": "middle"},
    {"low_n": "use_fit"}, {"empty_component": "use_fit"}, {"low_n": {"threshold": 1.5}},
    {"low_n": {"threshold": float("nan")}}, {"fit_error": "ignore"},
])
def test_config_rejects_invalid_values(change):
    with pytest.raises(CpfError):
        CpfConfig.from_dict(config_dict(**change))


def test_config_requires_every_key():
    data = config_dict()
    for key in list(data):
        partial = {k: v for k, v in data.items() if k != key}
        with pytest.raises(CpfError):
            CpfConfig.from_dict(partial)
    with pytest.raises(CpfError):
        CpfConfig.from_dict({**data, "extra": 1})
    actions = dict(data["actions"])
    actions.pop("label_swapped")
    with pytest.raises(CpfError):
        CpfConfig.from_dict({**data, "actions": actions})
    gmm = dict(data["gmm"])
    gmm.pop("tol")
    with pytest.raises(CpfError):
        CpfConfig.from_dict({**data, "gmm": gmm})


def test_config_hash_and_float32_thresholds():
    a, b = config_from(), config_from()
    assert a.sha256() == b.sha256()
    assert config_from(grouping="board").sha256() != a.sha256()
    assert a.actions["low_n"].value == float(np.float32(0.02))
