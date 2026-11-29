"""High-threshold rule over candidate scores: reference specification and adaptation.

Reference rule (PWOOD ``semi_gmm.py``, ``gmm_policy(policy='high')``, read as a
specification; no code copied):

1. with fewer than 4 scores, the threshold is 0.02;
2. fit a two-component 1-D Gaussian mixture by EM, initialised with means
   ``[min(scores)], [max(scores)]``, weights ``[1/2, 1/2]`` and precisions
   ``[[1.0]], [[1.0]]``; the other options are the library defaults;
3. ``predict`` assigns each score to a component; component 1 is the one
   initialised at the maximum, whatever its fitted mean;
4. among scores assigned to component 1, take the index of the largest
   log-density of the MIXTURE (``score_samples``; ``np.argmax`` keeps the
   first maximum in input order); the threshold is the smallest component-1
   score not below that score, i.e. that score itself;
5. with no score in component 1, the threshold is 0.02;
6. the caller selects ``score > threshold`` (strict), with float32 scores.

The adaptation (``decide_group``) applies the same steps to groups of post-NMS
candidates (tile, recording or board), with an explicit minimum group size and
an explicit action for each failure reason. It is a CPF-inspired adaptation,
not the PWOOD CPF, which weights dense predictions inside a training loss.

All comparisons are done in float32, as a float32 tensor compared with a
Python float would be: ``float32(score) > float32(threshold)`` for this rule
and ``float32(score) >= float32(0.25)`` for the fixed control.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence

import numpy as np

REFERENCE_MIN_N = 4
REFERENCE_FALLBACK = 0.02
FIXED_CONTROL = 0.25
GROUPINGS = ("tile", "recording", "board")
REASONS = ("low_n", "fit_error", "not_converged", "label_swapped", "empty_component")
USE_FIT_REASONS = ("not_converged", "label_swapped")
ACTION_KINDS = ("threshold", "reject_all", "accept_all", "error", "use_fit")
GMM_KEYS = ("tol", "reg_covar", "max_iter", "random_state")
CONFIG_KEYS = ("grouping", "n_min", "actions", "gmm", "policy")


class CpfError(ValueError):
    def __init__(self, message: str, diagnostics: Sequence[dict] = ()):
        super().__init__(message)
        self.diagnostics = list(diagnostics)


def f32(value) -> np.float32:
    return np.float32(value)


def fixed_accepts(score: float) -> bool:
    """Fixed control: inclusive 0.25 in float32."""
    return bool(f32(score) >= f32(FIXED_CONTROL))


def strict_above(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.asarray(scores, dtype=np.float32) > f32(threshold)


# ---------------------------------------------------------------- backend


@dataclass(frozen=True)
class GmmSettings:
    tol: float
    reg_covar: float
    max_iter: int
    random_state: int | None

    def record(self) -> dict:
        return {"n_components": 2, "covariance_type": "full", "n_init": 1,
                "init_params": "kmeans (overridden by the three *_init arguments)",
                "weights_init": [0.5, 0.5], "means_init": "[[min(scores)], [max(scores)]]",
                "precisions_init": [[[1.0]], [[1.0]]], "tol": self.tol,
                "reg_covar": self.reg_covar, "max_iter": self.max_iter,
                "random_state": self.random_state}


@dataclass(frozen=True)
class FitResult:
    means: tuple[float, float]
    variances: tuple[float, float]
    weights: tuple[float, float]
    converged: bool
    n_iter: int
    lower_bound: float
    labels: np.ndarray  # (n,) component index per score
    log_density: np.ndarray  # (n,) log density of the mixture (score_samples)
    warnings: tuple[str, ...] = ()

    def summary(self) -> dict:
        return {"means": list(self.means), "variances": list(self.variances),
                "weights": list(self.weights), "converged": self.converged,
                "n_iter": self.n_iter, "lower_bound": self.lower_bound,
                "component1_size": int(np.sum(self.labels == 1)),
                "label_swapped": self.means[1] < self.means[0],
                "warnings": list(self.warnings)}


class GmmBackend(Protocol):
    def describe(self) -> dict: ...

    def fit(self, scores: np.ndarray) -> FitResult: ...


class SklearnGmm:
    """scikit-learn ``GaussianMixture`` with every option passed explicitly."""

    def __init__(self, settings: GmmSettings):
        try:
            import sklearn
            from sklearn.mixture import GaussianMixture
        except ImportError as exc:
            raise CpfError("scikit-learn is not installed in this environment",
                           [{"kind": "backend_missing", "error": str(exc)}]) from None
        self.settings = settings
        self._sklearn_version = sklearn.__version__
        self._mixture = GaussianMixture

    def describe(self) -> dict:
        return {"backend": "scikit-learn GaussianMixture", "version": self._sklearn_version,
                "numpy": np.__version__, "settings": self.settings.record()}

    def fit(self, scores: np.ndarray) -> FitResult:
        x = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
        s = self.settings
        model = self._mixture(
            n_components=2, covariance_type="full", tol=s.tol, reg_covar=s.reg_covar,
            max_iter=s.max_iter, n_init=1, init_params="kmeans", weights_init=[0.5, 0.5],
            means_init=[[float(x.min())], [float(x.max())]],
            precisions_init=[[[1.0]], [[1.0]]], random_state=s.random_state)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(x)
            labels = model.predict(x)
            density = model.score_samples(x)
        return FitResult(
            means=(float(model.means_[0, 0]), float(model.means_[1, 0])),
            variances=(float(model.covariances_[0, 0, 0]), float(model.covariances_[1, 0, 0])),
            weights=(float(model.weights_[0]), float(model.weights_[1])),
            converged=bool(model.converged_), n_iter=int(model.n_iter_),
            lower_bound=float(model.lower_bound_), labels=np.asarray(labels, dtype=np.int64),
            log_density=np.asarray(density, dtype=np.float64),
            warnings=tuple(sorted({f"{w.category.__name__}: {w.message}" for w in caught})))


# ---------------------------------------------------------------- reference rule


def _high_threshold(scores: np.ndarray, fit: FitResult) -> float | None:
    """Steps 4-5 of the reference: observed component-1 score of max mixture density."""
    component1 = fit.labels == 1
    if not component1.any():
        return None
    density = np.where(component1, fit.log_density, -np.inf)
    index = int(np.argmax(density))
    chosen = component1 & (scores >= scores[index])
    return float(scores[chosen].min())


def reference_high(scores: Sequence[float], backend: GmmBackend) -> dict:
    """Reference threshold of PWOOD ``gmm_policy(policy='high')``, by specification.

    ``scores`` keep the caller's order. Backend exceptions propagate, as in the
    reference. The returned threshold is float32-exact.
    """
    values = np.asarray(scores, dtype=np.float64)
    if len(values) < REFERENCE_MIN_N:
        return {"threshold": float(f32(REFERENCE_FALLBACK)), "branch": "n_below_4", "fit": None}
    fit = backend.fit(values)
    threshold = _high_threshold(values, fit)
    if threshold is None:
        return {"threshold": float(f32(REFERENCE_FALLBACK)), "branch": "component1_empty",
                "fit": fit}
    return {"threshold": float(f32(threshold)), "branch": "fit", "fit": fit}


# ---------------------------------------------------------------- adaptation


@dataclass(frozen=True)
class Action:
    kind: str
    value: float | None = None  # float32-exact threshold for kind == "threshold"

    @classmethod
    def parse(cls, raw, reason: str) -> "Action":
        if isinstance(raw, dict) and set(raw) == {"threshold"}:
            value = raw["threshold"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or \
                    not math.isfinite(value) or not 0 <= value <= 1:
                raise CpfError("invalid fallback threshold",
                               [{"kind": "invalid_action", "reason": reason, "value": repr(raw)}])
            return cls("threshold", float(f32(value)))
        if raw in ("reject_all", "accept_all", "error"):
            return cls(raw)
        if raw == "use_fit" and reason in USE_FIT_REASONS:
            return cls(raw)
        raise CpfError("invalid action", [{"kind": "invalid_action", "reason": reason,
                                           "value": repr(raw)}])

    def record(self):
        return {"threshold": self.value} if self.kind == "threshold" else self.kind


@dataclass(frozen=True)
class CpfConfig:
    grouping: str
    n_min: int
    actions: Mapping[str, Action]
    gmm: GmmSettings
    policy: str = "high"

    @classmethod
    def from_dict(cls, data: dict) -> "CpfConfig":
        """Strict parse: every key is required and no key may be unknown."""
        problems = []
        if not isinstance(data, dict) or set(data) != set(CONFIG_KEYS):
            raise CpfError("CPF config must have exactly the keys " + ", ".join(CONFIG_KEYS),
                           [{"kind": "invalid_config",
                             "keys": sorted(data) if isinstance(data, dict) else None}])
        if data["policy"] != "high":
            problems.append({"kind": "invalid_config", "field": "policy"})
        if data["grouping"] not in GROUPINGS:
            problems.append({"kind": "invalid_config", "field": "grouping"})
        n_min = data["n_min"]
        if isinstance(n_min, bool) or not isinstance(n_min, int) or n_min < 1:
            problems.append({"kind": "invalid_config", "field": "n_min"})
        actions = data["actions"]
        if not isinstance(actions, dict) or set(actions) != set(REASONS):
            problems.append({"kind": "invalid_config", "field": "actions",
                             "required": list(REASONS)})
            actions = {}
        gmm = data["gmm"]
        if not isinstance(gmm, dict) or set(gmm) != set(GMM_KEYS):
            problems.append({"kind": "invalid_config", "field": "gmm",
                             "required": list(GMM_KEYS)})
        else:
            ok = (isinstance(gmm["tol"], (int, float)) and gmm["tol"] > 0
                  and isinstance(gmm["reg_covar"], (int, float)) and gmm["reg_covar"] >= 0
                  and isinstance(gmm["max_iter"], int) and not isinstance(gmm["max_iter"], bool)
                  and gmm["max_iter"] >= 1
                  and (gmm["random_state"] is None or (isinstance(gmm["random_state"], int)
                                                       and not isinstance(
                                                           gmm["random_state"], bool))))
            if not ok:
                problems.append({"kind": "invalid_config", "field": "gmm"})
        if problems:
            raise CpfError("invalid CPF config", problems)
        parsed = {reason: Action.parse(actions[reason], reason) for reason in REASONS}
        settings = GmmSettings(float(gmm["tol"]), float(gmm["reg_covar"]), gmm["max_iter"],
                               gmm["random_state"])
        return cls(data["grouping"], n_min, parsed, settings, data["policy"])

    def record(self) -> dict:
        return {"grouping": self.grouping, "n_min": self.n_min, "policy": self.policy,
                "actions": {r: self.actions[r].record() for r in REASONS},
                "gmm": {"tol": self.gmm.tol, "reg_covar": self.gmm.reg_covar,
                        "max_iter": self.gmm.max_iter, "random_state": self.gmm.random_state},
                "comparison": "float32(score) > float32(threshold)"}

    def sha256(self) -> str:
        text = json.dumps(self.record(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("ascii")).hexdigest()


REFERENCE_EQUIVALENT = {
    "policy": "high", "n_min": REFERENCE_MIN_N,
    "actions": {"low_n": {"threshold": REFERENCE_FALLBACK}, "fit_error": "error",
                "not_converged": "use_fit", "label_swapped": "use_fit",
                "empty_component": {"threshold": REFERENCE_FALLBACK}},
    "gmm": {"tol": 1e-3, "reg_covar": 1e-6, "max_iter": 100, "random_state": 0},
}


@dataclass
class GroupDecision:
    key: str
    n: int
    status: str  # empty | fit | fallback
    reason: str | None
    action: object
    threshold: float | None  # float32-exact, compared with strict >
    accepted: np.ndarray  # bool mask over the group's scores
    fit: dict | None = None
    middle: float | None = None
    flags: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def outcome(self) -> str:
        if self.status == "empty":
            return "empty_group"
        if self.status == "fallback":
            return f"fallback_{self.reason}"
        return "fit_accepted" if self.accepted.any() else "fit_none_accepted"

    def record(self) -> dict:
        n_acc = int(self.accepted.sum())
        return {"group": self.key, "n": self.n, "status": self.status, "reason": self.reason,
                "action": self.action, "threshold": self.threshold, "accepted": n_acc,
                "rejected": self.n - n_acc, "outcome": self.outcome, "fit": self.fit,
                "middle": self.middle,
                "high_equals_middle": (self.middle is not None and self.threshold is not None
                                       and self.status == "fit" and self.middle == self.threshold),
                "flags": self.flags, "error": self.error}


def _fallback(key, scores, reason, config, fit=None, flags=(), error=None) -> GroupDecision:
    action = config.actions[reason]
    if action.kind == "error":
        raise CpfError(f"group {key}: {reason} with action 'error'",
                       [{"kind": "group_failure", "group": key, "reason": reason,
                         "error": error}])
    if action.kind == "threshold":
        accepted, threshold = strict_above(scores, action.value), action.value
    elif action.kind == "accept_all":
        accepted, threshold = np.ones(len(scores), dtype=bool), None
    else:  # reject_all
        accepted, threshold = np.zeros(len(scores), dtype=bool), None
    return GroupDecision(key, len(scores), "fallback", reason, action.record(), threshold,
                         accepted, fit.summary() if fit else None, None, list(flags), error)


def decide_group(key: str, scores: Sequence[float], config: CpfConfig,
                 backend: GmmBackend) -> GroupDecision:
    """Adapted high rule for one group; ``scores`` in the canonical pool order."""
    values = np.asarray(scores, dtype=np.float64)
    n = len(values)
    if n == 0:
        return GroupDecision(key, 0, "empty", None, None, None, np.zeros(0, dtype=bool))
    if n < config.n_min:
        return _fallback(key, values, "low_n", config)
    try:
        fit = backend.fit(values)
    except Exception as exc:  # recorded and routed to the configured action
        return _fallback(key, values, "fit_error", config,
                         error=f"{type(exc).__name__}: {exc}")
    flags = []
    if not fit.converged:
        flags.append("not_converged")
        if config.actions["not_converged"].kind != "use_fit":
            return _fallback(key, values, "not_converged", config, fit, flags)
    if fit.means[1] < fit.means[0]:
        flags.append("label_swapped")
        if config.actions["label_swapped"].kind != "use_fit":
            return _fallback(key, values, "label_swapped", config, fit, flags)
    threshold = _high_threshold(values, fit)
    if threshold is None:
        return _fallback(key, values, "empty_component", config, fit, flags)
    middle = float(values[fit.labels == 1].min())
    threshold = float(f32(threshold))
    return GroupDecision(key, n, "fit", None, None, threshold,
                         strict_above(values, threshold), fit.summary(), float(f32(middle)),
                         flags)
