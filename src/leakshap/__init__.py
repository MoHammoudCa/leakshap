"""leakshap: measure how much data leakage inflates an ML score and which leak caused it."""

from leakshap.core.audit import Audit, AuditResult
from leakshap.core.detectors import (
    Detector,
    ExactDuplicateDetector,
    GroupLeakageDetector,
    HiddenGroupDetector,
    NearDuplicateDetector,
    OversamplingDetector,
    TargetProxyDetector,
    TemporalLeakageDetector,
    suggest_group_columns,
)
from leakshap.core.errors import AuditCancelled, InputError, LeakshapError
from leakshap.core.evaluate import METRICS, Metric, PredictionSet, detect_task, fit_predict, get_metric
from leakshap.core.findings import Finding
from leakshap.core.game import GameResult, Player, make_players, run_game, shapley_values
from leakshap.core.state import AuditState

__version__ = "0.1.0.dev0"
