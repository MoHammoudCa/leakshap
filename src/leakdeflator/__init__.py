"""LeakDeflator: measure how much data leakage inflates an ML score and which leak caused it."""

from leakdeflator.core.audit import Audit, AuditResult
from leakdeflator.core.detectors import (
    Detector,
    ExactDuplicateDetector,
    GroupLeakageDetector,
    HiddenGroupDetector,
    IdLeakageDetector,
    MissingnessProxyDetector,
    NearDuplicateDetector,
    OversamplingDetector,
    TargetEncodingDetector,
    TargetProxyDetector,
    TemporalLeakageDetector,
    suggest_group_columns,
)
from leakdeflator.core.errors import AuditCancelled, InputError, LeakDeflatorError
from leakdeflator.core.evaluate import METRICS, Metric, PredictionSet, detect_task, fit_predict, get_metric
from leakdeflator.core.findings import Finding
from leakdeflator.core.game import GameResult, Player, make_players, run_game, shapley_values
from leakdeflator.core.state import AuditState

__version__ = "0.1.0.dev0"
