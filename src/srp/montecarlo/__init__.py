"""Dependence-aware bootstrap, inference, and robustness tools."""

from srp.montecarlo.bootstrap import BootstrapResult, confidence_intervals, run_bootstrap
from srp.montecarlo.permutation import PermutationResult, circular_shift_test
from srp.montecarlo.sensitivity import sensitivity_grid
from srp.montecarlo.significance import deflated_sharpe, minimum_track_record_length

__all__ = [
    "BootstrapResult",
    "PermutationResult",
    "circular_shift_test",
    "confidence_intervals",
    "deflated_sharpe",
    "minimum_track_record_length",
    "run_bootstrap",
    "sensitivity_grid",
]
