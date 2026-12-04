"""PORTER: GPU port-response elimination and exact diagonal / 9-point CSR differentiation."""

from ._version import ABI_VERSION, PLAN_REVISION, SYMBOLIC_SCHEMA, __version__
from .analysis import plan_summary
from .nativecache import NativePlan, native_solver
from .plan import PortPlan
from .runtime import Solver
from .session import DerivativeWorkspace, SolverSession

__all__ = [
    "__version__",
    "ABI_VERSION",
    "SYMBOLIC_SCHEMA",
    "PLAN_REVISION",
    "PortPlan",
    "NativePlan",
    "Solver",
    "DerivativeWorkspace",
    "SolverSession",
    "native_solver",
    "plan_summary",
]
