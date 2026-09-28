"""Constrained genetic-programming tools for interpretable factor repair.

Earlier search components remain available in their own modules for the
development ablations.  The package-level API exposes the maintained residual
typed-GP implementation only.
"""

from .residual_typed_gp import (
    ProtectedResidualTypedGP,
    ResidualRepairProgram,
    ResidualTypedGPConfig,
    ResidualTypedSpace,
)

__all__ = [
    "ProtectedResidualTypedGP",
    "ResidualRepairProgram",
    "ResidualTypedGPConfig",
    "ResidualTypedSpace",
]
