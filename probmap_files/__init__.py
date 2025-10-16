"""Consolidated probmap assets and utilities.

This package contains:
- runtime.py: ProbMapRuntime and ProbabilisticThermalMap
- synthetic/: synthetic thermal generator and conditional map builder
- probmap_builder.py: wrapper to run 4-borough time-agnostic builder
"""

from .runtime import ProbMapRuntime, ProbabilisticThermalMap  # re-export

__all__ = ["ProbMapRuntime", "ProbabilisticThermalMap"]
