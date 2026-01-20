"""
Clinical Data Profiler (CDP)

A Python tool for analyzing clinical trial data structures to help AI understand
data semantics, structure, and relationships.

Core Purpose: Generate concise, structured metadata profiles (Markdown format)
from clinical data files (CSV/Excel/SAS) to enable AI-assisted programming
analysis without transmitting raw patient data.
"""

__version__ = "0.1.0"
__author__ = "Clinical Data Profiler Team"

from .profiler import DataProfiler
from .config import Config

__all__ = ["DataProfiler", "Config"]
