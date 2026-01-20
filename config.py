"""Configuration management for Clinical Data Profiler."""

import os
from typing import List


class Config:
    """Configuration class for the Clinical Data Profiler."""

    # Default settings
    DEFAULT_SAMPLE_ROWS = 5
    DEFAULT_COMPACT_MODE = True
    DEFAULT_ENCODING = "utf-8"
    MAX_SAMPLE_ROWS = 20
    MIN_SAMPLE_ROWS = 0

    # Supported data formats
    SUPPORTED_FORMATS = [".csv", ".xlsx", ".xls", ".sas7bdat"]

    # Encodings to try for CSV files
    ENCODING_CANDIDATES = ["utf-8", "gbk", "gb2312", "gb18030", "latin-1"]

    # CSV field size limit
    CSV_FIELD_SIZE_LIMIT = 131072 * 10  # 10x default

    # Quality thresholds
    MISSING_RATE_THRESHOLD = 0.05  # 5%

    # CDISC domains
    KNOWN_DOMAINS = [
        "DM",   # Demographics
        "AE",   # Adverse Events
        "CM",   # Concomitant Medications
        "EX",   # Exposure
        "DS",   # Disposition
        "MH",   # Medical History
        "LB",   # Laboratory Tests
        "VS",   # Vital Signs
        "EG",   # ECG
        "PE",   # Physical Examination
        "SV",   # Subject Visits
        "TI",   # Trial Inclusion/Exclusion
        # ADaM datasets
        "ADSL", # Subject-Level Analysis Dataset
        "ADAE", # Adverse Events Analysis Dataset
        "ADLB", # Laboratory Analysis Dataset
        "ADTTE", # Time-to-Event Analysis Dataset
    ]

    def __init__(
        self,
        sample_rows: int = None,
        compact_mode: bool = None,
        encoding: str = None
    ):
        """
        Initialize configuration.

        Args:
            sample_rows: Number of sample rows to include in profile
            compact_mode: Whether to use compact output mode
            encoding: Default encoding for text files
        """
        self.sample_rows = sample_rows if sample_rows is not None else self.DEFAULT_SAMPLE_ROWS
        self.compact_mode = compact_mode if compact_mode is not None else self.DEFAULT_COMPACT_MODE
        self.encoding = encoding if encoding is not None else self.DEFAULT_ENCODING

        # Validate settings
        self._validate()

    def _validate(self):
        """Validate configuration settings."""
        if not (self.MIN_SAMPLE_ROWS <= self.sample_rows <= self.MAX_SAMPLE_ROWS):
            raise ValueError(
                f"sample_rows must be between {self.MIN_SAMPLE_ROWS} and {self.MAX_SAMPLE_ROWS}"
            )

    @classmethod
    def from_env(cls):
        """Load configuration from environment variables."""
        return cls(
            sample_rows=int(os.getenv("CDP_SAMPLE_ROWS", cls.DEFAULT_SAMPLE_ROWS)),
            compact_mode=os.getenv("CDP_COMPACT_MODE", "true").lower() == "true",
            encoding=os.getenv("CDP_ENCODING", cls.DEFAULT_ENCODING)
        )
