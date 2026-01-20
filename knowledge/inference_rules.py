"""Inference rules for semantic analysis of clinical data variables."""

import re
from typing import Dict, List, Optional


class InferenceRules:
    """Rules for inferring variable semantics and characteristics."""

    # Clinical keywords that indicate core clinical variables
    CLINICAL_KEYWORDS = [
        "TERM",      # Event/condition terms
        "DATE",      # Date variables
        "DTC",       # Date-time variables (CDISC standard)
        "STDTC",     # Start date-time
        "ENDTC",     # End date-time
        "SEV",       # Severity
        "SER",       # Serious flag
        "REL",       # Relationship/causality
        "TRT",       # Treatment
        "ARM",       # Study arm
        "DOSE",      # Dosage
        "USUBJID",   # Unique subject ID
        "SUBJID",    # Subject ID
        "AGE",       # Age
        "SEX",       # Sex
        "RACE",      # Race
        "VISIT",     # Visit
        "OUTCOME",   # Outcome
        "RESULT",    # Result
        "VALUE",     # Value
        "FLAG",      # Analysis flags
        "CHG",       # Change from baseline
        "BASE",      # Baseline
        "AVAL",      # Analysis value
        "PARAM",     # Parameter
    ]

    # Auxiliary variable patterns (sequence, code, source identifiers)
    AUXILIARY_PATTERNS = [
        r".*SEQ$",        # Sequence numbers
        r".*CD$",         # Code variables
        r".*DECOD$",      # Decoded terms
        r"STUDYID",       # Study identifier
        r"DOMAIN",        # Domain abbreviation
        r".*BODSYS$",     # Body system codes
        r".*SOC.*",       # System organ class
        r".*LLT.*",       # Lowest level term codes
        r".*PT$",         # Preferred term
        r".*PTCD$",       # Preferred term code
        r".*HLT.*",       # High level term codes
        r".*HLGT.*",      # High level group term codes
        r".*CAT$",        # Category
        r".*SCAT$",       # Subcategory
        r".*METHOD$",     # Method
        r".*SPEC$",       # Specimen type
        r".*POS$",        # Position
        r".*LOC$",        # Location
        r"SITEID",        # Site identifier
        r"COUNTRY",       # Country
    ]

    # Date-time patterns
    DATETIME_PATTERNS = [
        r".*DTC$",        # CDISC datetime
        r".*STDTC$",      # Start datetime
        r".*ENDTC$",      # End datetime
        r".*DT$",         # Date
        r".*DATE$",       # Date
        r".*TIME$",       # Time
        r".*DTM$",        # Datetime
    ]

    # Numeric patterns
    NUMERIC_PATTERNS = [
        r"AGE",
        r".*STRESN$",     # Numeric result in standard units
        r".*ORRES$",      # Result in original units (can be numeric)
        r".*AVAL$",       # Analysis value
        r".*CHG$",        # Change from baseline
        r".*PCHG$",       # Percent change
        r".*BASE$",       # Baseline (numeric)
        r".*DOSE$",       # Dose
        r".*N$",          # Numeric coded variables
        r".*NUM$",        # Number
        r".*SEQ$",        # Sequence
        r".*DY$",         # Study day
        r".*ADY$",        # Analysis day
    ]

    @staticmethod
    def is_clinical_keyword_variable(var_name: str) -> bool:
        """
        Check if variable name contains clinical keywords.

        Args:
            var_name: Variable name

        Returns:
            True if variable contains clinical keywords
        """
        var_upper = var_name.upper()
        return any(keyword in var_upper for keyword in InferenceRules.CLINICAL_KEYWORDS)

    @staticmethod
    def is_auxiliary_variable(var_name: str) -> bool:
        """
        Check if variable matches auxiliary patterns.

        Args:
            var_name: Variable name

        Returns:
            True if variable matches auxiliary patterns
        """
        var_upper = var_name.upper()
        return any(re.match(pattern, var_upper) for pattern in InferenceRules.AUXILIARY_PATTERNS)

    @staticmethod
    def is_datetime_variable(var_name: str) -> bool:
        """
        Check if variable is a datetime variable.

        Args:
            var_name: Variable name

        Returns:
            True if variable is datetime type
        """
        var_upper = var_name.upper()
        return any(re.match(pattern, var_upper) for pattern in InferenceRules.DATETIME_PATTERNS)

    @staticmethod
    def is_likely_numeric(var_name: str) -> bool:
        """
        Check if variable is likely numeric based on name.

        Args:
            var_name: Variable name

        Returns:
            True if variable is likely numeric
        """
        var_upper = var_name.upper()
        return any(re.match(pattern, var_upper) for pattern in InferenceRules.NUMERIC_PATTERNS)

    @staticmethod
    def infer_domain_from_filename(filename: str) -> Optional[str]:
        """
        Infer CDISC domain from filename.

        Args:
            filename: File name

        Returns:
            Inferred domain code or None
        """
        filename_upper = filename.upper()

        # Common SDTM domains
        sdtm_domains = [
            "DM", "AE", "CM", "EX", "DS", "MH", "LB", "VS", "EG", "PE", "SV", "TI"
        ]

        # Common ADaM datasets
        adam_domains = [
            "ADSL", "ADAE", "ADLB", "ADTTE", "ADCM", "ADVS", "ADEG"
        ]

        all_domains = sdtm_domains + adam_domains

        for domain in all_domains:
            # Check if domain appears as whole word in filename
            if re.search(rf'\b{domain}\b', filename_upper):
                return domain

        return None

    @staticmethod
    def infer_domain_from_columns(columns: List[str]) -> Optional[str]:
        """
        Infer CDISC domain from column names.

        Args:
            columns: List of column names

        Returns:
            Inferred domain code or None
        """
        columns_upper = [col.upper() for col in columns]

        # Check for domain-specific prefixes
        domain_prefixes = {
            "AE": ["AETERM", "AESTDTC", "AESEV"],
            "DM": ["RFSTDTC", "ARM", "ACTARM"],
            "LB": ["LBTEST", "LBSTRESN", "LBORRES"],
            "VS": ["VSTEST", "VSSTRESN", "VSORRES"],
            "EX": ["EXTRT", "EXDOSE", "EXROUTE"],
            "CM": ["CMTRT", "CMDOSE", "CMINDC"],
            "ADAE": ["TRTEMFL", "AOCCFL"],
            "ADLB": ["PARAMCD", "AVAL", "CHG", "ABLFL"],
            "ADSL": ["TRT01P", "TRT01A", "SAFFL", "ITTFL"],
        }

        for domain, indicators in domain_prefixes.items():
            matches = sum(1 for ind in indicators if any(ind in col for col in columns_upper))
            if matches >= 2:  # At least 2 indicators present
                return domain

        return None

    @staticmethod
    def get_variable_pattern_type(var_name: str) -> Optional[str]:
        """
        Get the pattern type of a variable (e.g., --TERM, --STDTC).

        Args:
            var_name: Variable name

        Returns:
            Pattern type or None
        """
        var_upper = var_name.upper()

        # Common CDISC patterns
        if re.match(r'^[A-Z]{2}TERM$', var_upper):
            return "--TERM"
        elif re.match(r'^[A-Z]{2}DECOD$', var_upper):
            return "--DECOD"
        elif re.match(r'^[A-Z]{2}STDTC$', var_upper):
            return "--STDTC"
        elif re.match(r'^[A-Z]{2}ENDTC$', var_upper):
            return "--ENDTC"
        elif re.match(r'^[A-Z]{2}SEQ$', var_upper):
            return "--SEQ"
        elif re.match(r'^[A-Z]{2}SEV$', var_upper):
            return "--SEV"
        elif re.match(r'^[A-Z]{2}SER$', var_upper):
            return "--SER"
        elif re.match(r'^[A-Z]{2}REL$', var_upper):
            return "--REL"
        elif re.match(r'^[A-Z]{2}TESTCD$', var_upper):
            return "--TESTCD"
        elif re.match(r'^[A-Z]{2}TEST$', var_upper):
            return "--TEST"
        elif re.match(r'^[A-Z]{2}ORRES$', var_upper):
            return "--ORRES"
        elif re.match(r'^[A-Z]{2}STRESC$', var_upper):
            return "--STRESC"
        elif re.match(r'^[A-Z]{2}STRESN$', var_upper):
            return "--STRESN"

        return None
