"""Variable classifier for clinical data."""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from ..knowledge.inference_rules import InferenceRules


class VariableClassifier:
    """Classifier for categorizing variables into core, auxiliary, and system types."""

    # Variable classification types
    CORE_CLINICAL = "core"
    AUXILIARY = "auxiliary"
    SYSTEM = "system"

    def __init__(self, knowledge_base_path: Optional[str] = None):
        """
        Initialize variable classifier.

        Args:
            knowledge_base_path: Path to knowledge base directory
        """
        if knowledge_base_path is None:
            # Use default path relative to this file
            module_dir = Path(__file__).parent.parent
            knowledge_base_path = module_dir / "knowledge"

        self.knowledge_base_path = Path(knowledge_base_path)

        # Load knowledge bases
        self.sdtm_vars = self._load_json(self.knowledge_base_path / "cdisc_sdtm_vars.json")
        self.adam_vars = self._load_json(self.knowledge_base_path / "cdisc_adam_vars.json")
        self.system_patterns = self._load_json(self.knowledge_base_path / "system_var_patterns.json")

        # Combine CDISC knowledge bases
        self.cdisc_vars = {**self.sdtm_vars, **self.adam_vars}

        # Build variable index for quick lookup
        self._build_variable_index()

    def _load_json(self, file_path: Path) -> Dict:
        """Load JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _build_variable_index(self):
        """Build index of all CDISC variables for quick lookup."""
        self.core_var_index = {}
        self.auxiliary_var_index = {}

        for domain, domain_data in self.cdisc_vars.items():
            # Index core variables
            if 'core_variables' in domain_data:
                for var_name in domain_data['core_variables'].keys():
                    self.core_var_index[var_name.upper()] = {
                        'domain': domain,
                        **domain_data['core_variables'][var_name]
                    }

            # Index auxiliary variables
            if 'auxiliary_variables' in domain_data:
                for var_name in domain_data['auxiliary_variables'].keys():
                    self.auxiliary_var_index[var_name.upper()] = {
                        'domain': domain,
                        **domain_data['auxiliary_variables'][var_name]
                    }

    def is_system_variable(self, var_name: str) -> bool:
        """
        Check if variable is a system variable.

        Args:
            var_name: Variable name

        Returns:
            True if system variable
        """
        var_upper = var_name.upper()
        patterns = self.system_patterns.get('patterns', [])

        return any(re.match(pattern, var_upper) for pattern in patterns)

    def is_cdisc_core_variable(self, var_name: str, domain: Optional[str] = None) -> bool:
        """
        Check if variable is a CDISC core variable.

        Args:
            var_name: Variable name
            domain: Optional domain to check against

        Returns:
            True if CDISC core variable
        """
        var_upper = var_name.upper()

        # Direct match in core variable index
        if var_upper in self.core_var_index:
            if domain:
                return self.core_var_index[var_upper]['domain'] == domain
            return True

        return False

    def is_cdisc_auxiliary_variable(self, var_name: str, domain: Optional[str] = None) -> bool:
        """
        Check if variable is a CDISC auxiliary variable.

        Args:
            var_name: Variable name
            domain: Optional domain to check against

        Returns:
            True if CDISC auxiliary variable
        """
        var_upper = var_name.upper()

        # Direct match in auxiliary variable index
        if var_upper in self.auxiliary_var_index:
            if domain:
                return self.auxiliary_var_index[var_upper]['domain'] == domain
            return True

        return False

    def classify(
        self,
        var_name: str,
        data_sample: Optional[pd.Series] = None,
        domain: Optional[str] = None
    ) -> str:
        """
        Classify variable into core, auxiliary, or system.

        Classification logic:
        1. System variable patterns → SYSTEM
        2. CDISC core variables → CORE
        3. Clinical keywords → CORE
        4. CDISC auxiliary variables → AUXILIARY
        5. Auxiliary patterns (SEQ, CD, etc.) → AUXILIARY
        6. Default → CORE

        Args:
            var_name: Variable name
            data_sample: Optional data sample for content-based inference
            domain: Optional domain context

        Returns:
            Classification ('core', 'auxiliary', or 'system')
        """
        # Step 1: Check if system variable
        if self.is_system_variable(var_name):
            return self.SYSTEM

        # Step 2: Check if CDISC core variable
        if self.is_cdisc_core_variable(var_name, domain):
            return self.CORE_CLINICAL

        # Step 3: Check for clinical keywords
        if InferenceRules.is_clinical_keyword_variable(var_name):
            return self.CORE_CLINICAL

        # Step 4: Check if CDISC auxiliary variable
        if self.is_cdisc_auxiliary_variable(var_name, domain):
            return self.AUXILIARY

        # Step 5: Check for auxiliary patterns
        if InferenceRules.is_auxiliary_variable(var_name):
            return self.AUXILIARY

        # Step 6: Default to core (conservative approach)
        return self.CORE_CLINICAL

    def classify_all(
        self,
        columns: List[str],
        df: Optional[pd.DataFrame] = None,
        domain: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Classify all variables in a dataset.

        Args:
            columns: List of column names
            df: Optional DataFrame for content-based inference
            domain: Optional domain context

        Returns:
            Dictionary mapping variable names to classifications
        """
        classifications = {}

        for col in columns:
            data_sample = df[col] if df is not None else None
            classifications[col] = self.classify(col, data_sample, domain)

        return classifications

    def get_classified_variables(
        self,
        columns: List[str],
        df: Optional[pd.DataFrame] = None,
        domain: Optional[str] = None
    ) -> Dict[str, List[str]]:
        """
        Get variables grouped by classification.

        Args:
            columns: List of column names
            df: Optional DataFrame
            domain: Optional domain context

        Returns:
            Dictionary with lists of variables by type
        """
        classifications = self.classify_all(columns, df, domain)

        result = {
            'core': [],
            'auxiliary': [],
            'system': []
        }

        for var_name, var_type in classifications.items():
            result[var_type].append(var_name)

        return result

    def get_variable_info(self, var_name: str, domain: Optional[str] = None) -> Optional[Dict]:
        """
        Get CDISC information about a variable.

        Args:
            var_name: Variable name
            domain: Optional domain context

        Returns:
            Variable information dict or None
        """
        var_upper = var_name.upper()

        # Check core variables
        if var_upper in self.core_var_index:
            info = self.core_var_index[var_upper].copy()
            if domain is None or info['domain'] == domain:
                info['classification'] = 'core'
                return info

        # Check auxiliary variables
        if var_upper in self.auxiliary_var_index:
            info = self.auxiliary_var_index[var_upper].copy()
            if domain is None or info['domain'] == domain:
                info['classification'] = 'auxiliary'
                return info

        return None
