"""Semantic inference for clinical data variables."""

from typing import Dict, List, Optional, Any

import pandas as pd

from .classifier import VariableClassifier
from ..knowledge.inference_rules import InferenceRules


class SemanticInferencer:
    """Infer semantic meaning and characteristics of variables."""

    def __init__(self, classifier: Optional[VariableClassifier] = None):
        """
        Initialize semantic inferencer.

        Args:
            classifier: Variable classifier instance
        """
        self.classifier = classifier or VariableClassifier()

    def infer_variable_meaning(
        self,
        var_name: str,
        data: pd.Series,
        domain: Optional[str] = None
    ) -> Dict:
        """
        Infer semantic meaning of a variable.

        Args:
            var_name: Variable name
            data: Data series
            domain: Optional domain context

        Returns:
            Dictionary containing semantic information
        """
        result = {
            'variable': var_name,
            'meaning': None,
            'cdisc_info': None,
            'value_info': None,
            'confidence': 'low'
        }

        # Get CDISC mapping
        cdisc_info = self.get_cdisc_mapping(var_name, domain)
        if cdisc_info:
            result['meaning'] = cdisc_info.get('description', cdisc_info.get('label'))
            result['cdisc_info'] = cdisc_info
            result['confidence'] = 'high'

        # Detect value pattern
        value_info = self.detect_value_pattern(data, var_name)
        result['value_info'] = value_info

        # If no CDISC info, infer from variable name pattern
        if not cdisc_info:
            pattern_type = InferenceRules.get_variable_pattern_type(var_name)
            if pattern_type:
                result['meaning'] = self._get_pattern_meaning(pattern_type)
                result['confidence'] = 'medium'

        return result

    def get_cdisc_mapping(self, var_name: str, domain: Optional[str] = None) -> Optional[Dict]:
        """
        Get CDISC standard mapping for variable.

        Args:
            var_name: Variable name
            domain: Optional domain context

        Returns:
            CDISC variable information or None
        """
        return self.classifier.get_variable_info(var_name, domain)

    def detect_value_pattern(self, data: pd.Series, var_name: str) -> Dict:
        """
        Detect value pattern from data content.

        Args:
            data: Data series
            var_name: Variable name

        Returns:
            Dictionary containing value pattern information
        """
        n_total = len(data)
        n_missing = data.isna().sum()
        n_non_missing = n_total - n_missing

        if n_non_missing == 0:
            return {
                'pattern_type': 'empty',
                'n_total': n_total,
                'n_missing': n_missing,
                'missing_rate': 1.0
            }

        # Get non-missing data
        non_missing = data.dropna()

        # Detect pattern based on data type
        dtype = data.dtype

        if pd.api.types.is_numeric_dtype(dtype):
            return self._detect_numeric_pattern(non_missing, n_total, n_missing)
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            return self._detect_datetime_pattern(non_missing, n_total, n_missing)
        else:
            # Check if can be converted to datetime
            if InferenceRules.is_datetime_variable(var_name):
                return self._detect_datetime_string_pattern(non_missing, n_total, n_missing)
            else:
                return self._detect_categorical_pattern(non_missing, n_total, n_missing)

    def _detect_numeric_pattern(self, data: pd.Series, n_total: int, n_missing: int) -> Dict:
        """Detect pattern for numeric data."""
        return {
            'pattern_type': 'numeric',
            'n_total': n_total,
            'n_missing': n_missing,
            'missing_rate': n_missing / n_total if n_total > 0 else 0,
            'n_unique': data.nunique(),
            'min': float(data.min()),
            'max': float(data.max()),
            'mean': float(data.mean()),
            'median': float(data.median()),
            'std': float(data.std()) if len(data) > 1 else 0
        }

    def _detect_datetime_pattern(self, data: pd.Series, n_total: int, n_missing: int) -> Dict:
        """Detect pattern for datetime data."""
        return {
            'pattern_type': 'datetime',
            'n_total': n_total,
            'n_missing': n_missing,
            'missing_rate': n_missing / n_total if n_total > 0 else 0,
            'n_unique': data.nunique(),
            'min_date': str(data.min()),
            'max_date': str(data.max())
        }

    def _detect_datetime_string_pattern(self, data: pd.Series, n_total: int, n_missing: int) -> Dict:
        """Detect pattern for datetime string data."""
        # Try to convert sample to datetime
        sample = data.head(100)
        try:
            converted = pd.to_datetime(sample, errors='coerce')
            n_valid = converted.notna().sum()
            if n_valid > len(sample) * 0.8:  # 80% valid dates
                return {
                    'pattern_type': 'datetime_string',
                    'n_total': n_total,
                    'n_missing': n_missing,
                    'missing_rate': n_missing / n_total if n_total > 0 else 0,
                    'n_unique': data.nunique(),
                    'format_detected': True
                }
        except:
            pass

        # Fallback to categorical
        return self._detect_categorical_pattern(data, n_total, n_missing)

    def _detect_categorical_pattern(self, data: pd.Series, n_total: int, n_missing: int) -> Dict:
        """Detect pattern for categorical/text data."""
        n_unique = data.nunique()
        value_counts = data.value_counts()

        # Determine if it's categorical or free text
        is_categorical = n_unique < 100 or n_unique / len(data) < 0.5

        pattern_info = {
            'pattern_type': 'categorical' if is_categorical else 'text',
            'n_total': n_total,
            'n_missing': n_missing,
            'missing_rate': n_missing / n_total if n_total > 0 else 0,
            'n_unique': n_unique,
            'uniqueness_ratio': n_unique / len(data) if len(data) > 0 else 0
        }

        if is_categorical:
            # Include top values
            top_values = value_counts.head(10).to_dict()
            pattern_info['top_values'] = {str(k): int(v) for k, v in top_values.items()}

        return pattern_info

    def extract_value_examples(self, data: pd.Series, n: int = 5) -> List[Any]:
        """
        Extract sample values from data.

        Args:
            data: Data series
            n: Number of samples to extract

        Returns:
            List of sample values
        """
        # Get non-missing values
        non_missing = data.dropna()

        if len(non_missing) == 0:
            return []

        # Get unique values if categorical-like
        n_unique = non_missing.nunique()
        if n_unique <= n:
            # Return all unique values
            samples = non_missing.unique().tolist()[:n]
        elif n_unique < 50:
            # Return most common values
            samples = non_missing.value_counts().head(n).index.tolist()
        else:
            # Return first n non-missing values
            samples = non_missing.head(n).tolist()

        # Convert to JSON-serializable types
        return [self._convert_to_serializable(x) for x in samples]

    def _convert_to_serializable(self, value: Any) -> Any:
        """Convert value to JSON-serializable type."""
        if pd.isna(value):
            return None
        elif isinstance(value, (pd.Timestamp, pd.DatetimeTZDtype)):
            return str(value)
        elif isinstance(value, (int, float, str, bool)):
            return value
        else:
            return str(value)

    def _get_pattern_meaning(self, pattern_type: str) -> str:
        """Get meaning description for CDISC pattern type."""
        pattern_meanings = {
            '--TERM': 'Reported term or description',
            '--DECOD': 'Standardized/decoded term',
            '--STDTC': 'Start date/time',
            '--ENDTC': 'End date/time',
            '--SEQ': 'Sequence number',
            '--SEV': 'Severity or intensity',
            '--SER': 'Serious event flag',
            '--REL': 'Relationship or causality',
            '--TESTCD': 'Test short name/code',
            '--TEST': 'Test name',
            '--ORRES': 'Result in original units',
            '--STRESC': 'Result in standard format (character)',
            '--STRESN': 'Result in standard format (numeric)'
        }
        return pattern_meanings.get(pattern_type, 'Unknown pattern')

    def infer_all_variables(
        self,
        df: pd.DataFrame,
        core_variables: List[str],
        domain: Optional[str] = None,
        sample_rows: int = 5
    ) -> Dict[str, Dict]:
        """
        Infer semantics for all core variables.

        Args:
            df: DataFrame
            core_variables: List of core variable names
            domain: Optional domain context
            sample_rows: Number of sample rows to include

        Returns:
            Dictionary mapping variable names to semantic information
        """
        results = {}

        for var in core_variables:
            if var in df.columns:
                # Get variable meaning
                var_info = self.infer_variable_meaning(var, df[var], domain)

                # Add sample values
                var_info['sample_values'] = self.extract_value_examples(df[var], sample_rows)

                results[var] = var_info

        return results
