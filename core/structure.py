"""Basic structure analysis for clinical data."""

from typing import Dict, List, Optional

import pandas as pd

from ..knowledge.inference_rules import InferenceRules
from .classifier import VariableClassifier


class StructureAnalyzer:
    """Analyzer for basic data structure and statistics."""

    def __init__(self, classifier: Optional[VariableClassifier] = None):
        """
        Initialize structure analyzer.

        Args:
            classifier: Variable classifier instance
        """
        self.classifier = classifier or VariableClassifier()

    def analyze_dataset(
        self,
        df: pd.DataFrame,
        file_name: str,
        metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Analyze dataset structure.

        Args:
            df: DataFrame to analyze
            file_name: Name of the file
            metadata: Optional file metadata

        Returns:
            Dictionary containing structure analysis
        """
        # Infer domain
        domain = self.infer_domain(file_name, df.columns.tolist())

        # Get basic stats
        basic_stats = self.get_basic_stats(df)

        # Classify variables
        classified_vars = self.classifier.get_classified_variables(
            df.columns.tolist(),
            df,
            domain
        )

        # Detect data types
        data_types = self.detect_data_types(df)

        # Build result
        result = {
            'file_name': file_name,
            'domain': domain,
            'domain_confidence': self._calculate_domain_confidence(file_name, df.columns.tolist(), domain),
            **basic_stats,
            'classified_variables': classified_vars,
            'variable_counts': {
                'core': len(classified_vars['core']),
                'auxiliary': len(classified_vars['auxiliary']),
                'system': len(classified_vars['system'])
            },
            'data_types': data_types,
            'metadata': metadata or {}
        }

        return result

    def get_basic_stats(self, df: pd.DataFrame) -> Dict:
        """
        Get basic statistics of dataset.

        Args:
            df: DataFrame

        Returns:
            Dictionary of basic statistics
        """
        return {
            'n_rows': len(df),
            'n_columns': len(df.columns),
            'columns': df.columns.tolist(),
            'memory_usage': df.memory_usage(deep=True).sum()
        }

    def infer_domain(self, file_name: str, columns: List[str]) -> Optional[str]:
        """
        Infer CDISC domain from file name and columns.

        Args:
            file_name: File name
            columns: List of column names

        Returns:
            Inferred domain or None
        """
        # Try filename-based inference first
        domain_from_file = InferenceRules.infer_domain_from_filename(file_name)
        if domain_from_file:
            return domain_from_file

        # Try column-based inference
        domain_from_cols = InferenceRules.infer_domain_from_columns(columns)
        if domain_from_cols:
            return domain_from_cols

        return None

    def _calculate_domain_confidence(
        self,
        file_name: str,
        columns: List[str],
        inferred_domain: Optional[str]
    ) -> str:
        """
        Calculate confidence level of domain inference.

        Args:
            file_name: File name
            columns: Column names
            inferred_domain: Inferred domain

        Returns:
            Confidence level ('high', 'medium', 'low', or 'none')
        """
        if inferred_domain is None:
            return 'none'

        # Check if domain found in both filename and columns
        from_file = InferenceRules.infer_domain_from_filename(file_name)
        from_cols = InferenceRules.infer_domain_from_columns(columns)

        if from_file and from_cols and from_file == from_cols:
            return 'high'
        elif from_file or from_cols:
            return 'medium'
        else:
            return 'low'

    def detect_data_types(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Detect data types for each column.

        Args:
            df: DataFrame

        Returns:
            Dictionary mapping column names to data types
        """
        type_mapping = {}

        for col in df.columns:
            pandas_type = df[col].dtype

            # Map pandas types to simplified types
            if pd.api.types.is_integer_dtype(pandas_type):
                type_mapping[col] = 'integer'
            elif pd.api.types.is_float_dtype(pandas_type):
                type_mapping[col] = 'numeric'
            elif pd.api.types.is_bool_dtype(pandas_type):
                type_mapping[col] = 'boolean'
            elif pd.api.types.is_datetime64_any_dtype(pandas_type):
                type_mapping[col] = 'datetime'
            elif pd.api.types.is_object_dtype(pandas_type):
                # Check if it's likely a date string
                if InferenceRules.is_datetime_variable(col):
                    type_mapping[col] = 'datetime_string'
                else:
                    # Sample to check if mostly numeric
                    sample = df[col].dropna().head(100)
                    if len(sample) > 0:
                        try:
                            pd.to_numeric(sample, errors='raise')
                            type_mapping[col] = 'numeric_string'
                        except:
                            type_mapping[col] = 'character'
                    else:
                        type_mapping[col] = 'character'
            else:
                type_mapping[col] = 'unknown'

        return type_mapping

    def get_column_uniqueness(self, df: pd.DataFrame, column: str) -> Dict:
        """
        Get uniqueness statistics for a column.

        Args:
            df: DataFrame
            column: Column name

        Returns:
            Dictionary with uniqueness stats
        """
        n_total = len(df)
        n_unique = df[column].nunique()
        n_missing = df[column].isna().sum()

        return {
            'n_unique': n_unique,
            'n_missing': n_missing,
            'uniqueness_ratio': n_unique / n_total if n_total > 0 else 0,
            'missing_ratio': n_missing / n_total if n_total > 0 else 0,
            'is_unique_key': n_unique == n_total - n_missing and n_missing == 0
        }
