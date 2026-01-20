"""Markdown report generator for data profiles."""

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


class MarkdownGenerator:
    """Generate Markdown documentation from data profiles."""

    def __init__(self, compact_mode: bool = True):
        """
        Initialize Markdown generator.

        Args:
            compact_mode: Use compact output format
        """
        self.compact_mode = compact_mode

    def generate_main_readme(
        self,
        profile_data: Dict,
        output_path: Optional[str] = None
    ) -> str:
        """
        Generate main README.md file.

        Args:
            profile_data: Profile data for all datasets
            output_path: Optional path to data directory

        Returns:
            Markdown content
        """
        lines = []

        # Header
        study_id = profile_data.get('study_id', 'Unknown Study')
        lines.append(f"# Data Profile: {study_id}\n")
        lines.append(f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        if output_path:
            lines.append(f" | Data path: `{output_path}`")

        lines.append("\n")

        # Overview
        lines.append("## Overview\n")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| Data Tables | {profile_data.get('n_tables', 0)} |")
        lines.append(f"| Total Records | {profile_data.get('total_rows', 0):,} |")
        lines.append(f"| Core Variables | {profile_data.get('total_core_vars', 0)} |")
        lines.append("")

        # Tables
        lines.append("## Data Tables\n")
        lines.append("| Table | Domain | Rows | Core Vars | Details |")
        lines.append("|-------|--------|------|-----------|---------|")

        for table_info in profile_data.get('tables', []):
            file_name = table_info.get('file_name', 'Unknown')
            domain = table_info.get('domain', '-')
            domain_desc = self._get_domain_description(domain)
            n_rows = table_info.get('n_rows', 0)
            n_core = table_info.get('n_core_vars', 0)
            table_md = file_name.replace('.', '_')

            lines.append(
                f"| {file_name} | {domain_desc} | {n_rows:,} | {n_core} | "
                f"[→](tables/{table_md}.md) |"
            )

        lines.append("")

        # Relationships (if available)
        if 'relationships' in profile_data and profile_data['relationships']:
            lines.append("## Relationships\n")
            lines.append("```")
            for rel in profile_data['relationships']:
                lines.append(rel)
            lines.append("```\n")

        # Quality summary
        lines.append("## Quality\n")
        quality_issues = profile_data.get('quality_issues', 0)
        if quality_issues == 0:
            lines.append("✅ No major issues detected")
        else:
            lines.append(f"⚠️ {quality_issues} issue(s) detected - see individual table profiles")

        lines.append("")

        return "\n".join(lines)

    def generate_table_profile(
        self,
        table_data: Dict,
        semantic_data: Dict,
        sample_data: Optional[pd.DataFrame] = None
    ) -> str:
        """
        Generate profile for single table.

        Args:
            table_data: Table structure data
            semantic_data: Semantic inference data
            sample_data: Optional sample data

        Returns:
            Markdown content
        """
        lines = []

        # Header
        file_name = table_data.get('file_name', 'Unknown')
        domain = table_data.get('domain', 'Unknown')
        domain_desc = self._get_domain_description(domain)

        lines.append(f"# {domain} - {domain_desc}\n")

        # Summary
        n_rows = table_data.get('n_rows', 0)
        var_counts = table_data.get('variable_counts', {})
        n_core = var_counts.get('core', 0)
        n_aux = var_counts.get('auxiliary', 0)
        n_sys = var_counts.get('system', 0)

        lines.append(f"> Rows: {n_rows:,} | Core: {n_core} | Auxiliary: {n_aux} | System: {n_sys}\n")

        # Core Variables
        lines.append("## Core Variables\n")

        core_vars = table_data.get('classified_variables', {}).get('core', [])
        if core_vars:
            lines.append("| Variable | Meaning | Type | Sample Values |")
            lines.append("|----------|---------|------|---------------|")

            for var in core_vars:
                var_semantic = semantic_data.get(var, {})
                meaning = var_semantic.get('meaning', '-')
                value_info = var_semantic.get('value_info', {})
                pattern_type = value_info.get('pattern_type', 'unknown')

                # Get sample values
                samples = var_semantic.get('sample_values', [])
                sample_str = ', '.join(str(s) for s in samples[:3]) if samples else '-'

                # Truncate if too long
                if len(sample_str) > 50:
                    sample_str = sample_str[:47] + "..."

                lines.append(f"| {var} | {meaning} | {pattern_type} | {sample_str} |")

            lines.append("")
        else:
            lines.append("No core variables detected.\n")

        # Auxiliary Variables
        lines.append("## Auxiliary Variables\n")
        aux_vars = table_data.get('classified_variables', {}).get('auxiliary', [])
        if aux_vars:
            lines.append(", ".join(aux_vars))
        else:
            lines.append("None")
        lines.append("\n")

        # System Variables
        lines.append("## System Variables\n")
        sys_vars = table_data.get('classified_variables', {}).get('system', [])
        if sys_vars:
            lines.append(", ".join(sys_vars))
        else:
            lines.append("None")
        lines.append("\n")

        # Data Sample
        if sample_data is not None and not sample_data.empty:
            lines.append("## Data Sample\n")
            lines.append(self._dataframe_to_markdown(sample_data))
            lines.append("")

        # Quality Issues
        quality_issues = table_data.get('quality_issues', [])
        if quality_issues:
            lines.append("## Quality Issues\n")
            for issue in quality_issues:
                lines.append(f"⚠️ {issue}")
            lines.append("")

        return "\n".join(lines)

    def _dataframe_to_markdown(self, df: pd.DataFrame, max_cols: int = 10) -> str:
        """
        Convert DataFrame to Markdown table.

        Args:
            df: DataFrame
            max_cols: Maximum columns to include

        Returns:
            Markdown table string
        """
        # Limit columns
        if len(df.columns) > max_cols:
            cols = df.columns[:max_cols].tolist()
            df_display = df[cols].copy()
        else:
            df_display = df.copy()

        # Convert to markdown
        lines = []

        # Header
        headers = df_display.columns.tolist()
        lines.append("| " + " | ".join(str(h) for h in headers) + " |")
        lines.append("|" + "|".join(["---" for _ in headers]) + "|")

        # Rows
        for _, row in df_display.iterrows():
            values = []
            for val in row:
                val_str = str(val) if not pd.isna(val) else ""
                # Truncate long values
                if len(val_str) > 30:
                    val_str = val_str[:27] + "..."
                values.append(val_str)
            lines.append("| " + " | ".join(values) + " |")

        return "\n".join(lines)

    def _get_domain_description(self, domain: Optional[str]) -> str:
        """Get description for CDISC domain."""
        domain_descriptions = {
            "DM": "Demographics",
            "AE": "Adverse Events",
            "CM": "Concomitant Medications",
            "EX": "Exposure",
            "DS": "Disposition",
            "MH": "Medical History",
            "LB": "Laboratory Tests",
            "VS": "Vital Signs",
            "EG": "ECG",
            "PE": "Physical Examination",
            "SV": "Subject Visits",
            "TI": "Trial Inclusion/Exclusion",
            "ADSL": "Subject-Level Analysis",
            "ADAE": "Adverse Events Analysis",
            "ADLB": "Laboratory Analysis",
            "ADTTE": "Time-to-Event Analysis",
        }
        return domain_descriptions.get(domain, domain or "Unknown")

    def save_profile(
        self,
        profile_data: Dict,
        table_profiles: Dict[str, Dict],
        semantic_results: Dict[str, Dict],
        sample_data_dict: Dict[str, pd.DataFrame],
        output_dir: str
    ):
        """
        Save complete profile to files.

        Args:
            profile_data: Overall profile data
            table_profiles: Per-table profile data
            semantic_results: Per-table semantic analysis
            sample_data_dict: Per-table sample data
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Create tables directory
        tables_dir = output_path / "tables"
        tables_dir.mkdir(exist_ok=True)

        # Generate main README
        main_readme = self.generate_main_readme(
            profile_data,
            profile_data.get('data_path')
        )

        # Save main README
        with open(output_path / "README.md", 'w', encoding='utf-8') as f:
            f.write(main_readme)

        # Generate and save table profiles
        for table_name, table_data in table_profiles.items():
            file_name = table_data.get('file_name', table_name)
            table_md_name = file_name.replace('.', '_') + '.md'

            # Get semantic and sample data
            semantics = semantic_results.get(table_name, {})
            samples = sample_data_dict.get(table_name)

            # Generate profile
            table_profile = self.generate_table_profile(
                table_data,
                semantics,
                samples
            )

            # Save
            with open(tables_dir / table_md_name, 'w', encoding='utf-8') as f:
                f.write(table_profile)
