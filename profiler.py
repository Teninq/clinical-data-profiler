"""Main entry point for Clinical Data Profiler."""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .config import Config
from .core.reader import ReaderFactory
from .core.classifier import VariableClassifier
from .core.structure import StructureAnalyzer
from .core.semantic import SemanticInferencer
from .output.markdown_generator import MarkdownGenerator


class DataProfiler:
    """Main class for profiling clinical trial data."""

    def __init__(
        self,
        data_path: str,
        output_dir: Optional[str] = None,
        sample_rows: int = 5,
        compact_mode: bool = True,
        file_pattern: str = "*",
        encoding: str = "auto"
    ):
        """
        Initialize Data Profiler.

        Args:
            data_path: Path to data file or directory
            output_dir: Output directory (default: data_path/profile/)
            sample_rows: Number of sample rows to include
            compact_mode: Use compact output format
            file_pattern: File pattern for filtering
            encoding: File encoding
        """
        self.data_path = Path(data_path)
        self.config = Config(sample_rows=sample_rows, compact_mode=compact_mode, encoding=encoding)
        self.file_pattern = file_pattern

        # Set output directory
        if output_dir:
            self.output_dir = Path(output_dir)
        else:
            if self.data_path.is_file():
                self.output_dir = self.data_path.parent / "profile"
            else:
                self.output_dir = self.data_path / "profile"

        # Initialize components
        self.classifier = VariableClassifier()
        self.structure_analyzer = StructureAnalyzer(self.classifier)
        self.semantic_inferencer = SemanticInferencer(self.classifier)
        self.markdown_generator = MarkdownGenerator(compact_mode)

        # Storage for results
        self.table_profiles = {}
        self.semantic_results = {}
        self.sample_data = {}
        self.profile_summary = {}

    def analyze(self) -> Dict:
        """
        Analyze all data files.

        Returns:
            Profile summary dictionary
        """
        # Scan files
        data_files = self._scan_files()

        if not data_files:
            raise ValueError(f"No data files found in {self.data_path}")

        print(f"Found {len(data_files)} data file(s)")

        # Process each file
        for file_path in data_files:
            print(f"Processing {file_path.name}...")
            self._process_file(file_path)

        # Build summary
        self._build_summary()

        return self.profile_summary

    def _scan_files(self) -> List[Path]:
        """Scan for data files."""
        files = []

        if self.data_path.is_file():
            # Single file
            files = [self.data_path]
        elif self.data_path.is_dir():
            # Directory - scan for supported formats
            for ext in Config.SUPPORTED_FORMATS:
                pattern = f"*{ext}"
                files.extend(self.data_path.glob(pattern))

        return sorted(files)

    def _process_file(self, file_path: Path):
        """Process a single data file."""
        try:
            # Read file
            df, metadata = ReaderFactory.read_file(
                str(file_path),
                encoding=self.config.encoding
            )

            # Handle Excel files with multiple sheets
            if file_path.suffix.lower() in ['.xlsx', '.xls']:
                reader = ReaderFactory.get_reader(str(file_path))
                sheet_names = reader.get_sheet_names(str(file_path))

                if len(sheet_names) > 1:
                    # Process each sheet
                    for sheet_name in sheet_names:
                        sheet_df, sheet_meta = ReaderFactory.read_file(
                            str(file_path),
                            sheet_name=sheet_name
                        )
                        table_key = f"{file_path.stem}_{sheet_name}"
                        self._analyze_table(sheet_df, table_key, sheet_meta)
                    return

            # Process single table
            table_key = file_path.stem
            self._analyze_table(df, table_key, metadata)

        except Exception as e:
            print(f"Error processing {file_path.name}: {e}")

    def _analyze_table(self, df: pd.DataFrame, table_key: str, metadata: Dict):
        """Analyze a single table."""
        # Structure analysis
        structure_result = self.structure_analyzer.analyze_dataset(
            df,
            metadata.get('file_name', table_key),
            metadata
        )

        self.table_profiles[table_key] = structure_result

        # Semantic analysis for core variables
        core_vars = structure_result['classified_variables']['core']
        domain = structure_result.get('domain')

        semantic_result = self.semantic_inferencer.infer_all_variables(
            df,
            core_vars,
            domain,
            self.config.sample_rows
        )

        self.semantic_results[table_key] = semantic_result

        # Extract sample data (only core + a few auxiliary variables)
        sample_cols = core_vars[:20]  # Limit to 20 core variables
        aux_vars = structure_result['classified_variables']['auxiliary'][:5]
        sample_cols.extend(aux_vars)

        # Filter to existing columns
        sample_cols = [c for c in sample_cols if c in df.columns]

        if sample_cols:
            sample_df = df[sample_cols].head(self.config.sample_rows)
            self.sample_data[table_key] = sample_df

    def _build_summary(self):
        """Build profile summary."""
        total_rows = sum(t.get('n_rows', 0) for t in self.table_profiles.values())
        total_core_vars = sum(
            t.get('variable_counts', {}).get('core', 0)
            for t in self.table_profiles.values()
        )

        # Build table list
        tables_info = []
        for table_key, table_data in self.table_profiles.items():
            tables_info.append({
                'file_name': table_data.get('file_name', table_key),
                'domain': table_data.get('domain'),
                'n_rows': table_data.get('n_rows', 0),
                'n_core_vars': table_data.get('variable_counts', {}).get('core', 0)
            })

        self.profile_summary = {
            'study_id': self.data_path.name,
            'data_path': str(self.data_path),
            'n_tables': len(self.table_profiles),
            'total_rows': total_rows,
            'total_core_vars': total_core_vars,
            'tables': tables_info,
            'quality_issues': 0  # Will be populated by quality checker in P1
        }

    def generate_report(self):
        """Generate Markdown reports."""
        print(f"Generating reports to {self.output_dir}...")

        self.markdown_generator.save_profile(
            self.profile_summary,
            self.table_profiles,
            self.semantic_results,
            self.sample_data,
            str(self.output_dir)
        )

        print(f"Profile saved to {self.output_dir}")
        print(f"  - Main report: {self.output_dir / 'README.md'}")
        print(f"  - Table profiles: {self.output_dir / 'tables' / '*.md'}")

    def to_markdown(self) -> str:
        """
        Get profile as markdown string.

        Returns:
            Markdown content of main README
        """
        return self.markdown_generator.generate_main_readme(
            self.profile_summary,
            str(self.data_path)
        )

    def to_json(self) -> str:
        """
        Get profile as JSON string.

        Returns:
            JSON representation of profile
        """
        result = {
            'summary': self.profile_summary,
            'tables': self.table_profiles,
            'semantics': self.semantic_results
        }

        return json.dumps(result, indent=2, default=str)

    def save_json(self, output_path: Optional[str] = None):
        """
        Save profile as JSON file.

        Args:
            output_path: Output file path (default: output_dir/_metadata.json)
        """
        if output_path is None:
            output_path = self.output_dir / "_metadata.json"
        else:
            output_path = Path(output_path)

        # Ensure directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(self.to_json())

        print(f"Metadata saved to {output_path}")
