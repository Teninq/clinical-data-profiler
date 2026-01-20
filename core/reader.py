"""Data readers for various file formats."""

import csv
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chardet
import pandas as pd


class DataReader(ABC):
    """Abstract base class for data readers."""

    @abstractmethod
    def read(self, file_path: str) -> pd.DataFrame:
        """
        Read data from file.

        Args:
            file_path: Path to data file

        Returns:
            DataFrame containing the data
        """
        pass

    @abstractmethod
    def get_metadata(self, file_path: str) -> Dict:
        """
        Get metadata about the file.

        Args:
            file_path: Path to data file

        Returns:
            Dictionary containing metadata
        """
        pass


class CSVReader(DataReader):
    """Reader for CSV files."""

    def __init__(self, encoding: str = "auto"):
        """
        Initialize CSV reader.

        Args:
            encoding: File encoding (default: auto-detect)
        """
        self.encoding = encoding
        # Increase CSV field size limit to handle large fields
        csv.field_size_limit(131072 * 10)

    def detect_encoding(self, file_path: str) -> str:
        """
        Detect file encoding.

        Args:
            file_path: Path to file

        Returns:
            Detected encoding
        """
        with open(file_path, 'rb') as f:
            raw_data = f.read(10000)  # Read first 10KB
            result = chardet.detect(raw_data)
            return result['encoding'] or 'utf-8'

    def detect_delimiter(self, file_path: str, encoding: str) -> str:
        """
        Detect CSV delimiter.

        Args:
            file_path: Path to file
            encoding: File encoding

        Returns:
            Detected delimiter
        """
        with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
            sample = f.read(4096)
            sniffer = csv.Sniffer()
            try:
                delimiter = sniffer.sniff(sample).delimiter
                return delimiter
            except:
                return ','  # Default to comma

    def read(self, file_path: str) -> pd.DataFrame:
        """
        Read CSV file.

        Args:
            file_path: Path to CSV file

        Returns:
            DataFrame
        """
        # Detect encoding if auto
        if self.encoding == "auto":
            encoding = self.detect_encoding(file_path)
        else:
            encoding = self.encoding

        # Detect delimiter
        delimiter = self.detect_delimiter(file_path, encoding)

        # Read CSV
        try:
            df = pd.read_csv(
                file_path,
                encoding=encoding,
                delimiter=delimiter,
                low_memory=False,
                on_bad_lines='skip'
            )
        except Exception as e:
            # Try with different encodings
            encodings_to_try = ['utf-8', 'gbk', 'gb2312', 'gb18030', 'latin-1']
            for enc in encodings_to_try:
                try:
                    df = pd.read_csv(
                        file_path,
                        encoding=enc,
                        delimiter=delimiter,
                        low_memory=False,
                        on_bad_lines='skip'
                    )
                    break
                except:
                    continue
            else:
                raise ValueError(f"Failed to read CSV file: {file_path}. Error: {e}")

        return df

    def get_metadata(self, file_path: str) -> Dict:
        """Get CSV file metadata."""
        encoding = self.detect_encoding(file_path) if self.encoding == "auto" else self.encoding

        return {
            'file_name': os.path.basename(file_path),
            'file_path': file_path,
            'file_size': os.path.getsize(file_path),
            'encoding': encoding,
            'format': 'CSV'
        }


class ExcelReader(DataReader):
    """Reader for Excel files."""

    def read(self, file_path: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
        """
        Read Excel file.

        Args:
            file_path: Path to Excel file
            sheet_name: Name of sheet to read (default: first sheet)

        Returns:
            DataFrame
        """
        if sheet_name is None:
            # Read first sheet
            df = pd.read_excel(file_path, sheet_name=0, engine='openpyxl')
        else:
            df = pd.read_excel(file_path, sheet_name=sheet_name, engine='openpyxl')

        return df

    def get_sheet_names(self, file_path: str) -> List[str]:
        """
        Get list of sheet names in Excel file.

        Args:
            file_path: Path to Excel file

        Returns:
            List of sheet names
        """
        excel_file = pd.ExcelFile(file_path, engine='openpyxl')
        return excel_file.sheet_names

    def get_metadata(self, file_path: str) -> Dict:
        """Get Excel file metadata."""
        sheet_names = self.get_sheet_names(file_path)

        return {
            'file_name': os.path.basename(file_path),
            'file_path': file_path,
            'file_size': os.path.getsize(file_path),
            'format': 'Excel',
            'sheet_names': sheet_names,
            'sheet_count': len(sheet_names)
        }


class SASReader(DataReader):
    """Reader for SAS files."""

    def read(self, file_path: str) -> pd.DataFrame:
        """
        Read SAS file (.sas7bdat).

        Args:
            file_path: Path to SAS file

        Returns:
            DataFrame
        """
        try:
            from sas7bdat import SAS7BDAT

            with SAS7BDAT(file_path, skip_header=False) as sas_file:
                df = sas_file.to_data_frame()

            return df
        except Exception as e:
            # Try pandas reader as fallback
            try:
                df = pd.read_sas(file_path, encoding='latin-1')
                return df
            except Exception as e2:
                raise ValueError(f"Failed to read SAS file: {file_path}. Errors: {e}, {e2}")

    def get_metadata(self, file_path: str) -> Dict:
        """Get SAS file metadata."""
        return {
            'file_name': os.path.basename(file_path),
            'file_path': file_path,
            'file_size': os.path.getsize(file_path),
            'format': 'SAS'
        }


class ReaderFactory:
    """Factory for creating appropriate data readers."""

    @staticmethod
    def get_reader(file_path: str, encoding: str = "auto") -> DataReader:
        """
        Get appropriate reader for file type.

        Args:
            file_path: Path to file
            encoding: File encoding (for CSV files)

        Returns:
            Data reader instance
        """
        ext = Path(file_path).suffix.lower()

        if ext == '.csv':
            return CSVReader(encoding=encoding)
        elif ext in ['.xlsx', '.xls']:
            return ExcelReader()
        elif ext == '.sas7bdat':
            return SASReader()
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    @staticmethod
    def read_file(file_path: str, encoding: str = "auto", sheet_name: Optional[str] = None) -> Tuple[pd.DataFrame, Dict]:
        """
        Read file and return DataFrame with metadata.

        Args:
            file_path: Path to file
            encoding: File encoding (for CSV)
            sheet_name: Sheet name (for Excel)

        Returns:
            Tuple of (DataFrame, metadata dict)
        """
        reader = ReaderFactory.get_reader(file_path, encoding)
        metadata = reader.get_metadata(file_path)

        # Read data
        if isinstance(reader, ExcelReader) and sheet_name:
            df = reader.read(file_path, sheet_name)
            metadata['sheet_name'] = sheet_name
        else:
            df = reader.read(file_path)

        return df, metadata
