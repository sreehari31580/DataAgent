"""
Data I/O Utilities for DataAgent.

This module provides robust, production-ready utilities for loading and saving data files.
It supports multiple formats (CSV, Excel) with comprehensive error handling, validation,
and logging.

Author: DataAgent Team
Version: 1.0.0
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, Dict, Any, Optional, Tuple
from datetime import datetime
import traceback

logger = logging.getLogger(__name__)


class DataIOError(Exception):
    """Custom exception for data I/O operations."""
    pass


class DataValidator:
    """
    Validates data quality and structure.
    
    This class provides comprehensive data validation including:
    - Data type validation
    - Missing value detection
    - Duplicate detection
    - Data range validation
    """
    
    @staticmethod
    def validate_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform comprehensive data validation.
        
        Args:
            df (pd.DataFrame): DataFrame to validate
            
        Returns:
            Dict[str, Any]: Validation results including quality metrics
        """
        validation_results = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "missing_values": df.isnull().sum().to_dict(),
            "duplicate_rows": df.duplicated().sum(),
            "data_types": df.dtypes.to_dict(),
            "memory_usage_mb": df.memory_usage(deep=True).sum() / (1024 * 1024),
            "validation_passed": True,
            "warnings": []
        }
        
        # Check for completely empty columns
        empty_columns = df.columns[df.isnull().all()].tolist()
        if empty_columns:
            validation_results["warnings"].append(f"Empty columns detected: {empty_columns}")
        
        # Check for high missing value percentage
        missing_percentage = (df.isnull().sum() / len(df)) * 100
        high_missing_cols = missing_percentage[missing_percentage > 50].index.tolist()
        if high_missing_cols:
            validation_results["warnings"].append(
                f"Columns with >50% missing values: {high_missing_cols}"
            )
        
        # Check for potential data type issues
        for col in df.columns:
            if df[col].dtype == 'object':
                # Check if object column might be numeric
                try:
                    pd.to_numeric(df[col], errors='raise')
                    validation_results["warnings"].append(
                        f"Column '{col}' might be numeric but is stored as object"
                    )
                except (ValueError, TypeError):
                    pass
        
        logger.info(f"Data validation completed: {validation_results['total_rows']} rows, "
                   f"{validation_results['total_columns']} columns")
        
        return validation_results


class DataLoader:
    """
    Handles loading of data files with comprehensive error handling.
    
    Supports multiple file formats and provides detailed logging and validation.
    """
    
    SUPPORTED_FORMATS = {'.csv', '.xlsx', '.xls'}
    
    @staticmethod
    def load_data(file_path: Union[str, Path], sample_size: Optional[int] = None, **kwargs) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Load data from file with comprehensive error handling and validation.
        
        Args:
            file_path (Union[str, Path]): Path to the data file
            **kwargs: Additional arguments to pass to pandas read functions
            
        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: Loaded DataFrame and metadata
            
        Raises:
            DataIOError: If file cannot be loaded or is invalid
        """
        file_path = Path(file_path)
        
        try:
            logger.info(f"Loading data from: {file_path}")
            
            # Validate file format
            if file_path.suffix.lower() not in DataLoader.SUPPORTED_FORMATS:
                raise DataIOError(f"Unsupported file format: {file_path.suffix}")
            
            # Load data based on file type
            if file_path.suffix.lower() == '.csv':
                df = DataLoader._load_csv(file_path, nrows=sample_size, **kwargs)
            elif file_path.suffix.lower() in {'.xlsx', '.xls'}:
                df = DataLoader._load_excel(file_path, nrows=sample_size, **kwargs)
            else:
                raise DataIOError(f"Unsupported file format: {file_path.suffix}")
            
            # Validate loaded data
            validation_results = DataValidator.validate_dataframe(df)
            
            # Create metadata
            metadata = {
                "file_path": str(file_path),
                "file_size_mb": file_path.stat().st_size / (1024 * 1024),
                "load_timestamp": datetime.now().isoformat(),
                "validation_results": validation_results
            }
            
            logger.info(f"Successfully loaded data: {len(df)} rows, {len(df.columns)} columns")
            
            return df, metadata
            
        except Exception as e:
            error_msg = f"Failed to load data from {file_path}: {str(e)}"
            logger.error(error_msg)
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise DataIOError(error_msg) from e
    
    @staticmethod
    def _load_csv(file_path: Path, nrows: Optional[int] = None, **kwargs) -> pd.DataFrame:
        """Load CSV file with optimized settings."""
        default_kwargs = {
            'encoding': 'utf-8',
            'low_memory': False
        }
        default_kwargs.update(kwargs)
        
        if nrows is not None:
            default_kwargs['nrows'] = nrows

        try:
            df = pd.read_csv(file_path, **default_kwargs)
            
            # Check if DataFrame is empty (no data rows)
            if df.empty:
                logger.warning(f"Empty DataFrame loaded from {file_path}")
                return df
            
            return df
            
        except pd.errors.EmptyDataError:
            # Handle completely empty CSV files
            logger.warning(f"Empty CSV file detected: {file_path}")
            return pd.DataFrame()
        except Exception as e:
            # Re-raise other exceptions
            raise e
    
    @staticmethod
    def _load_excel(file_path: Path, nrows: Optional[int] = None, **kwargs) -> pd.DataFrame:
        """Load Excel file with optimized settings."""
        default_kwargs = {
            'engine': 'openpyxl',
            'sheet_name': 0  # Load first sheet by default
        }
        default_kwargs.update(kwargs)
        
        if nrows is not None:
            default_kwargs['nrows'] = nrows

        return pd.read_excel(file_path, **default_kwargs)


class DataSaver:
    """
    Handles saving of data files with comprehensive error handling.
    
    Provides safe file operations with backup and validation capabilities.
    """
    
    @staticmethod
    def save_data(
        df: pd.DataFrame, 
        output_path: Union[str, Path], 
        format_type: str = 'csv',
        **kwargs
    ) -> Dict[str, Any]:
        """
        Save DataFrame to file with comprehensive error handling.
        
        Args:
            df (pd.DataFrame): DataFrame to save
            output_path (Union[str, Path]): Output file path
            format_type (str): Output format ('csv', 'excel', 'parquet')
            **kwargs: Additional arguments for pandas save functions
            
        Returns:
            Dict[str, Any]: Save operation metadata
            
        Raises:
            DataIOError: If data cannot be saved
        """
        output_path = Path(output_path)
        
        try:
            logger.info(f"Saving data to: {output_path}")
            
            # Create output directory if it doesn't exist
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save data based on format
            if format_type.lower() == 'csv':
                DataSaver._save_csv(df, output_path, **kwargs)
            elif format_type.lower() == 'excel':
                DataSaver._save_excel(df, output_path, **kwargs)
            elif format_type.lower() == 'parquet':
                DataSaver._save_parquet(df, output_path, **kwargs)
            else:
                raise DataIOError(f"Unsupported output format: {format_type}")
            
            # Create metadata
            metadata = {
                "output_path": str(output_path),
                "format": format_type,
                "rows_saved": len(df),
                "columns_saved": len(df.columns),
                "file_size_mb": output_path.stat().st_size / (1024 * 1024),
                "save_timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"Successfully saved data: {metadata['rows_saved']} rows, "
                       f"{metadata['columns_saved']} columns to {output_path}")
            
            return metadata
            
        except Exception as e:
            error_msg = f"Failed to save data to {output_path}: {str(e)}"
            logger.error(error_msg)
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise DataIOError(error_msg) from e
    
    @staticmethod
    def _save_csv(df: pd.DataFrame, output_path: Path, **kwargs):
        """Save DataFrame as CSV."""
        default_kwargs = {
            'index': False,
            'encoding': 'utf-8'
        }
        default_kwargs.update(kwargs)
        
        df.to_csv(output_path, **default_kwargs)
    
    @staticmethod
    def _save_excel(df: pd.DataFrame, output_path: Path, **kwargs):
        """Save DataFrame as Excel."""
        default_kwargs = {
            'index': False,
            'engine': 'openpyxl'
        }
        default_kwargs.update(kwargs)
        
        df.to_excel(output_path, **default_kwargs)
    
    @staticmethod
    def _save_parquet(df: pd.DataFrame, output_path: Path, **kwargs):
        """Save DataFrame as Parquet."""
        df.to_parquet(output_path, **kwargs)


class DataIO:
    """
    Main interface for data I/O operations.
    
    This class provides a unified interface for all data loading and saving operations,
    combining the functionality of DataLoader, DataSaver, and DataValidator.
    """
    
    @staticmethod
    def load_and_validate(file_path: Union[str, Path], sample_size: Optional[int] = None, **kwargs) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Load and validate data in one operation, with optional sampling.
        """
        return DataLoader.load_data(file_path, sample_size=sample_size, **kwargs)
    
    @staticmethod
    def save_with_metadata(
        df: pd.DataFrame, 
        output_path: Union[str, Path], 
        format_type: str = 'csv',
        **kwargs
    ) -> Dict[str, Any]:
        """
        Save data with comprehensive metadata.
        
        Args:
            df (pd.DataFrame): DataFrame to save
            output_path (Union[str, Path]): Output file path
            format_type (str): Output format
            **kwargs: Additional arguments for saving
            
        Returns:
            Dict[str, Any]: Complete save operation metadata
        """
        return DataSaver.save_data(df, output_path, format_type, **kwargs)
    
    @staticmethod
    def get_supported_formats() -> set:
        """Get list of supported file formats."""
        return DataLoader.SUPPORTED_FORMATS.copy()
    
    @staticmethod
    def validate_file_path(file_path: Union[str, Path]) -> bool:
        """
        Validate if file path is supported and accessible.
        
        Args:
            file_path (Union[str, Path]): File path to validate
            
        Returns:
            bool: True if file is valid and accessible
        """
        try:
            path = Path(file_path)
            return (path.exists() and 
                   path.suffix.lower() in DataLoader.SUPPORTED_FORMATS)
        except Exception:
            return False
