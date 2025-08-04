"""
CleanerAgent - Intelligent data cleaning with column-aware processing.
Enhanced with ColumnAnalyzer for smart column handling.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
import logging
from dataclasses import dataclass
from pathlib import Path
import warnings
import traceback
warnings.filterwarnings('ignore')

# Import our new ColumnAnalyzer
from utils.column_analyzer import ColumnAnalyzer
from utils.feature_engineering_engine import AdvancedFeatureEngine

logger = logging.getLogger(__name__)

@dataclass
class CleaningResult:
    """Structured result from data cleaning operations."""
    original_shape: tuple
    final_shape: tuple
    cleaned_data: pd.DataFrame
    original_data: pd.DataFrame  # Store original data for insights
    cleaning_summary: Dict[str, Any]
    column_analysis: Dict[str, Any]
    execution_time: float
    raw_stats: Optional[dict] = None
    categorical_summaries: Optional[dict] = None
    dataset_metadata: Optional[dict] = None
    feature_engineering_info: Optional[dict] = None  # New field for feature engineering
    error: Optional[str] = None

class CleanerAgent:
    """
    Enhanced CleanerAgent with intelligent column analysis and smart cleaning strategies.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the CleanerAgent with configuration."""
        default_config = {
            "missing_value_strategy": "auto",  # auto, mean, median, mode, drop
            "outlier_detection": True,
            "outlier_method": "iqr",  # iqr, zscore
            "outlier_strategy": "remove",  # remove, cap
            "encoding_strategy": "auto",  # auto, label, onehot
            "scaling_strategy": "auto",  # auto, standard, minmax, none
            "date_feature_engineering": True,
            "text_preservation": True,
            "id_column_handling": "preserve",  # preserve, drop
            "memory_optimization": True
        }
        
        # Merge custom config with defaults
        if config:
            default_config.update(config)
        
        self.config = default_config
        self.column_analyzer = ColumnAnalyzer()
        self.feature_engine = AdvancedFeatureEngine()
        logger.info("CleanerAgent initialized with configuration")
    
    def clean_data(self, file_path: str, sample_size: Optional[int] = None) -> CleaningResult:
        """
        Clean and preprocess the dataset with intelligent column analysis.
        
        Args:
            file_path (str): Path to the input data file
            
        Returns:
            CleaningResult: Structured result with cleaned data and metadata
        """
        start_time = datetime.now()
        
        try:
            # Step 1: Load and validate data
            from utils.data_io import DataIO
            data_io = DataIO()
            df, metadata = data_io.load_and_validate(file_path, sample_size=sample_size)  # Unpack the tuple
            
            if df.empty:
                raise ValueError("Dataset is empty after loading")
            
            original_shape = df.shape
            logger.info(f"Loaded dataset: {original_shape[0]} rows, {original_shape[1]} columns")
            
            # Step 2: Analyze columns for intelligent processing
            analyzer = ColumnAnalyzer()
            column_analysis = analyzer.analyze_columns(df)
            logger.info(f"Column analysis completed: {len(column_analysis['numeric_columns'])} numeric, {len(column_analysis['categorical_columns'])} categorical")
            
            # Step 3: Capture raw stats BEFORE any encoding/scaling
            df_cleaned = df.copy()
            numeric_cols = column_analysis['numeric_columns']
            categorical_cols = column_analysis['categorical_columns']
            
            # Enhanced raw statistics capture
            raw_stats = {}
            categorical_summaries = {}
            
            if numeric_cols:
                # Capture comprehensive numeric statistics
                numeric_stats = df_cleaned[numeric_cols].describe()
                for col in numeric_cols:
                    raw_stats[col] = {
                        'count': numeric_stats.loc['count', col],
                        'mean': numeric_stats.loc['mean', col],
                        'std': numeric_stats.loc['std', col],
                        'min': numeric_stats.loc['min', col],
                        '25%': numeric_stats.loc['25%', col],
                        '50%': numeric_stats.loc['50%', col],  # median
                        '75%': numeric_stats.loc['75%', col],
                        'max': numeric_stats.loc['max', col]
                    }
                logger.info(f"Captured enhanced raw stats for {len(numeric_cols)} numeric columns")
            
            # Capture categorical summaries
            if categorical_cols:
                for col in categorical_cols:
                    if col in df_cleaned.columns:
                        value_counts = df_cleaned[col].value_counts(normalize=True).mul(100).round(1)
                        categorical_summaries[col] = value_counts.to_dict()
                logger.info(f"Captured categorical summaries for {len(categorical_cols)} categorical columns")
            
            # Capture dataset metadata
            dataset_metadata = {
                'rows': df_cleaned.shape[0],
                'columns': df_cleaned.shape[1],
                'dtypes': df_cleaned.dtypes.value_counts().to_dict(),
                'missing_pct': df_cleaned.isnull().mean().round(3).to_dict(),
                'numeric_columns': numeric_cols,
                'categorical_columns': categorical_cols
            }
            
            # Add skewness for numeric columns
            if numeric_cols:
                skewness = df_cleaned[numeric_cols].skew().abs()
                dataset_metadata['skewed_columns'] = skewness.nlargest(3).to_dict()
            
            # Step 4: Perform cleaning pipeline
            df_cleaned = self._perform_cleaning_pipeline(df_cleaned, column_analysis)
            
            # Step 6: Memory optimization
            if self.config["memory_optimization"]:
                df_cleaned = self._optimize_memory_usage(df_cleaned)
            
            # Step 7: Advanced Feature Engineering
            feature_engineering_info = None
            try:
                df_cleaned, feature_engineering_info = self.feature_engine.engineer_features(df_cleaned, column_analysis)
                logger.info(f"Feature engineering completed: {feature_engineering_info['engineering_summary']['total_features_created']} features created")
            except Exception as e:
                logger.warning(f"Feature engineering failed: {str(e)}")
            
            final_shape = df_cleaned.shape
            execution_time = (datetime.now() - start_time).total_seconds()
            
            # Generate cleaning summary
            cleaning_summary = self._generate_cleaning_summary(
                original_shape, final_shape, column_analysis, execution_time
            )
            
            logger.info(f"Data cleaning completed in {execution_time:.2f} seconds")
            logger.info(f"Final shape: {final_shape[0]} rows, {final_shape[1]} columns")
            
            return CleaningResult(
                original_shape=original_shape,
                final_shape=final_shape,
                cleaned_data=df_cleaned,
                original_data=df,  # Store original data
                cleaning_summary=cleaning_summary,
                column_analysis=column_analysis,
                execution_time=execution_time,
                raw_stats=raw_stats,
                categorical_summaries=categorical_summaries,
                dataset_metadata=dataset_metadata,
                feature_engineering_info=feature_engineering_info
            )
            
        except Exception as e:
            error_msg = f"Data cleaning failed: {str(e)}"
            logger.error(error_msg)
            logger.error(f"Traceback: {traceback.format_exc()}")
            execution_time = (datetime.now() - start_time).total_seconds()
            return CleaningResult(
                original_shape=(0, 0),
                final_shape=(0, 0),
                cleaned_data=pd.DataFrame(),
                original_data=pd.DataFrame(),
                cleaning_summary={},
                column_analysis={},
                execution_time=execution_time,
                raw_stats={},
                categorical_summaries={},
                dataset_metadata={},
                error=error_msg
            )
    
    def _handle_column_types(self, df: pd.DataFrame, column_analysis: Dict) -> pd.DataFrame:
        """Handle different column types intelligently."""
        df_processed = df.copy()
        
        # Handle date columns - convert to features
        if self.config["date_feature_engineering"] and column_analysis['date_columns']:
            df_processed = self._engineer_date_features(df_processed, column_analysis['date_columns'])
        
        # Handle text columns - preserve for reporting
        if self.config["text_preservation"] and column_analysis['text_columns']:
            df_processed = self._preserve_text_columns(df_processed, column_analysis['text_columns'])
        
        # Handle ID columns - preserve or drop based on config
        if column_analysis['id_columns']:
            if self.config["id_column_handling"] == "drop":
                df_processed = df_processed.drop(columns=column_analysis['id_columns'])
                logger.info(f"Dropped {len(column_analysis['id_columns'])} ID columns")
            else:
                logger.info(f"Preserved {len(column_analysis['id_columns'])} ID columns for reference")
        
        return df_processed
    
    def _engineer_date_features(self, df: pd.DataFrame, date_columns: List[str]) -> pd.DataFrame:
        """Convert date columns to meaningful features."""
        df_processed = df.copy()
        
        for date_col in date_columns:
            try:
                # Convert to datetime
                df_processed[date_col] = pd.to_datetime(df_processed[date_col], errors='coerce')
                
                # Extract features
                df_processed[f'{date_col}_year'] = df_processed[date_col].dt.year
                df_processed[f'{date_col}_month'] = df_processed[date_col].dt.month
                df_processed[f'{date_col}_day'] = df_processed[date_col].dt.day
                df_processed[f'{date_col}_dayofweek'] = df_processed[date_col].dt.dayofweek
                
                # Calculate tenure if it's a hire/start date
                if 'hire' in date_col.lower() or 'start' in date_col.lower():
                    current_date = datetime.now()
                    df_processed[f'{date_col}_tenure_days'] = (current_date - df_processed[date_col]).dt.days
                    df_processed[f'{date_col}_tenure_years'] = df_processed[f'{date_col}_tenure_days'] / 365.25
                
                # Drop original date column
                df_processed = df_processed.drop(columns=[date_col])
                
                logger.info(f"Engineered features for date column: {date_col}")
                
            except Exception as e:
                logger.warning(f"Could not engineer features for {date_col}: {str(e)}")
        
        return df_processed
    
    def _preserve_text_columns(self, df: pd.DataFrame, text_columns: List[str]) -> pd.DataFrame:
        """Preserve text columns for LLM reporting."""
        # For now, just keep them as-is
        # In a more advanced implementation, we could:
        # - Extract key phrases
        # - Create sentiment scores
        # - Generate word clouds
        logger.info(f"Preserved {len(text_columns)} text columns for LLM reporting")
        return df
    
    def _perform_cleaning_pipeline(self, df: pd.DataFrame, column_analysis: Dict) -> pd.DataFrame:
        """Apply the main cleaning pipeline."""
        df_cleaned = df.copy()
        
        # Handle missing values
        df_cleaned = self._handle_missing_values(df_cleaned, column_analysis)
        
        # Optimize data types
        df_cleaned = self._optimize_data_types(df_cleaned)
        
        # Handle outliers (only for numeric columns)
        numeric_cols = column_analysis['numeric_columns']
        if self.config["outlier_detection"] and numeric_cols:
            df_cleaned = self._handle_outliers(df_cleaned, numeric_cols)
        
        # Encode categorical variables
        categorical_cols = column_analysis['categorical_columns']
        if categorical_cols:
            df_cleaned = self._encode_categorical_variables(df_cleaned, categorical_cols)
        
        # Scale numerical variables
        if self.config["scaling_strategy"] != "none":
            df_cleaned = self._scale_numerical_variables(df_cleaned, numeric_cols)
        
        # Remove duplicates
        df_cleaned = self._remove_duplicates(df_cleaned)
        
        return df_cleaned
    
    def _handle_missing_values(self, df: pd.DataFrame, column_analysis: Dict) -> pd.DataFrame:
        """Handle missing values based on column types."""
        df_cleaned = df.copy()
        
        for col in df_cleaned.columns:
            missing_count = df_cleaned[col].isnull().sum()
            if missing_count > 0:
                logger.info(f"Handling {missing_count} missing values in column '{col}'")
                
                # Determine strategy based on column type
                if col in column_analysis['numeric_columns']:
                    strategy = self.config["missing_value_strategy"]
                    if strategy == "auto":
                        strategy = "median" if df_cleaned[col].skew() > 1 else "mean"
                    
                    if strategy == "mean":
                        df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].mean())
                    elif strategy == "median":
                        df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].median())
                    elif strategy == "drop":
                        df_cleaned = df_cleaned.dropna(subset=[col])
                
                elif col in column_analysis['categorical_columns']:
                    df_cleaned[col] = df_cleaned[col].fillna("Unknown")
                
                elif col in column_analysis['text_columns']:
                    df_cleaned[col] = df_cleaned[col].fillna("No comment")
                
                else:
                    # For other columns, use most frequent value
                    df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].mode()[0] if len(df_cleaned[col].mode()) > 0 else "Unknown")
        
        return df_cleaned
    
    def _optimize_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize data types for memory efficiency."""
        df_optimized = df.copy()
        
        for col in df_optimized.columns:
            if df_optimized[col].dtype == 'object':
                # Try to convert to numeric
                try:
                    pd.to_numeric(df_optimized[col], errors='raise')
                    df_optimized[col] = pd.to_numeric(df_optimized[col], errors='coerce')
                except:
                    pass
            
            # Optimize integer columns
            elif df_optimized[col].dtype in ['int64', 'int32']:
                df_optimized[col] = pd.to_numeric(df_optimized[col], downcast='integer')
            
            # Optimize float columns
            elif df_optimized[col].dtype in ['float64', 'float32']:
                df_optimized[col] = pd.to_numeric(df_optimized[col], downcast='float')
        
        logger.info("Data types optimized for memory efficiency")
        return df_optimized
    
    def _handle_outliers(self, df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
        """Handle outliers in numeric columns."""
        df_cleaned = df.copy()
        
        for col in numeric_cols:
            if col not in df_cleaned.columns:
                continue
                
            Q1 = df_cleaned[col].quantile(0.25)
            Q3 = df_cleaned[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = df_cleaned[(df_cleaned[col] < lower_bound) | (df_cleaned[col] > upper_bound)]
            
            if len(outliers) > 0:
                if self.config["outlier_strategy"] == "remove":
                    df_cleaned = df_cleaned[(df_cleaned[col] >= lower_bound) & (df_cleaned[col] <= upper_bound)]
                    logger.info(f"Removed {len(outliers)} outliers from column '{col}' using IQR method")
                elif self.config["outlier_strategy"] == "cap":
                    df_cleaned.loc[df_cleaned[col] < lower_bound, col] = lower_bound
                    df_cleaned.loc[df_cleaned[col] > upper_bound, col] = upper_bound
                    logger.info(f"Capped {len(outliers)} outliers in column '{col}' using IQR method")
        
        return df_cleaned
    
    def _encode_categorical_variables(self, df: pd.DataFrame, categorical_cols: List[str]) -> pd.DataFrame:
        """Encode categorical variables appropriately."""
        df_encoded = df.copy()
        
        for col in categorical_cols:
            if col not in df_encoded.columns:
                continue
                
            if self.config["encoding_strategy"] == "auto":
                # Use label encoding for high cardinality, one-hot for low
                unique_count = df_encoded[col].nunique()
                if unique_count <= 10:
                    # One-hot encoding for low cardinality
                    dummies = pd.get_dummies(df_encoded[col], prefix=col)
                    df_encoded = pd.concat([df_encoded, dummies], axis=1)
                    df_encoded = df_encoded.drop(columns=[col])
                    logger.info(f"Applied one-hot encoding to column '{col}'")
                else:
                    # Label encoding for high cardinality
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                    logger.info(f"Applied label encoding to column '{col}'")
            else:
                # Use specified strategy
                if self.config["encoding_strategy"] == "label":
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                    logger.info(f"Applied label encoding to column '{col}'")
                elif self.config["encoding_strategy"] == "onehot":
                    dummies = pd.get_dummies(df_encoded[col], prefix=col)
                    df_encoded = pd.concat([df_encoded, dummies], axis=1)
                    df_encoded = df_encoded.drop(columns=[col])
                    logger.info(f"Applied one-hot encoding to column '{col}'")
        
        return df_encoded
    
    def _scale_numerical_variables(self, df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
        """Scale numerical variables."""
        df_scaled = df.copy()
        
        if not numeric_cols:
            return df_scaled
        
        try:
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            
            # Scale only numeric columns that exist
            existing_numeric_cols = [col for col in numeric_cols if col in df_scaled.columns]
            if existing_numeric_cols:
                df_scaled[existing_numeric_cols] = scaler.fit_transform(df_scaled[existing_numeric_cols])
                logger.info(f"Scaled {len(existing_numeric_cols)} numerical columns")
        except Exception as e:
            logger.warning(f"Scaling failed: {str(e)}")
        
        return df_scaled
    
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate rows."""
        initial_rows = len(df)
        df_no_duplicates = df.drop_duplicates()
        removed_rows = initial_rows - len(df_no_duplicates)
        
        if removed_rows > 0:
            logger.info(f"Removed {removed_rows} duplicate rows")
        
        return df_no_duplicates
    
    def _optimize_memory_usage(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize memory usage of the dataframe."""
        df_optimized = df.copy()
        
        for col in df_optimized.columns:
            if df_optimized[col].dtype == 'object':
                df_optimized[col] = df_optimized[col].astype('category')
        
        logger.info("Memory usage optimized")
        return df_optimized
    
    def _generate_cleaning_summary(self, original_shape: tuple, final_shape: tuple, 
                                 column_analysis: Dict, execution_time: float) -> Dict[str, Any]:
        """Generate a comprehensive cleaning summary."""
        return {
            "rows_removed": original_shape[0] - final_shape[0],
            "columns_removed": original_shape[1] - final_shape[1],
            "column_types": {
                "id_columns": len(column_analysis.get('id_columns', [])),
                "date_columns": len(column_analysis.get('date_columns', [])),
                "text_columns": len(column_analysis.get('text_columns', [])),
                "categorical_columns": len(column_analysis.get('categorical_columns', [])),
                "numeric_columns": len(column_analysis.get('numeric_columns', [])),
                "boolean_columns": len(column_analysis.get('boolean_columns', []))
            },
            "feature_engineering_applied": len(column_analysis.get('date_columns', [])) > 0,
            "text_preservation": len(column_analysis.get('text_columns', [])) > 0,
            "execution_time": execution_time
        }
