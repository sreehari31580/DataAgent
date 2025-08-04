"""
Advanced Feature Engineering Engine - Intelligent feature creation and selection.
This module provides production-ready feature engineering for any dataset.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import KBinsDiscretizer
import re
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

@dataclass
class FeatureInfo:
    """Represents information about a generated feature."""
    name: str
    type: str  # 'binned', 'time_series', 'text', 'interaction', 'statistical'
    source_columns: List[str]
    description: str
    importance_score: Optional[float] = None

class AdvancedFeatureEngine:
    """
    Advanced feature engineering engine with intelligent feature creation.
    """
    
    def __init__(self):
        self.features_created = []
        self.feature_importance = {}
        
    def engineer_features(self, df: pd.DataFrame, column_analysis: Dict) -> Tuple[pd.DataFrame, Dict]:
        """
        Comprehensive feature engineering for any dataset.
        
        Args:
            df (pd.DataFrame): Input dataframe
            column_analysis (Dict): Column analysis results
            
        Returns:
            Tuple of (enhanced_df, feature_info)
        """
        logger.info("Starting advanced feature engineering...")
        
        enhanced_df = df.copy()
        feature_info = {
            'features_created': [],
            'feature_importance': {},
            'engineering_summary': {}
        }
        
        # 1. Automatic Binning for Continuous Variables
        enhanced_df, binning_info = self._create_automatic_bins(enhanced_df, column_analysis)
        feature_info['features_created'].extend(binning_info)
        
        # 2. Time-Series Intelligence
        enhanced_df, time_series_info = self._extract_time_series_features(enhanced_df, column_analysis)
        feature_info['features_created'].extend(time_series_info)
        
        # 3. Text-to-Features
        enhanced_df, text_features_info = self._extract_text_features(enhanced_df, column_analysis)
        feature_info['features_created'].extend(text_features_info)
        
        # 4. Statistical Features
        enhanced_df, statistical_info = self._create_statistical_features(enhanced_df, column_analysis)
        feature_info['features_created'].extend(statistical_info)
        
        # 5. Interaction Features
        enhanced_df, interaction_info = self._create_interaction_features(enhanced_df, column_analysis)
        feature_info['features_created'].extend(interaction_info)
        
        # 6. Smart Feature Selection
        feature_importance = self._calculate_feature_importance(enhanced_df)
        feature_info['feature_importance'] = feature_importance
        
        # 7. Generate Summary
        feature_info['engineering_summary'] = self._generate_engineering_summary(feature_info)
        
        logger.info(f"Feature engineering completed: {len(feature_info['features_created'])} features created")
        logger.info(f"  Original columns: {len(df.columns)}")
        logger.info(f"  Enhanced columns: {len(enhanced_df.columns)}")
        
        return enhanced_df, feature_info
    
    def _create_automatic_bins(self, df: pd.DataFrame, column_analysis: Dict) -> Tuple[pd.DataFrame, List[FeatureInfo]]:
        """Create optimal bins for continuous variables."""
        features_created = []
        numeric_columns = column_analysis.get('numeric_columns', [])
        
        for col in numeric_columns:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                # Skip if too few unique values
                if df[col].nunique() < 5:
                    continue
                
                try:
                    # Create quantile-based bins
                    bin_col_name = f"{col}_bins"
                    df[bin_col_name] = pd.qcut(df[col], q=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'], duplicates='drop')
                    
                    features_created.append(FeatureInfo(
                        name=bin_col_name,
                        type='binned',
                        source_columns=[col],
                        description=f"Quantile-based bins for {col}"
                    ))
                    
                    # Create equal-width bins
                    equal_bin_col_name = f"{col}_equal_bins"
                    df[equal_bin_col_name] = pd.cut(df[col], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
                    
                    features_created.append(FeatureInfo(
                        name=equal_bin_col_name,
                        type='binned',
                        source_columns=[col],
                        description=f"Equal-width bins for {col}"
                    ))
                    
                except Exception as e:
                    logger.warning(f"Could not create bins for {col}: {e}")
        
        return df, features_created
    
    def _extract_time_series_features(self, df: pd.DataFrame, column_analysis: Dict) -> Tuple[pd.DataFrame, List[FeatureInfo]]:
        """Extract time-series features from date columns."""
        features_created = []
        date_columns = column_analysis.get('date_columns', [])
        
        for col in date_columns:
            if col in df.columns:
                try:
                    # Convert to datetime if not already
                    if df[col].dtype == 'object':
                        # Try specific date formats to avoid warnings
                        try:
                            df[col] = pd.to_datetime(df[col], format='%Y-%m-%d', errors='coerce')
                        except:
                            try:
                                df[col] = pd.to_datetime(df[col], format='mixed', errors='coerce')
                            except:
                                df[col] = pd.to_datetime(df[col], errors='coerce')
                    
                    if pd.api.types.is_datetime64_any_dtype(df[col]):
                        # Extract basic time features
                        df[f"{col}_year"] = df[col].dt.year
                        df[f"{col}_month"] = df[col].dt.month
                        df[f"{col}_day"] = df[col].dt.day
                        df[f"{col}_dayofweek"] = df[col].dt.dayofweek
                        df[f"{col}_quarter"] = df[col].dt.quarter
                        
                        features_created.extend([
                            FeatureInfo(f"{col}_year", 'time_series', [col], f"Year from {col}"),
                            FeatureInfo(f"{col}_month", 'time_series', [col], f"Month from {col}"),
                            FeatureInfo(f"{col}_day", 'time_series', [col], f"Day from {col}"),
                            FeatureInfo(f"{col}_dayofweek", 'time_series', [col], f"Weekday from {col}"),
                            FeatureInfo(f"{col}_quarter", 'time_series', [col], f"Quarter from {col}")
                        ])
                        
                        # Create rolling features if we have multiple dates
                        if len(df[col].dropna()) > 1:
                            # Days since earliest date
                            min_date = df[col].min()
                            df[f"{col}_days_since_start"] = (df[col] - min_date).dt.days
                            
                            features_created.append(FeatureInfo(
                                f"{col}_days_since_start", 'time_series', [col], 
                                f"Days since earliest {col}"
                            ))
                
                except Exception as e:
                    logger.warning(f"Could not extract time features from {col}: {e}")
        
        return df, features_created
    
    def _extract_text_features(self, df: pd.DataFrame, column_analysis: Dict) -> Tuple[pd.DataFrame, List[FeatureInfo]]:
        """Extract features from text columns."""
        features_created = []
        text_columns = column_analysis.get('text_columns', [])
        
        for col in text_columns:
            if col in df.columns and df[col].dtype == 'object':
                try:
                    # Basic text features
                    df[f"{col}_length"] = df[col].astype(str).str.len()
                    df[f"{col}_word_count"] = df[col].astype(str).str.split().str.len()
                    
                    features_created.extend([
                        FeatureInfo(f"{col}_length", 'text', [col], f"Character length of {col}"),
                        FeatureInfo(f"{col}_word_count", 'text', [col], f"Word count of {col}")
                    ])
                    
                    # Sentiment analysis (simple approach)
                    positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'perfect', 'love', 'like']
                    negative_words = ['bad', 'terrible', 'awful', 'hate', 'dislike', 'poor', 'worst', 'horrible']
                    
                    df[f"{col}_positive_words"] = df[col].astype(str).str.lower().str.count('|'.join(positive_words))
                    df[f"{col}_negative_words"] = df[col].astype(str).str.lower().str.count('|'.join(negative_words))
                    df[f"{col}_sentiment_score"] = df[f"{col}_positive_words"] - df[f"{col}_negative_words"]
                    
                    features_created.extend([
                        FeatureInfo(f"{col}_positive_words", 'text', [col], f"Positive word count in {col}"),
                        FeatureInfo(f"{col}_negative_words", 'text', [col], f"Negative word count in {col}"),
                        FeatureInfo(f"{col}_sentiment_score", 'text', [col], f"Sentiment score for {col}")
                    ])
                    
                    # TF-IDF for high cardinality text (if unique ratio > 0.5)
                    unique_ratio = df[col].nunique() / len(df[col])
                    if unique_ratio > 0.5 and len(df[col].dropna()) > 5:
                        try:
                            # Simple TF-IDF approach
                            text_data = df[col].fillna('').astype(str)
                            tfidf = TfidfVectorizer(max_features=5, stop_words='english')
                            tfidf_features = tfidf.fit_transform(text_data)
                            
                            # Add top TF-IDF features
                            feature_names = tfidf.get_feature_names_out()
                            for i, feature_name in enumerate(feature_names):
                                col_name = f"{col}_tfidf_{feature_name}"
                                df[col_name] = tfidf_features[:, i].toarray().flatten()
                                
                                features_created.append(FeatureInfo(
                                    col_name, 'text', [col], f"TF-IDF feature '{feature_name}' for {col}"
                                ))
                        
                        except Exception as e:
                            logger.warning(f"Could not create TF-IDF features for {col}: {e}")
                
                except Exception as e:
                    logger.warning(f"Could not extract text features from {col}: {e}")
        
        return df, features_created
    
    def _create_statistical_features(self, df: pd.DataFrame, column_analysis: Dict) -> Tuple[pd.DataFrame, List[FeatureInfo]]:
        """Create statistical features from numeric columns."""
        features_created = []
        numeric_columns = column_analysis.get('numeric_columns', [])
        
        if len(numeric_columns) > 1:
            # Create ratio features between numeric columns
            for i, col1 in enumerate(numeric_columns):
                for col2 in numeric_columns[i+1:]:
                    if col1 in df.columns and col2 in df.columns:
                        try:
                            # Ratio feature
                            ratio_col = f"{col1}_div_{col2}"
                            df[ratio_col] = df[col1] / (df[col2] + 1e-8)  # Avoid division by zero
                            
                            features_created.append(FeatureInfo(
                                ratio_col, 'statistical', [col1, col2], f"Ratio of {col1} to {col2}"
                            ))
                            
                            # Difference feature
                            diff_col = f"{col1}_minus_{col2}"
                            df[diff_col] = df[col1] - df[col2]
                            
                            features_created.append(FeatureInfo(
                                diff_col, 'statistical', [col1, col2], f"Difference between {col1} and {col2}"
                            ))
                        
                        except Exception as e:
                            logger.warning(f"Could not create statistical features for {col1} and {col2}: {e}")
        
        return df, features_created
    
    def _create_interaction_features(self, df: pd.DataFrame, column_analysis: Dict) -> Tuple[pd.DataFrame, List[FeatureInfo]]:
        """Create interaction features between categorical and numeric columns."""
        features_created = []
        categorical_columns = column_analysis.get('categorical_columns', [])
        numeric_columns = column_analysis.get('numeric_columns', [])
        
        # Create interaction features between categorical and numeric columns
        for cat_col in categorical_columns[:3]:  # Limit to top 3 categorical columns
            for num_col in numeric_columns[:3]:  # Limit to top 3 numeric columns
                if cat_col in df.columns and num_col in df.columns:
                    try:
                        # Mean encoding
                        mean_encoded_col = f"{num_col}_mean_by_{cat_col}"
                        mean_values = df.groupby(cat_col)[num_col].mean()
                        df[mean_encoded_col] = df[cat_col].map(mean_values)
                        
                        features_created.append(FeatureInfo(
                            mean_encoded_col, 'interaction', [cat_col, num_col], 
                            f"Mean of {num_col} grouped by {cat_col}"
                        ))
                        
                        # Count encoding
                        count_encoded_col = f"{cat_col}_count"
                        df[count_encoded_col] = df[cat_col].map(df[cat_col].value_counts())
                        
                        features_created.append(FeatureInfo(
                            count_encoded_col, 'interaction', [cat_col], f"Count of {cat_col} values"
                        ))
                    
                    except Exception as e:
                        logger.warning(f"Could not create interaction features for {cat_col} and {num_col}: {e}")
        
        return df, features_created
    
    def _calculate_feature_importance(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate feature importance using variance and correlation."""
        feature_importance = {}
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if col in df.columns:
                try:
                    # Use variance as a simple importance measure
                    variance = df[col].var()
                    feature_importance[col] = variance if not pd.isna(variance) else 0
                except:
                    feature_importance[col] = 0
        
        # Sort by importance
        sorted_importance = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_importance)
    
    def _generate_engineering_summary(self, feature_info: Dict) -> Dict:
        """Generate summary of feature engineering results."""
        features_created = feature_info.get('features_created', [])
        
        # Count features by type
        type_counts = {}
        for feature in features_created:
            feature_type = feature.type
            type_counts[feature_type] = type_counts.get(feature_type, 0) + 1
        
        # Get top features from feature importance (only engineered features)
        feature_importance = feature_info.get('feature_importance', {})
        engineered_feature_names = [f.name for f in features_created]
        engineered_importance = {k: v for k, v in feature_importance.items() if k in engineered_feature_names}
        top_engineered_features = sorted(engineered_importance.items(), key=lambda x: x[1], reverse=True)
        top_features = [name for name, _ in top_engineered_features[:10]]
        
        return {
            'total_features_created': len(features_created),
            'feature_types': type_counts,
            'top_features': top_features
        } 