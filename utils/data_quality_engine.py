"""
Data Quality Engine - Intelligent data quality monitoring and alerting.
This module provides production-ready data quality assessment for any dataset.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class QualityAlert:
    """Represents a data quality alert."""
    column: str
    issue_type: str
    severity: str  # 'critical', 'warning', 'info'
    message: str
    value: Any

class DataQualityEngine:
    """
    Intelligent data quality monitoring engine.
    Detects critical issues and provides actionable recommendations.
    """
    
    def __init__(self):
        # Quality thresholds (configurable)
        self.thresholds = {
            'missing_pct_critical': 0.5,  # >50% missing
            'missing_pct_warning': 0.2,   # >20% missing
            'skewness_critical': 2.0,     # |skew| > 2
            'skewness_warning': 1.0,      # |skew| > 1
            'kurtosis_critical': 3.0,     # |kurtosis| > 3
            'kurtosis_warning': 2.0,      # |kurtosis| > 2
            'unique_pct_critical': 0.9,   # >90% unique (sparse)
            'unique_pct_warning': 0.7,    # >70% unique
            'correlation_critical': 0.95,  # |correlation| > 0.95 (redundant)
            'outlier_pct_critical': 0.1,  # >10% outliers
            'outlier_pct_warning': 0.05,  # >5% outliers
            'zero_pct_critical': 0.8,     # >80% zeros (sparse)
            'zero_pct_warning': 0.5,      # >50% zeros
            'negative_critical': 0.0,     # Negative values in non-negative context
            'range_critical': 0.0,        # Values outside expected range
        }
    
    def assess_data_quality(self, df: pd.DataFrame, column_analysis: Dict) -> Dict[str, Any]:
        """
        Comprehensive data quality assessment.
        
        Args:
            df (pd.DataFrame): Input dataframe
            column_analysis (Dict): Column analysis results
            
        Returns:
            Dict containing quality assessment results
        """
        logger.info("Starting comprehensive data quality assessment...")
        
        alerts = []
        overall_score = 100
        
        # Assess each column
        for col in df.columns:
            column_alerts = self._assess_column_quality(df, col, column_analysis)
            alerts.extend(column_alerts)
        
        # Calculate overall score
        overall_score = self._calculate_overall_score(alerts)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(alerts)
        
        # Generate quality summary
        quality_summary = self._generate_quality_summary(alerts, overall_score)
        
        quality_report = {
            'overall_score': overall_score,
            'critical_issues': [alert for alert in alerts if alert.severity == 'critical'],
            'warnings': [alert for alert in alerts if alert.severity == 'warning'],
            'recommendations': recommendations,
            'summary': quality_summary
        }
        
        logger.info(f"Data quality assessment completed: {quality_report['overall_score']}/100")
        logger.info(f"  Critical issues: {len(quality_report['critical_issues'])}")
        logger.info(f"  Warnings: {len(quality_report['warnings'])}")
        
        return quality_report
    
    def _is_one_hot(self, col_data: pd.Series) -> bool:
        unique_vals = set(col_data.dropna().unique())
        return unique_vals.issubset({0, 1}) and len(unique_vals) == 2

    def _is_engineered_feature(self, col_name: str) -> bool:
        """Check if column is a feature-engineered column."""
        engineered_patterns = [
            '_div_', '_minus_', '_plus_', '_times_', '_squared', '_cubed', '_sqrt', '_log',
            '_binned', '_scaled', '_normalized', '_encoded', '_interaction',
            'ratio_', 'diff_', 'pct_', 'rank_', 'lag_', 'lead_'
        ]
        return any(pattern in col_name.lower() for pattern in engineered_patterns)
    
    def _assess_column_quality(self, df: pd.DataFrame, col_name: str, column_analysis: Dict) -> List[QualityAlert]:
        alerts = []
        col_data = df[col_name]
        
        # Get column type information for intelligent assessment
        col_types = column_analysis.get('types', {})
        is_id_column = col_name in col_types.get('id_columns', []) or col_name in col_types.get('primary_keys', []) or col_name in col_types.get('foreign_keys', [])
        is_text_column = col_name in col_types.get('text_columns', [])
        is_categorical = col_name in col_types.get('categorical_columns', [])
        is_engineered = self._is_engineered_feature(col_name)
        
        # 1. Missing Data Assessment (always check this)
        missing_pct = col_data.isnull().sum() / len(col_data)
        if missing_pct > self.thresholds['missing_pct_critical']:
            alerts.append(QualityAlert(
                column=col_name,
                issue_type='missing_data',
                severity='critical',
                message=f"High missing data: {missing_pct:.1%}",
                value=missing_pct
            ))
        elif missing_pct > self.thresholds['missing_pct_warning']:
            alerts.append(QualityAlert(
                column=col_name,
                issue_type='missing_data',
                severity='warning',
                message=f"Missing data: {missing_pct:.1%}",
                value=missing_pct
            ))
        
        # Skip numeric checks for one-hot columns
        if pd.api.types.is_numeric_dtype(col_data) and not pd.api.types.is_bool_dtype(col_data):
            if self._is_one_hot(col_data):
                # Only check for class imbalance in one-hot columns
                counts = col_data.value_counts(dropna=True)
                if len(counts) == 2 and min(counts) / max(counts) < 0.1:
                    alerts.append(QualityAlert(
                        column=col_name,
                        issue_type='imbalance',
                        severity='warning',
                        message=f"Highly imbalanced one-hot column: {counts.to_dict()}",
                        value=counts.to_dict()
                    ))
                return alerts
        
        # 2. Relaxed Distribution Assessment for Engineered Features
        if pd.api.types.is_numeric_dtype(col_data) and not pd.api.types.is_bool_dtype(col_data):
            numeric_data = col_data.dropna()
            if len(numeric_data) > 0:
                # Use relaxed thresholds for engineered features
                skew_critical = 5.0 if is_engineered else self.thresholds['skewness_critical']
                skew_warning = 3.0 if is_engineered else self.thresholds['skewness_warning']
                kurt_critical = 10.0 if is_engineered else self.thresholds['kurtosis_critical']
                kurt_warning = 5.0 if is_engineered else self.thresholds['kurtosis_warning']
                outlier_critical = 0.3 if is_engineered else self.thresholds['outlier_pct_critical']
                outlier_warning = 0.2 if is_engineered else self.thresholds['outlier_pct_warning']
                
                # Skewness (only flag original columns, be very lenient with engineered)
                if not is_engineered:
                    skewness = abs(numeric_data.skew())
                    if skewness > skew_critical:
                        alerts.append(QualityAlert(
                            column=col_name,
                            issue_type='skewness',
                            severity='critical',
                            message=f"High skewness: {skewness:.2f}",
                            value=skewness
                        ))
                    elif skewness > skew_warning:
                        alerts.append(QualityAlert(
                            column=col_name,
                            issue_type='skewness',
                            severity='warning',
                            message=f"Skewed distribution: {skewness:.2f}",
                            value=skewness
                        ))
                
                # Kurtosis (only flag original columns, be very lenient with engineered)
                if not is_engineered:
                    kurtosis = abs(numeric_data.kurtosis())
                    if kurtosis > kurt_critical:
                        alerts.append(QualityAlert(
                            column=col_name,
                            issue_type='kurtosis',
                            severity='critical',
                            message=f"High kurtosis: {kurtosis:.2f}",
                            value=kurtosis
                        ))
                    elif kurtosis > kurt_warning:
                        alerts.append(QualityAlert(
                            column=col_name,
                            issue_type='kurtosis',
                            severity='warning',
                            message=f"High kurtosis: {kurtosis:.2f}",
                            value=kurtosis
                        ))
                
                # Outliers (relaxed for engineered features)
                outlier_pct = self._calculate_outlier_percentage(numeric_data)
                if outlier_pct > outlier_critical:
                    severity = 'warning' if is_engineered else 'critical'
                    alerts.append(QualityAlert(
                        column=col_name,
                        issue_type='outliers',
                        severity=severity,
                        message=f"Outliers detected: {outlier_pct:.1%}",
                        value=outlier_pct
                    ))
                elif outlier_pct > outlier_warning and not is_engineered:
                    alerts.append(QualityAlert(
                        column=col_name,
                        issue_type='outliers',
                        severity='warning',
                        message=f"Outliers detected: {outlier_pct:.1%}",
                        value=outlier_pct
                    ))
                
                # Zero percentage (skip for ratio/division features)
                if not ('_div_' in col_name.lower() or '_ratio' in col_name.lower()):
                    zero_pct = (numeric_data == 0).sum() / len(numeric_data)
                    if zero_pct > self.thresholds['zero_pct_critical']:
                        alerts.append(QualityAlert(
                            column=col_name,
                            issue_type='zeros',
                            severity='critical',
                            message=f"High zero percentage: {zero_pct:.1%}",
                            value=zero_pct
                        ))
                    elif zero_pct > self.thresholds['zero_pct_warning']:
                        alerts.append(QualityAlert(
                            column=col_name,
                            issue_type='zeros',
                            severity='warning',
                            message=f"High zeros: {zero_pct:.1%}",
                            value=zero_pct
                        ))
                
                # Negative values in non-negative contexts (only for original columns)
                if not is_engineered and col_name.lower() in ['age', 'salary', 'price', 'amount', 'count', 'quantity']:
                    negative_pct = (numeric_data < 0).sum() / len(numeric_data)
                    if negative_pct > 0:
                        alerts.append(QualityAlert(
                            column=col_name,
                            issue_type='negative_values',
                            severity='critical',
                            message=f"Negative values in non-negative context: {negative_pct:.1%}",
                            value=negative_pct
                        ))
        
        # 3. Intelligent Cardinality Assessment (skip ID and text columns)
        if df[col_name].dtype == 'object':
            # Get column type information for intelligent assessment
            col_types = column_analysis.get('types', {})
            is_id_column = col_name in col_types.get('id_columns', []) or col_name in col_types.get('primary_keys', []) or col_name in col_types.get('foreign_keys', [])
            is_text_column = col_name in col_types.get('text_columns', [])
            is_categorical = col_name in col_types.get('categorical_columns', [])
            
            # Skip cardinality checks for ID and text columns (high cardinality is expected)
            if not is_id_column and not is_text_column:
                unique_pct = df[col_name].nunique() / len(df[col_name])
                
                # For categorical columns, high cardinality is more concerning
                if is_categorical and unique_pct > 0.8:
                    alerts.append(QualityAlert(
                        column=col_name,
                        issue_type='high_cardinality',
                        severity='warning',
                        message=f"High cardinality for categorical: {unique_pct:.1%}",
                        value=unique_pct
                    ))
                # For other object columns, use relaxed thresholds
                elif not is_categorical:
                    if unique_pct > 0.95:  # More relaxed threshold
                        alerts.append(QualityAlert(
                            column=col_name,
                            issue_type='high_cardinality',
                            severity='warning',  # Downgraded from critical
                            message=f"High cardinality: {unique_pct:.1%}",
                            value=unique_pct
                        ))
        
        return alerts
    
    def _calculate_outlier_percentage(self, data: pd.Series) -> float:
        # Only run on numeric columns, skip booleans and one-hot
        if not (pd.api.types.is_numeric_dtype(data) and not pd.api.types.is_bool_dtype(data)):
            return 0.0
        unique_vals = set(data.dropna().unique())
        if unique_vals.issubset({0, 1}) and len(unique_vals) == 2:
            return 0.0
        if data.empty or data.nunique() <= 1 or data.isnull().all():
            return 0.0
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        if IQR == 0:
            return 0.0
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = data[(data < lower_bound) | (data > upper_bound)]
        return len(outliers) / len(data)
    
    def _calculate_overall_score(self, alerts: List[QualityAlert]) -> int:
        """Calculate overall quality score with feature engineering awareness."""
        base_score = 100
        deductions = 0
        
        # Count engineered vs original column issues
        engineered_alerts = [alert for alert in alerts if self._is_engineered_feature(alert.column)]
        original_alerts = [alert for alert in alerts if not self._is_engineered_feature(alert.column)]
        
        # Deduct heavily for original data issues, lightly for engineered feature issues
        original_critical = len([alert for alert in original_alerts if alert.severity == 'critical'])
        original_warnings = len([alert for alert in original_alerts if alert.severity == 'warning'])
        engineered_critical = len([alert for alert in engineered_alerts if alert.severity == 'critical'])
        engineered_warnings = len([alert for alert in engineered_alerts if alert.severity == 'warning'])
        
        # Heavy deductions for original data issues
        deductions += original_critical * 15  # Original critical issues are serious
        deductions += original_warnings * 5   # Original warnings are concerning
        
        # Light deductions for engineered feature issues (expected to have extreme distributions)
        deductions += engineered_critical * 3  # Engineered critical issues are less serious
        deductions += engineered_warnings * 1  # Engineered warnings are expected
        
        # Bonus for good original data quality
        if original_critical == 0 and original_warnings <= 2:
            bonus = 10
        elif original_critical == 0:
            bonus = 5
        else:
            bonus = 0
        
        final_score = max(0, min(100, base_score - deductions + bonus))
        return final_score
    
    def _generate_recommendations(self, alerts: List[QualityAlert]) -> List[str]:
        """Generate actionable recommendations based on quality issues."""
        recommendations = []
        
        critical_issues = [alert for alert in alerts if alert.severity == 'critical']
        warnings = [alert for alert in alerts if alert.severity == 'warning']
        
        # Missing data recommendations
        missing_issues = [issue for issue in critical_issues + warnings if issue.issue_type == 'missing_data']
        if missing_issues:
            recommendations.append(f"Address missing data in {len(missing_issues)} columns")
        
        # Outlier recommendations
        outlier_issues = [issue for issue in warnings if issue.issue_type == 'outliers']
        if outlier_issues:
            recommendations.append(f"Investigate outliers in {len(outlier_issues)} columns")
        
        # Skewness recommendations
        skew_issues = [issue for issue in warnings if issue.issue_type == 'skewness']
        if skew_issues:
            recommendations.append(f"Consider transformations for {len(skew_issues)} skewed columns")
        
        # Cardinality recommendations
        cardinality_issues = [issue for issue in warnings if issue.issue_type == 'high_cardinality']
        if cardinality_issues:
            recommendations.append(f"Apply encoding to {len(cardinality_issues)} high-cardinality columns")
        
        if not recommendations:
            recommendations.append("Data quality is good - no immediate actions required")
        
        return recommendations
    
    def _generate_quality_summary(self, alerts: List[QualityAlert], overall_score: int) -> Dict:
        """Generate quality summary for reporting."""
        # Count unique columns that have alerts
        columns_with_alerts = set(alert.column for alert in alerts)
        
        return {
            'total_columns_with_issues': len(columns_with_alerts),
            'critical_issues': len([alert for alert in alerts if alert.severity == 'critical']),
            'warnings': len([alert for alert in alerts if alert.severity == 'warning']),
            'quality_score': overall_score,
            'quality_level': self._get_quality_level(overall_score),
            'top_issues': self._get_top_issues(alerts)
        }
    
    def _get_quality_level(self, score: int) -> str:
        """Get quality level based on score."""
        if score >= 90:
            return "Excellent"
        elif score >= 80:
            return "Good"
        elif score >= 70:
            return "Fair"
        elif score >= 60:
            return "Poor"
        else:
            return "Critical"
    
    def _get_top_issues(self, alerts: List[QualityAlert]) -> List[str]:
        """Get top 3 most common issues."""
        issue_counts = {}
        for alert in alerts:
            issue_counts[alert.issue_type] = issue_counts.get(alert.issue_type, 0) + 1
        
        sorted_issues = sorted(issue_counts.items(), key=lambda x: x[1], reverse=True)
        return [issue[0] for issue in sorted_issues[:3]] 