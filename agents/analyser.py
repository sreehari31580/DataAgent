"""
AnalyserAgent - Enhanced data analysis with intelligent column handling.
Now excludes ID columns and provides more meaningful insights.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
import logging
from dataclasses import dataclass
from datetime import datetime
import warnings
import traceback
warnings.filterwarnings('ignore')

# Import our ColumnAnalyzer
from utils.column_analyzer import ColumnAnalyzer
from utils.data_quality_engine import DataQualityEngine

logger = logging.getLogger(__name__)

@dataclass
class AnalysisResult:
    """Structured result from data analysis operations."""
    basic_summary: Dict[str, Any]
    statistical_insights: Dict[str, Any]
    correlation_matrix: pd.DataFrame
    distribution_analysis: Dict[str, Any]
    data_quality_report: Dict[str, Any]
    feature_importance: Dict[str, Any]
    analysis_summary: Dict[str, Any]
    column_analysis: Dict[str, Any]
    execution_time: float
    raw_stats: Optional[dict] = None
    data_driven_insights: Optional[dict] = None
    dataset_metadata: Optional[dict] = None
    error: Optional[str] = None

class AnalyserAgent:
    """
    Enhanced AnalyserAgent with intelligent column analysis and meaningful insights.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the AnalyserAgent with configuration."""
        default_config = {
            "correlation_threshold": 0.7,
            "outlier_detection": True,
            "statistical_tests": True,
            "feature_importance_method": "variance",
            "max_categories_for_analysis": 20,
            "exclude_id_columns": True,
            "include_date_features": True,
            "text_analysis": True
        }
        
        # Merge custom config with defaults
        if config:
            default_config.update(config)
        
        self.config = default_config
        self.column_analyzer = ColumnAnalyzer()
        self.quality_engine = DataQualityEngine()
        logger.info("AnalyserAgent initialized with configuration")
    
    def analyze_data(self, file_path: str, raw_stats: Optional[dict] = None, original_data: Optional[pd.DataFrame] = None) -> AnalysisResult:
        """
        Analyze data with intelligent column-aware processing.
        
        Args:
            file_path (str): Path to the input data file
            
        Returns:
            AnalysisResult: Structured analysis results
        """
        start_time = datetime.now()
        
        try:
            # Load data
            from utils.data_io import DataIO
            data_io = DataIO()
            df, metadata = data_io.load_and_validate(file_path)
            logger.info(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")

            # Analyze columns intelligently
            column_analysis = self.column_analyzer.analyze_columns(df)
            logger.info(f"Column analysis completed: {len(column_analysis['id_columns'])} IDs, "
                        f"{len(column_analysis['date_columns'])} dates, {len(column_analysis['text_columns'])} texts")

            # Handle empty dataset
            if column_analysis.get('summary', {}).get('empty_dataset', False):
                logger.warning("Empty dataset detected - returning minimal analysis")
                return AnalysisResult(
                    basic_summary={'dataset_info': {'total_rows': 0, 'total_columns': len(df.columns)}},
                    statistical_insights={},
                    correlation_matrix=pd.DataFrame(),
                    distribution_analysis={},
                    data_quality_report={'overall_score': 0, 'completeness': {'score': 0}},
                    feature_importance={},
                    analysis_summary={'dataset_overview': {'data_quality_score': 0}},
                    column_analysis=column_analysis,
                    execution_time=(datetime.now() - start_time).total_seconds(),
                    raw_stats=raw_stats
                )
            
            # Get analysis-ready columns (exclude IDs, include meaningful features)
            analysis_columns = self._get_analysis_columns(df, column_analysis)
            logger.info(f"Analysis-ready columns: {len(analysis_columns)}")
            
            # Perform analysis pipeline
            basic_summary = self._generate_basic_summary(df, column_analysis)
            statistical_insights = self._generate_statistical_insights(df, analysis_columns)
            correlation_matrix = self._analyze_correlations(df, analysis_columns)
            distribution_analysis = self._analyze_distributions(df, analysis_columns)
            
            # Use feature-engineered data for quality assessment to leverage feature engineering awareness
            # Quality engine can now properly detect and handle engineered features
            quality_df = df  # Always use processed data with feature engineering
            data_quality_report = self._assess_data_quality(quality_df, column_analysis)
            
            feature_importance = self._analyze_feature_importance(df, analysis_columns)
            
            # Generate data-driven insights using original data if available
            insights_df = original_data if original_data is not None else df
            data_driven_insights = self._generate_data_driven_insights(insights_df, column_analysis, raw_stats)
            
            # --- Advanced EDA/Metadata ---
            dataset_metadata = {}
            numeric_cols = column_analysis.get('numeric_columns', [])
            if numeric_cols:
                variances = df[numeric_cols].var().sort_values(ascending=False)
                skewness = df[numeric_cols].skew()
                kurtosis = df[numeric_cols].kurt()
                dataset_metadata['top_variance_features'] = variances.head(5).to_dict()
                dataset_metadata['high_skew_columns'] = skewness[skewness.abs() > 1].to_dict()
                dataset_metadata['high_kurtosis_columns'] = kurtosis[kurtosis.abs() > 3].to_dict()
                dataset_metadata['kurtosis'] = kurtosis.to_dict()
                dataset_metadata['skewness'] = skewness.to_dict()
                dataset_metadata['variances'] = variances.to_dict()
            # Add shape, dtypes, missingness
            dataset_metadata['rows'] = df.shape[0]
            dataset_metadata['columns'] = df.shape[1]
            dataset_metadata['dtypes'] = df.dtypes.value_counts().to_dict()
            dataset_metadata['missing_pct'] = df.isnull().mean().round(3).to_dict()
            # Pass this metadata to LLMReportAgent (add to AnalysisResult if needed)
            
            # Generate comprehensive analysis summary
            analysis_summary = self._generate_analysis_summary(
                df, column_analysis, statistical_insights, correlation_matrix, 
                distribution_analysis, data_quality_report, feature_importance
            )
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            logger.info(f"Data analysis completed in {execution_time:.2f} seconds")
            
            return AnalysisResult(
                basic_summary=basic_summary,
                statistical_insights=statistical_insights,
                correlation_matrix=correlation_matrix,
                distribution_analysis=distribution_analysis,
                data_quality_report=data_quality_report,
                feature_importance=feature_importance,
                analysis_summary=analysis_summary,
                column_analysis=column_analysis,
                execution_time=execution_time,
                raw_stats=raw_stats,
                data_driven_insights=data_driven_insights,
                dataset_metadata=dataset_metadata
            )
            
        except Exception as e:
            error_msg = f"Data analysis failed: {str(e)}"
            logger.error(error_msg)
            logger.error(f"Traceback: {traceback.format_exc()}")
            execution_time = (datetime.now() - start_time).total_seconds()
            return AnalysisResult(
                basic_summary={},
                statistical_insights={},
                correlation_matrix=pd.DataFrame(),
                distribution_analysis={},
                data_quality_report={},
                feature_importance={},
                analysis_summary={},
                column_analysis={},
                execution_time=execution_time,
                raw_stats=raw_stats,
                error=error_msg
            )
    
    def _get_analysis_columns(self, df: pd.DataFrame, column_analysis: Dict) -> List[str]:
        """Get columns suitable for statistical analysis."""
        analysis_columns = []
        
        # Include numeric columns
        analysis_columns.extend(column_analysis['numeric_columns'])
        
        # Include categorical columns (for encoding and analysis)
        if self.config["max_categories_for_analysis"] > 0:
            for col in column_analysis['categorical_columns']:
                if df[col].nunique() <= self.config["max_categories_for_analysis"]:
                    analysis_columns.append(col)
        
        # Include date-derived features
        if self.config["include_date_features"]:
            date_features = [col for col in df.columns if any(date_col in col for date_col in column_analysis['date_columns'])]
            analysis_columns.extend(date_features)
        
        # Exclude ID columns
        if self.config["exclude_id_columns"]:
            analysis_columns = [col for col in analysis_columns if col not in column_analysis['id_columns']]
        
        # Exclude text columns from statistical analysis
        analysis_columns = [col for col in analysis_columns if col not in column_analysis['text_columns']]
        
        logger.info(f"Selected {len(analysis_columns)} columns for analysis")
        return analysis_columns
    
    def _generate_basic_summary(self, df: pd.DataFrame, column_analysis: Dict) -> Dict[str, Any]:
        """Generate basic dataset summary with column-aware insights."""
        summary = {
            "dataset_info": {
                "total_rows": len(df),
                "total_columns": len(df.columns),
                "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
                "data_types": df.dtypes.value_counts().to_dict()
            },
            "column_breakdown": {
                "id_columns": len(column_analysis['id_columns']),
                "date_columns": len(column_analysis['date_columns']),
                "text_columns": len(column_analysis['text_columns']),
                "categorical_columns": len(column_analysis['categorical_columns']),
                "numeric_columns": len(column_analysis['numeric_columns']),
                "boolean_columns": len(column_analysis['boolean_columns'])
            },
            "missing_values": {
                "total_missing": df.isnull().sum().sum(),
                "missing_percentage": round(df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100, 2),
                "columns_with_missing": df.isnull().sum()[df.isnull().sum() > 0].to_dict()
            },
            "duplicates": {
                "duplicate_rows": df.duplicated().sum(),
                "duplicate_percentage": round(df.duplicated().sum() / len(df) * 100, 2)
            }
        }
        
        logger.info("Generated basic summary")
        return summary
    
    def _generate_statistical_insights(self, df: pd.DataFrame, analysis_columns: List[str]) -> Dict[str, Any]:
        """Generate comprehensive statistical insights."""
        insights = {
            "central_tendency": {},
            "variability": {},
            "skewness": {},
            "kurtosis": {},
            "outliers": {}
        }
        
        numeric_columns = [col for col in analysis_columns if pd.api.types.is_numeric_dtype(df[col])]
        
        for col in numeric_columns:
            if col in df.columns and not df[col].isnull().all():
                # Central tendency
                insights["central_tendency"][col] = {
                    "mean": round(df[col].mean(), 2),
                    "median": round(df[col].median(), 2),
                    "mode": df[col].mode().iloc[0] if not df[col].mode().empty else None
                }
                
                # Variability
                insights["variability"][col] = {
                    "std": round(df[col].std(), 2),
                    "variance": round(df[col].var(), 2),
                    "range": round(df[col].max() - df[col].min(), 2),
                    "iqr": round(df[col].quantile(0.75) - df[col].quantile(0.25), 2)
                }
                
                # Shape
                insights["skewness"][col] = round(df[col].skew(), 3)
                insights["kurtosis"][col] = round(df[col].kurtosis(), 3)
                
                # Outliers
                if self.config["outlier_detection"]:
                    outliers = self._detect_outliers(df[col])
                    insights["outliers"][col] = outliers
        
        logger.info(f"Generated statistical insights for {len(numeric_columns)} numeric columns")
        return insights
    
    def _detect_outliers(self, series: pd.Series) -> Dict[str, Any]:
        """Detect outliers using IQR method."""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = series[(series < lower_bound) | (series > upper_bound)]
        
        return {
            "iqr_method": {
                "count": len(outliers),
                "percentage": round(len(outliers) / len(series) * 100, 2),
                "values": outliers.tolist() if len(outliers) <= 10 else outliers.head(10).tolist()
            }
        }
    
    def _analyze_correlations(self, df: pd.DataFrame, analysis_columns: List[str]) -> pd.DataFrame:
        """Analyze correlations between numeric columns."""
        numeric_columns = [col for col in analysis_columns if pd.api.types.is_numeric_dtype(df[col])]
        
        if len(numeric_columns) < 2:
            return pd.DataFrame()
        
        correlation_matrix = df[numeric_columns].corr()
        
        # Find strong correlations
        threshold = self.config["correlation_threshold"]
        strong_correlations = []
        
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_value = correlation_matrix.iloc[i, j]
                if abs(corr_value) >= threshold:
                    strong_correlations.append({
                        "variables": f"{correlation_matrix.columns[i]} and {correlation_matrix.columns[j]}",
                        "correlation": round(corr_value, 3)
                    })
        
        logger.info(f"Found {len(strong_correlations)} strong correlations (|r| >= {threshold})")
        return correlation_matrix
    
    def _analyze_distributions(self, df: pd.DataFrame, analysis_columns: List[str]) -> Dict[str, Any]:
        """Analyze distributions of numeric columns."""
        distributions = {}
        numeric_columns = [col for col in analysis_columns if pd.api.types.is_numeric_dtype(df[col])]
        
        for col in numeric_columns:
            if col in df.columns and not df[col].isnull().all():
                # Basic distribution stats
                distributions[col] = {
                    "min": df[col].min(),
                    "max": df[col].max(),
                    "percentiles": {
                        "25%": df[col].quantile(0.25),
                        "50%": df[col].quantile(0.50),
                        "75%": df[col].quantile(0.75)
                    }
                }
                
                # Normality test
                if self.config["statistical_tests"] and len(df[col].dropna()) > 3:
                    try:
                        from scipy.stats import shapiro, anderson
                        shapiro_stat, shapiro_p = shapiro(df[col].dropna())
                        anderson_result = anderson(df[col].dropna())
                        
                        distributions[col]["normality_tests"] = {
                            "shapiro_wilk": {
                                "statistic": round(shapiro_stat, 3),
                                "p_value": round(shapiro_p, 3),
                                "is_normal": shapiro_p > 0.05
                            },
                            "anderson_darling": {
                                "statistic": round(anderson_result.statistic, 3),
                                "critical_values": anderson_result.critical_values.tolist(),
                                "significance_levels": anderson_result.significance_level.tolist()
                            }
                        }
                    except Exception as e:
                        logger.warning(f"Could not perform normality tests for {col}: {str(e)}")
        
        logger.info(f"Analyzed distributions for {len(numeric_columns)} columns")
        return distributions
    
    def _assess_data_quality(self, df: pd.DataFrame, column_analysis: Dict) -> Dict[str, Any]:
        """Enhanced data quality assessment using DataQualityEngine."""
        # Use the enhanced quality engine
        quality_report = self.quality_engine.assess_data_quality(df, column_analysis)
        
        # Add legacy compatibility
        quality_report['completeness'] = {
            'score': quality_report['summary']['quality_score'],
            'missing_cells': df.isnull().sum().sum(),
            'total_cells': len(df) * len(df.columns)
        }
        
        quality_report['consistency'] = {
            'score': quality_report['summary']['quality_score'],
            'mixed_type_columns': len([col for col in df.columns if df[col].dtype == 'object'])
        }
        
        quality_report['accuracy'] = {
            'score': quality_report['summary']['quality_score'],
            'quality_issues': len(quality_report['critical_issues'])
        }
        
        return quality_report
    
    def _analyze_feature_importance(self, df: pd.DataFrame, analysis_columns: List[str]) -> Dict[str, Any]:
        """Analyze feature importance using variance-based method."""
        importance_scores = {}
        numeric_columns = [col for col in analysis_columns if pd.api.types.is_numeric_dtype(df[col])]
        
        for col in numeric_columns:
            if col in df.columns and not df[col].isnull().all():
                # Use variance as a simple importance measure
                variance = df[col].var()
                importance_scores[col] = {
                    "variance": round(variance, 3),
                    "coefficient_of_variation": round(df[col].std() / abs(df[col].mean()), 3) if df[col].mean() != 0 else 0
                }
        
        # Sort by importance
        sorted_importance = sorted(
            importance_scores.items(), 
            key=lambda x: x[1]['variance'], 
            reverse=True
        )
        
        logger.info(f"Analyzed feature importance for {len(numeric_columns)} columns")
        return {
            "importance_scores": dict(sorted_importance),
            "top_features": [col for col, _ in sorted_importance[:5]]
        }
    
    def _generate_analysis_summary(self, df: pd.DataFrame, column_analysis: Dict, 
                                 statistical_insights: Dict, correlation_matrix: pd.DataFrame,
                                 distribution_analysis: Dict, data_quality_report: Dict,
                                 feature_importance: Dict) -> Dict[str, Any]:
        """Generate comprehensive analysis summary."""
        summary = {
            "dataset_overview": {
                "shape": df.shape,
                "column_types": column_analysis['summary'],
                "data_quality_score": data_quality_report['overall_score']
            },
            "key_insights": {
                "numeric_columns_analyzed": len(statistical_insights['central_tendency']),
                "strong_correlations_found": len(correlation_matrix) if not correlation_matrix.empty else 0,
                "data_quality_level": self._get_quality_level(data_quality_report['overall_score']),
                "top_features": feature_importance.get('top_features', [])
            },
            "recommendations": self._generate_recommendations(column_analysis, data_quality_report, statistical_insights)
        }
        
        return summary
    
    def _get_quality_level(self, score: float) -> str:
        """Get quality level based on score."""
        if score >= 90:
            return "Excellent"
        elif score >= 80:
            return "Good"
        elif score >= 70:
            return "Fair"
        else:
            return "Poor"
    
    def _generate_data_driven_insights(self, df: pd.DataFrame, column_analysis: Dict, raw_stats: Optional[dict]) -> Dict[str, Any]:
        """Generate data-driven insights for accurate LLM reporting."""
        insights = {
            'pay_disparity': None,
            'department_analysis': {},
            'tenure_analysis': {},
            'performance_insights': {},
            'data_quality_flags': [],
            'business_recommendations': []
        }
        
        # HR-specific insights
        if 'department' in df.columns and 'salary' in df.columns:
            # Pay disparity analysis
            dept_salaries = df.groupby('department')['salary'].agg(['median', 'mean', 'count']).round(2)
            overall_median = df['salary'].median()
            
            if not dept_salaries.empty:
                dept_salaries['disparity_pct'] = ((dept_salaries['median'] / overall_median - 1) * 100).round(1)
                max_disparity = dept_salaries['disparity_pct'].abs().max()
                
                insights['pay_disparity'] = {
                    'overall_median': overall_median,
                    'department_breakdown': dept_salaries.to_dict('index'),
                    'max_disparity_pct': max_disparity,
                    'high_disparity_depts': dept_salaries[dept_salaries['disparity_pct'].abs() > 20].index.tolist()
                }
        
        # Performance analysis
        if 'performance_score' in df.columns:
            perf_stats = df['performance_score'].describe()
            insights['performance_insights'] = {
                'mean_performance': perf_stats['mean'],
                'performance_range': f"{perf_stats['min']:.1f} - {perf_stats['max']:.1f}",
                'high_performers': len(df[df['performance_score'] >= perf_stats['75%']]),
                'low_performers': len(df[df['performance_score'] <= perf_stats['25%']])
            }
        
        # Age analysis
        if 'age' in df.columns:
            age_stats = df['age'].describe()
            insights['age_analysis'] = {
                'average_age': age_stats['mean'],
                'age_range': f"{age_stats['min']:.0f} - {age_stats['max']:.0f}",
                'young_employees': len(df[df['age'] <= 30]),
                'senior_employees': len(df[df['age'] >= 50])
            }
        
        # Data quality flags
        missing_pct = df.isnull().mean()
        high_missing_cols = missing_pct[missing_pct > 0.1].index.tolist()
        if high_missing_cols:
            insights['data_quality_flags'].append(f"High missing data in: {', '.join(high_missing_cols)}")
        
        # Business recommendations
        if insights['pay_disparity'] and insights['pay_disparity']['max_disparity_pct'] > 20:
            insights['business_recommendations'].append(
                f"Address {insights['pay_disparity']['max_disparity_pct']:.1f}% pay disparity through market benchmarking"
            )
        
        if 'performance_score' in insights['performance_insights']:
            perf_insights = insights['performance_insights']
            if perf_insights['low_performers'] > perf_insights['high_performers']:
                insights['business_recommendations'].append(
                    f"Focus on performance improvement for {perf_insights['low_performers']} low-performing employees"
                )
        
        return insights

    def _generate_recommendations(self, column_analysis: Dict, data_quality_report: Dict, 
                                statistical_insights: Dict) -> List[str]:
        """Generate actionable recommendations."""
        recommendations = []
        
        # Data quality recommendations
        if data_quality_report['overall_score'] < 80:
            recommendations.append("Consider data cleaning to improve quality")
        
        if data_quality_report['completeness']['score'] < 90:
            recommendations.append("Address missing values for better completeness")
        
        # Column-specific recommendations
        if column_analysis['id_columns']:
            recommendations.append(f"Exclude {len(column_analysis['id_columns'])} ID columns from modeling")
        
        if column_analysis['date_columns']:
            recommendations.append(f"Engineer features from {len(column_analysis['date_columns'])} date columns")
        
        if column_analysis['text_columns']:
            recommendations.append(f"Consider text analysis for {len(column_analysis['text_columns'])} text columns")
        
        # Statistical recommendations
        if statistical_insights['outliers']:
            outlier_count = sum(len(outliers['iqr_method']['values']) for outliers in statistical_insights['outliers'].values())
            if outlier_count > 0:
                recommendations.append(f"Handle {outlier_count} outliers detected in numeric columns")
        
        return recommendations

    def _calculate_outlier_percentage(self, data: pd.Series) -> float:
        # Only run on numeric columns, skip booleans
        if not (pd.api.types.is_numeric_dtype(data) and not pd.api.types.is_bool_dtype(data)):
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
