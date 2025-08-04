"""
PlotAgent - Enhanced data visualization with intelligent column handling.
Now excludes ID columns and creates more meaningful plots based on column types.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid GUI issues
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, Any, Optional, List, Tuple
import logging
from dataclasses import dataclass
from datetime import datetime
import warnings
import traceback
warnings.filterwarnings('ignore')
import concurrent.futures

# Import our ColumnAnalyzer
from utils.column_analyzer import ColumnAnalyzer

logger = logging.getLogger(__name__)

@dataclass
class PlotResult:
    """Structured result from plotting operations."""
    distribution_plots: Dict[str, Any]
    correlation_plots: Dict[str, Any]
    categorical_plots: Dict[str, Any]
    outlier_plots: Dict[str, Any]
    dashboard: Dict[str, Any]
    plot_summary: Dict[str, Any]
    column_analysis: Dict[str, Any]
    execution_time: float
    error: Optional[str] = None

class PlotAgent:
    """
    Enhanced PlotAgent with intelligent column analysis and meaningful visualizations.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the PlotAgent with configuration."""
        default_config = {
            "plot_style": "seaborn",
            "figure_size": (12, 8),
            "dpi": 100,
            "color_palette": "viridis",
            "max_categories_for_plot": 15,
            "exclude_id_columns": True,
            "include_date_features": True,
            "text_analysis": True,
            "interactive_plots": True,
            "save_plots": False,
            "plot_format": "png"
        }
        
        # Merge custom config with defaults
        if config:
            default_config.update(config)
        
        self.config = default_config
        self.column_analyzer = ColumnAnalyzer()
        
        # Set plotting style
        if self.config["plot_style"] == "seaborn":
            sns.set_style("whitegrid")
            sns.set_palette(self.config["color_palette"])
        
        logger.info("PlotAgent initialized with configuration")
    
    def create_plots(self, file_path: str) -> PlotResult:
        """
        Create comprehensive visualizations with intelligent column-aware processing.
        
        Args:
            file_path (str): Path to the input data file
            
        Returns:
            PlotResult: Structured plotting results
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
                logger.warning("Empty dataset detected - creating basic dashboard only")
                dashboard = self._create_dashboard(df, column_analysis, [])
                return PlotResult(
                    distribution_plots={},
                    correlation_plots={},
                    categorical_plots={},
                    outlier_plots={},
                    dashboard=dashboard,
                    plot_summary={'plot_overview': {'total_plots_created': 1, 'message': 'Empty dataset'}},
                    column_analysis=column_analysis,
                    execution_time=(datetime.now() - start_time).total_seconds()
                )
            
            # Get plotting-ready columns (exclude IDs, include meaningful features)
            plotting_columns = self._get_plotting_columns(df, column_analysis)
            logger.info(f"Plotting-ready columns: {len(plotting_columns)}")
            
            # Safety check for empty plotting columns
            if not plotting_columns:
                logger.warning("No plotting-ready columns found. Creating basic dashboard only.")
                dashboard = self._create_dashboard(df, column_analysis, plotting_columns)
                return PlotResult(
                    distribution_plots={},
                    correlation_plots={},
                    categorical_plots={},
                    outlier_plots={},
                    dashboard=dashboard,
                    plot_summary={"message": "No plotting-ready columns available"},
                    column_analysis=column_analysis,
                    execution_time=(datetime.now() - start_time).total_seconds()
                )
            
            # Create plots pipeline with error handling
            try:
                distribution_plots = self._create_distribution_plots(df, plotting_columns, column_analysis)
            except Exception as e:
                logger.error(f"Distribution plots failed: {str(e)}")
                distribution_plots = {}
            
            try:
                correlation_plots = self._create_correlation_plots(df, plotting_columns)
            except Exception as e:
                logger.error(f"Correlation plots failed: {str(e)}")
                correlation_plots = {}
            
            try:
                categorical_plots = self._create_categorical_plots(df, plotting_columns, column_analysis)
            except Exception as e:
                logger.error(f"Categorical plots failed: {str(e)}")
                categorical_plots = {}
            
            try:
                outlier_plots = self._create_outlier_plots(df, plotting_columns)
            except Exception as e:
                logger.error(f"Outlier plots failed: {str(e)}")
                outlier_plots = {}
            
            try:
                dashboard = self._create_dashboard(df, column_analysis, plotting_columns)
            except Exception as e:
                logger.error(f"Dashboard creation failed: {str(e)}")
                dashboard = {}
            
            # Generate comprehensive plot summary
            plot_summary = self._generate_plot_summary(
                df, column_analysis, plotting_columns, distribution_plots, 
                correlation_plots, categorical_plots, outlier_plots
            )
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            logger.info(f"Plot creation completed in {execution_time:.2f} seconds")
            
            return PlotResult(
                distribution_plots=distribution_plots,
                correlation_plots=correlation_plots,
                categorical_plots=categorical_plots,
                outlier_plots=outlier_plots,
                dashboard=dashboard,
                plot_summary=plot_summary,
                column_analysis=column_analysis,
                execution_time=execution_time
            )
            
        except Exception as e:
            error_msg = f"Plot creation failed: {str(e)}"
            logger.error(error_msg)
            logger.error(f"Traceback: {traceback.format_exc()}")
            execution_time = (datetime.now() - start_time).total_seconds()
            return PlotResult(
                distribution_plots={},
                correlation_plots={},
                categorical_plots={},
                outlier_plots={},
                dashboard={},
                plot_summary={},
                column_analysis={},
                execution_time=execution_time,
                error=error_msg
            )
    
    def _get_plotting_columns(self, df: pd.DataFrame, column_analysis: Dict) -> List[str]:
        """Get columns suitable for plotting."""
        plotting_columns = []
        
        # Include numeric columns
        plotting_columns.extend(column_analysis['numeric_columns'])
        
        # Include categorical columns (for visualization)
        if self.config["max_categories_for_plot"] > 0:
            for col in column_analysis['categorical_columns']:
                if df[col].nunique() <= self.config["max_categories_for_plot"]:
                    plotting_columns.append(col)
        
        # Include date-derived features
        if self.config["include_date_features"]:
            date_features = [col for col in df.columns if any(date_col in col for date_col in column_analysis['date_columns'])]
            plotting_columns.extend(date_features)
        
        # Exclude ID columns
        if self.config["exclude_id_columns"]:
            plotting_columns = [col for col in plotting_columns if col not in column_analysis['id_columns']]
        
        # Exclude text columns from statistical plots
        plotting_columns = [col for col in plotting_columns if col not in column_analysis['text_columns']]
        
        logger.info(f"Selected {len(plotting_columns)} columns for plotting")
        return plotting_columns
    
    def _create_distribution_plots(self, df: pd.DataFrame, plotting_columns: List[str], column_analysis: Dict) -> Dict[str, Any]:
        """Create distribution plots for numeric columns in parallel."""
        plots = {}
        numeric_columns = [col for col in plotting_columns if pd.api.types.is_numeric_dtype(df[col])]
        if not numeric_columns:
            logger.info("No numeric columns available for distribution plots")
            return plots
        def plot_hist(col):
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.histplot(data=df, x=col, kde=True, ax=ax)
            ax.set_title(f'Distribution of {col}')
            ax.set_xlabel(col)
            ax.set_ylabel('Frequency')
            mean_val = df[col].mean()
            std_val = df[col].std()
            ax.text(0.02, 0.98, f'Mean: {mean_val:.2f}\nStd: {std_val:.2f}', transform=ax.transAxes, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            plt.tight_layout()
            return (col, fig)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            results = list(executor.map(plot_hist, numeric_columns))
        for col, fig in results:
            plots[f"distribution_hist_{col}"] = fig
        # Interactive plots (sequential, as before)
        if self.config["interactive_plots"]:
            for col in numeric_columns[:5]:
                fig = px.histogram(df, x=col, nbins=30, title=f'Distribution of {col}')
                fig.update_layout(showlegend=False)
                plots[f"interactive_dist_{col}"] = fig
        logger.info(f"Created distribution plots for {len(numeric_columns)} columns (parallel)")
        return plots
    
    def _create_correlation_plots(self, df: pd.DataFrame, plotting_columns: List[str]) -> Dict[str, Any]:
        """Create correlation plots."""
        plots = {}
        numeric_columns = [col for col in plotting_columns if pd.api.types.is_numeric_dtype(df[col])]
        
        if len(numeric_columns) < 2:
            logger.info("Not enough numeric columns for correlation plots")
            return plots
        
        # Correlation matrix heatmap
        correlation_matrix = df[numeric_columns].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, ax=ax)
        ax.set_title('Correlation Matrix')
        plots["correlation_heatmap"] = fig
        
        # Scatter plot matrix for top correlations
        if len(numeric_columns) <= 6:  # Limit for readability
            fig = px.scatter_matrix(df, dimensions=numeric_columns, title='Scatter Plot Matrix')
            plots["scatter_matrix"] = fig
        
        # Pair plots for top 4 numeric columns
        if len(numeric_columns) >= 2:
            top_numeric = numeric_columns[:4]
            fig = sns.pairplot(df[top_numeric], diag_kind='kde')
            plots["pair_plot"] = fig
        
        logger.info(f"Created correlation plots for {len(numeric_columns)} columns")
        return plots
    
    def _create_categorical_plots(self, df: pd.DataFrame, plotting_columns: List[str], column_analysis: Dict) -> Dict[str, Any]:
        """Create categorical plots in parallel."""
        plots = {}
        categorical_columns = [col for col in plotting_columns if pd.api.types.is_categorical_dtype(df[col]) or df[col].dtype == 'object']
        if not categorical_columns:
            logger.info("No categorical columns available for categorical plots")
            return plots
        def plot_cat(col):
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.countplot(data=df, x=col, ax=ax)
            ax.set_title(f'Category Counts: {col}')
            ax.set_xlabel(col)
            ax.set_ylabel('Count')
            plt.tight_layout()
            return (col, fig)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            results = list(executor.map(plot_cat, categorical_columns))
        for col, fig in results:
            plots[f"categorical_{col}"] = fig
        logger.info(f"Created categorical plots for {len(categorical_columns)} columns (parallel)")
        return plots
    
    def _create_outlier_plots(self, df: pd.DataFrame, plotting_columns: List[str]) -> Dict[str, Any]:
        """Create outlier plots for numeric columns in parallel."""
        plots = {}
        numeric_columns = [col for col in plotting_columns if pd.api.types.is_numeric_dtype(df[col])]
        if not numeric_columns:
            logger.info("No numeric columns available for outlier plots")
            return plots
        def plot_outlier(col):
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.boxplot(data=df, x=col, ax=ax)
            ax.set_title(f'Outlier Detection: {col}')
            ax.set_xlabel(col)
            plt.tight_layout()
            return (col, fig)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            results = list(executor.map(plot_outlier, numeric_columns))
        for col, fig in results:
            plots[f"outlier_{col}"] = fig
        logger.info(f"Created outlier plots for {len(numeric_columns)} columns (parallel)")
        return plots
    
    def _create_dashboard(self, df: pd.DataFrame, column_analysis: Dict, 
                         plotting_columns: List[str]) -> Dict[str, Any]:
        """Create a comprehensive dashboard."""
        dashboard = {}
        
        # Data overview dashboard
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Data Types', 'Missing Values', 'Column Categories', 'Data Quality'),
            specs=[[{"type": "pie"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "indicator"}]]
        )
        
        # Data types pie chart
        data_types = df.dtypes.value_counts()
        fig.add_trace(
            go.Pie(labels=[str(dt) for dt in data_types.index], values=data_types.values, name="Data Types"),
            row=1, col=1
        )
        
        # Missing values bar chart
        missing_counts = df.isnull().sum()
        missing_counts = missing_counts[missing_counts > 0]
        if len(missing_counts) > 0:
            fig.add_trace(
                go.Bar(x=missing_counts.index, y=missing_counts.values, name="Missing Values"),
                row=1, col=2
            )
        
        # Column categories bar chart
        category_counts = {
            'ID': len(column_analysis['id_columns']),
            'Date': len(column_analysis['date_columns']),
            'Text': len(column_analysis['text_columns']),
            'Categorical': len(column_analysis['categorical_columns']),
            'Numeric': len(column_analysis['numeric_columns']),
            'Boolean': len(column_analysis['boolean_columns'])
        }
        fig.add_trace(
            go.Bar(x=list(category_counts.keys()), y=list(category_counts.values()), name="Column Types"),
            row=2, col=1
        )
        
        # Data quality indicator
        total_cells = len(df) * len(df.columns)
        missing_cells = df.isnull().sum().sum()
        quality_score = ((total_cells - missing_cells) / total_cells) * 100
        
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=quality_score,
                title={'text': "Data Quality Score"},
                gauge={'axis': {'range': [None, 100]},
                       'bar': {'color': "darkblue"},
                       'steps': [{'range': [0, 50], 'color': "lightgray"},
                                {'range': [50, 80], 'color': "yellow"},
                                {'range': [80, 100], 'color': "green"}]},
            ),
            row=2, col=2
        )
        
        fig.update_layout(height=600, title_text="Data Overview Dashboard")
        dashboard["overview_dashboard"] = fig
        
        # Statistical summary dashboard
        if len(plotting_columns) > 0:
            numeric_columns = [col for col in plotting_columns if pd.api.types.is_numeric_dtype(df[col])]
            
            if len(numeric_columns) > 0:
                # Create statistical summary
                stats_df = df[numeric_columns].describe()
                
                fig = go.Figure(data=[go.Table(
                    header=dict(values=['Statistic'] + list(stats_df.columns),
                              fill_color='paleturquoise', align='left'),
                    cells=dict(values=[stats_df.index] + [stats_df[col] for col in stats_df.columns],
                             fill_color='lavender', align='left'))
                ])
                fig.update_layout(title="Statistical Summary")
                dashboard["statistical_summary"] = fig
        
        logger.info("Created comprehensive dashboard")
        return dashboard
    
    def _generate_plot_summary(self, df: pd.DataFrame, column_analysis: Dict, 
                              plotting_columns: List[str], distribution_plots: Dict,
                              correlation_plots: Dict, categorical_plots: Dict,
                              outlier_plots: Dict) -> Dict[str, Any]:
        """Generate comprehensive plot summary."""
        summary = {
            "plot_overview": {
                "total_plots_created": len(distribution_plots) + len(correlation_plots) + 
                                      len(categorical_plots) + len(outlier_plots),
                "columns_plotted": len(plotting_columns),
                "numeric_columns": len([col for col in plotting_columns if pd.api.types.is_numeric_dtype(df[col])]),
                "categorical_columns": len([col for col in plotting_columns if col in column_analysis['categorical_columns']])
            },
            "plot_types": {
                "distribution_plots": len(distribution_plots),
                "correlation_plots": len(correlation_plots),
                "categorical_plots": len(categorical_plots),
                "outlier_plots": len(outlier_plots)
            },
            "visualization_insights": self._generate_visualization_insights(df, column_analysis, plotting_columns)
        }
        
        return summary
    
    def _generate_visualization_insights(self, df: pd.DataFrame, column_analysis: Dict, 
                                       plotting_columns: List[str]) -> List[str]:
        """Generate insights from visualizations."""
        insights = []
        
        # Data type insights
        if column_analysis['id_columns']:
            insights.append(f"Excluded {len(column_analysis['id_columns'])} ID columns from visualizations")
        
        if column_analysis['date_columns']:
            insights.append(f"Included {len(column_analysis['date_columns'])} date columns for feature engineering")
        
        if column_analysis['text_columns']:
            insights.append(f"Preserved {len(column_analysis['text_columns'])} text columns for LLM analysis")
        
        # Numeric column insights
        numeric_columns = [col for col in plotting_columns if pd.api.types.is_numeric_dtype(df[col])]
        if numeric_columns:
            insights.append(f"Created distribution and outlier plots for {len(numeric_columns)} numeric columns")
            
            # Check for skewed distributions
            for col in numeric_columns:
                skewness = df[col].skew()
                if abs(skewness) > 1:
                    insights.append(f"Column '{col}' shows {'right' if skewness > 0 else 'left'} skewness")
        
        # Categorical column insights
        categorical_columns = [col for col in plotting_columns if col in column_analysis['categorical_columns']]
        if categorical_columns:
            insights.append(f"Created categorical plots for {len(categorical_columns)} categorical columns")
            
            # Check for imbalanced categories
            for col in categorical_columns:
                value_counts = df[col].value_counts()
                if len(value_counts) > 1:
                    max_ratio = value_counts.iloc[0] / value_counts.iloc[-1]
                    if max_ratio > 10:
                        insights.append(f"Column '{col}' shows imbalanced categories")
        
        return insights
