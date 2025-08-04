"""
LLMReportAgent - Generates natural language executive summaries from structured analysis results using a local LLM (Ollama + Mistral) via LangChain.

Industry context:
- Automates the creation of human-like data reports for any dataset.
- 100% local, privacy-preserving, and extensible.
- Uses prompt engineering and LLM orchestration best practices.

Key concepts:
- Prompt engineering: Crafting effective instructions for LLMs.
- LangChain: Framework for LLM-powered workflows.
- Ollama: Local LLM runner (Mistral, Llama, etc.).
- Robust error handling and logging.

Author: DataAgent Team
Version: 1.0.0
"""

import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional
from datetime import datetime
import traceback

# LangChain and Ollama imports (theory explained below)
try:
    from langchain_community.llms import Ollama
    from langchain.chains import LLMChain
    from langchain.prompts import PromptTemplate
except ImportError:
    # If not installed, raise a clear error
    raise ImportError("LangChain and Ollama must be installed. Run 'pip install langchain langchain-community ollama' in your environment.")

from utils.column_analyzer import ColumnAnalyzer
import os

logger = logging.getLogger(__name__)

@dataclass
class LLMReportResult:
    """
    Represents the result of the LLM report generation.
    - summary: The generated executive summary (str)
    - prompt_used: The prompt sent to the LLM (str)
    - llm_response: The raw LLM response (str)
    - execution_time: Time taken for the operation (float)
    - error: Any error message (str, optional)
    """
    summary: str
    prompt_used: str
    llm_response: str
    execution_time: float
    error: Optional[str] = None

class LLMReportAgent:
    """
    Agent for generating natural language summaries from structured analysis results using a local LLM.
    
    Theory:
    - Accepts structured data (analysis, plots, etc.)
    - Crafts a detailed prompt (prompt engineering)
    - Uses LangChain to send the prompt to a local LLM via Ollama
    - Returns the generated summary, with robust error handling
    """
    def __init__(self, llm_model: str = "mistral", temperature: float = 0.1, max_tokens: int = 150):
        """
        Initialize the LLMReportAgent.
        Args:
            llm_model (str): Name of the local LLM to use (e.g., 'mistral', 'llama2')
            temperature (float): LLM creativity (0 = deterministic, 1 = creative)
            max_tokens (int): Max tokens in the generated summary (reduced for performance)
        """
        self.llm_model = llm_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        logger.info(f"LLMReportAgent initialized with model={llm_model}, temperature={temperature}, max_tokens={max_tokens}")

    def generate_report(self, analysis_results: Dict[str, Any], plot_summary: Optional[Dict[str, Any]] = None, extra_context: Optional[str] = None, raw_stats: Optional[dict] = None, categorical_summaries: Optional[dict] = None, dataset_metadata: Optional[dict] = None, data_driven_insights: Optional[dict] = None, feature_engineering_info: Optional[dict] = None) -> LLMReportResult:
        """
        Generate a natural language executive summary from structured analysis results.
        
        Args:
            analysis_results (Dict[str, Any]): Output from AnalyserAgent (and optionally Cleaner/PlotAgent)
            plot_summary (Optional[Dict[str, Any]]): Output from PlotAgent (optional, for richer context)
            extra_context (Optional[str]): Any extra instructions or context for the LLM
            raw_stats (Optional[dict]): Unscaled statistics for numeric columns (from CleanerAgent)
        Returns:
            LLMReportResult: Structured result with summary, prompt, raw response, timing, and error (if any)
        """
        start_time = datetime.now()
        try:
            # --- 1. Enhanced Domain Inference & Prompt Engineering ---
            column_info = analysis_results.get("column_analysis", {})
            columns = []
            if column_info:
                # Collect ALL column types for better domain inference
                for key in ["id_columns", "date_columns", "text_columns", "categorical_columns", "numeric_columns"]:
                    columns.extend(column_info.get(key, []))
            else:
                # Fallback to basic column list
                basic_summary = analysis_results.get("basic_summary", {})
                columns = list(basic_summary.get("columns", []))
            
            # Enhanced domain inference
            analyzer = ColumnAnalyzer()
            domain = analyzer.infer_domain(columns)
            logger.info(f"Inferred domain: {domain} from {len(columns)} columns")
            
            # Load domain-specific prompt template
            prompt_dir = os.path.join(os.path.dirname(__file__), "..", "prompts")
            prompt_path = os.path.join(prompt_dir, f"{domain}.txt")
            if not os.path.exists(prompt_path):
                prompt_path = os.path.join(prompt_dir, "generic.txt")
                logger.info(f"Using generic prompt template (domain-specific not found)")
            
            with open(prompt_path, "r", encoding="utf-8") as f:
                domain_prompt = f.read().strip()
            
            # --- 2. Build Comprehensive Column Context ---
            column_context = []
            
            # Original column names (before encoding)
            if column_info:
                if column_info.get("numeric_columns"):
                    column_context.append(f"📊 Numeric: {', '.join(column_info['numeric_columns'])}")
                if column_info.get("categorical_columns"):
                    column_context.append(f"🏷️ Categorical: {', '.join(column_info['categorical_columns'])}")
                if column_info.get("date_columns"):
                    column_context.append(f"📅 Date: {', '.join(column_info['date_columns'])}")
                if column_info.get("text_columns"):
                    column_context.append(f"📝 Text: {', '.join(column_info['text_columns'])}")
            
            # --- 3. Enhanced Raw Statistics with Actual Values ---
            stats_context = []
            if raw_stats:
                for col, stats in raw_stats.items():
                    mean_val = f"{stats.get('mean', 0):.2f}" if stats.get('mean') is not None else 'N/A'
                    median_val = f"{stats.get('50%', 0):.2f}" if stats.get('50%') is not None else 'N/A'
                    min_val = f"{stats.get('min', 0):.2f}" if stats.get('min') is not None else 'N/A'
                    max_val = f"{stats.get('max', 0):.2f}" if stats.get('max') is not None else 'N/A'
                    std_val = f"{stats.get('std', 0):.2f}" if stats.get('std') is not None else 'N/A'
                    
                    # Format salary values more clearly
                    if 'salary' in col.lower():
                        mean_val = f"${float(mean_val):,.0f}" if mean_val != 'N/A' else 'N/A'
                        median_val = f"${float(median_val):,.0f}" if median_val != 'N/A' else 'N/A'
                        min_val = f"${float(min_val):,.0f}" if min_val != 'N/A' else 'N/A'
                        max_val = f"${float(max_val):,.0f}" if max_val != 'N/A' else 'N/A'
                        stats_context.append(f"💰 {col}: mean={mean_val}, median={median_val}, range=[{min_val}, {max_val}]")
                    else:
                        stats_context.append(f"📊 {col}: mean={mean_val}, median={median_val}, std={std_val}, range=[{min_val}, {max_val}]")
            
            # --- 4. Categorical Summaries ---
            categorical_context = []
            if categorical_summaries:
                for col, summary in categorical_summaries.items():
                    if summary:
                        top_categories = list(summary.items())[:3]  # Top 3 categories
                        cat_str = ", ".join([f"{cat} ({pct}%)" for cat, pct in top_categories])
                        categorical_context.append(f"🏷️ {col}: {cat_str}")
            
            # --- 5. Dataset Metadata ---
            import json
            metadata_context = []
            eda_json = None
            if dataset_metadata:
                metadata = dataset_metadata
                metadata_context.append(f"📋 Dataset: {metadata.get('rows', 0)} rows, {metadata.get('columns', 0)} columns")
                
                # Data types breakdown
                dtypes = metadata.get('dtypes', {})
                if dtypes:
                    dtype_str = ", ".join([f"{dtype}: {count}" for dtype, count in dtypes.items()])
                    metadata_context.append(f"📊 Data types: {dtype_str}")
                
                # Missing data summary
                missing_pct = metadata.get('missing_pct', {})
                if missing_pct:
                    high_missing = {col: pct for col, pct in missing_pct.items() if pct > 0.1}
                    if high_missing:
                        missing_str = ", ".join([f"{col} ({pct*100:.1f}%)" for col, pct in high_missing.items()])
                        metadata_context.append(f"⚠️ High missing data: {missing_str}")
                
                # Advanced EDA as JSON
                eda_dict = {
                    "top_variance_features": metadata.get("top_variance_features", {}),
                    "high_skew_columns": metadata.get("high_skew_columns", {}),
                    "high_kurtosis_columns": metadata.get("high_kurtosis_columns", {}),
                    "kurtosis": metadata.get("kurtosis", {}),
                    "skewness": metadata.get("skewness", {}),
                    "variances": metadata.get("variances", {})
                }
                eda_json = json.dumps(eda_dict, indent=2)
            
            # --- 6. Data-Driven Insights ---
            insights_context = []
            if data_driven_insights:
                insights = data_driven_insights
                
                # Pay disparity insights
                if insights.get('pay_disparity'):
                    pay_data = insights['pay_disparity']
                    insights_context.append(f"💰 Pay disparity: {pay_data.get('max_disparity_pct', 0):.1f}% max difference")
                    if pay_data.get('high_disparity_depts'):
                        insights_context.append(f"⚠️ High disparity departments: {', '.join(pay_data['high_disparity_depts'])}")
                
                # Performance insights
                if insights.get('performance_insights'):
                    perf = insights['performance_insights']
                    insights_context.append(f"📈 Performance: {perf.get('mean_performance', 0):.1f} avg, {perf.get('high_performers', 0)} high performers")
                
                # Age insights
                if insights.get('age_analysis'):
                    age = insights['age_analysis']
                    insights_context.append(f"👥 Age: {age.get('average_age', 0):.0f} avg, {age.get('young_employees', 0)} young, {age.get('senior_employees', 0)} senior")
                
                # Business recommendations
                if insights.get('business_recommendations'):
                    for rec in insights['business_recommendations']:
                        insights_context.append(f"💡 {rec}")
            
            # --- 7. Data Quality & Insights Context ---
            quality_context = []
            quality_report = analysis_results.get("data_quality_report", {})
            if quality_report:
                overall_score = quality_report.get('overall_score', 'N/A')
                quality_level = quality_report.get('summary', {}).get('quality_level', 'Unknown')
                quality_context.append(f"🔍 Data Quality: {overall_score}/100 ({quality_level})")
                
                # Add critical issues
                critical_issues = quality_report.get('critical_issues', [])
                if critical_issues:
                    quality_context.append(f"🚨 Critical Issues: {len(critical_issues)} found")
                    for issue in critical_issues[:3]:  # Top 3 critical issues
                        quality_context.append(f"   • {issue.column}: {issue.message}")
                
                # Add warnings
                warnings = quality_report.get('warnings', [])
                if warnings:
                    quality_context.append(f"⚠️ Warnings: {len(warnings)} found")
                    for warning in warnings[:3]:  # Top 3 warnings
                        quality_context.append(f"   • {warning.column}: {warning.message}")
                
                # Add recommendations
                recommendations = quality_report.get('recommendations', [])
                if recommendations:
                    quality_context.append("💡 Quality Recommendations:")
                    for rec in recommendations[:3]:  # Top 3 recommendations
                        quality_context.append(f"   • {rec}")
                
                # Add top issues summary
                top_issues = quality_report.get('summary', {}).get('top_issues', [])
                if top_issues:
                    quality_context.append(f"📊 Top Issues: {', '.join(top_issues)}")
            
            # --- 8. Feature Engineering Insights ---
            feature_context = []
            if feature_engineering_info:
                logger.info(f"Feature engineering info received: {type(feature_engineering_info)}")
                engineering_summary = feature_engineering_info.get('engineering_summary', {})
                total_features = engineering_summary.get('total_features_created', 0)
                feature_types = engineering_summary.get('feature_types', {})
                top_features = engineering_summary.get('top_features', [])
                
                logger.info(f"Feature engineering summary: {total_features} features, types: {feature_types}")
                
                if total_features > 0:
                    feature_context.append(f"🔧 Feature Engineering: {total_features} features created")
                    
                    # Add feature types breakdown
                    if feature_types:
                        type_breakdown = [f"{count} {feature_type}" for feature_type, count in feature_types.items()]
                        feature_context.append(f"   • Types: {', '.join(type_breakdown)}")
                    
                    # Add top features
                    if top_features:
                        feature_context.append(f"   • Top features: {', '.join(top_features[:5])}")
            else:
                logger.info("🔧 No feature engineering info received")
                feature_context.append("🔧 Feature Engineering: No features created")
            
            # --- 9. Correlation Insights ---
            correlation_context = []
            correlation_matrix = analysis_results.get("correlation_matrix", {})
            strong_correlations = correlation_matrix.get("strong_correlations", [])
            if strong_correlations:
                correlation_context.append(f"🔗 Strong correlations: {len(strong_correlations)} found")
                # Add top 2 correlations
                for corr in strong_correlations[:2]:
                    correlation_context.append(f"   • {corr}")
            
            # --- 10. Build Enhanced Prompt ---
            prompt_sections = [
                domain_prompt,
                "\n" + "="*50,
                "DATASET METADATA:",
                "\n".join(metadata_context) if metadata_context else "No metadata available",
                "\n" + "="*50,
                "ADVANCED EDA (JSON):",
                eda_json if eda_json else "No advanced EDA available",
                "\n" + "="*50,
                "COLUMN ANALYSIS:",
                "\n".join(column_context) if column_context else "No column analysis available",
                "\n" + "="*50,
                "ACTUAL STATISTICS (raw, unscaled):",
                "\n".join(stats_context) if stats_context else "No numeric statistics available",
                "\n" + "="*50,
                "CATEGORICAL BREAKDOWNS:",
                "\n".join(categorical_context) if categorical_context else "No categorical data available",
                "\n" + "="*50,
                "DATA-DRIVEN INSIGHTS:",
                "\n".join(insights_context) if insights_context else "No specific insights available",
                "\n" + "="*50,
                "FEATURE ENGINEERING:",
                "\n".join(feature_context) if feature_context else "No feature engineering performed",
                "\n" + "="*50,
                "QUALITY & CORRELATIONS:",
                "\n".join(quality_context + correlation_context) if quality_context or correlation_context else "No additional insights available",
                "\n" + "="*50,
                "CRITICAL INSTRUCTIONS:",
                "• Reference EXACT numbers from the statistics above",
                "• Use ACTUAL column names from the dataset",
                "• Mention specific department percentages and pay disparities",
                "• Include data-driven recommendations from insights",
                "• ALWAYS mention feature engineering performed and the number of features created",
                "• Highlight the types of features created (binned, statistical, time-series, etc.)",
                "• Be factually accurate - do not invent or guess values",
                "• Keep the summary concise and actionable"
            ]
            
            if extra_context:
                prompt_sections.extend([
                    "\n" + "="*50,
                    "ADDITIONAL CONTEXT:",
                    extra_context
                ])
            
            prompt = "\n".join(prompt_sections)
            
            # --- 11. Prompt Chunking for Large Datasets ---
            max_tokens_per_chunk = 4000  # Conservative limit for Mistral
            estimated_tokens = len(prompt.split()) * 1.3  # Rough token estimation
            
            if estimated_tokens > max_tokens_per_chunk:
                logger.info(f"Large prompt detected ({estimated_tokens:.0f} estimated tokens), chunking...")
                # Priority 1: Domain + Key Stats + Instructions
                priority_sections = [
                    domain_prompt,
                    "\n" + "="*50,
                    "KEY STATISTICS (Top 5):",
                    "\n".join(stats_context[:5]) if stats_context else "No numeric statistics available",
                    "\n" + "="*50,
                    "CRITICAL INSTRUCTIONS:",
                    "• Reference EXACT numbers from the statistics above",
                    "• Use ACTUAL column names from the dataset",
                    "• Be factually accurate - do not invent or guess values",
                    "• Keep the summary concise and actionable"
                ]
                priority_prompt = "\n".join(priority_sections)
                logger.info(f"Using priority prompt ({len(priority_prompt.split())} words)")
                prompt = priority_prompt
            else:
                logger.info(f"Prompt size OK ({estimated_tokens:.0f} estimated tokens)")
            
            # --- 12. Modern LLM Call (Updated for LangChain 0.3+) ---
            try:
                from langchain_ollama import OllamaLLM
                llm = OllamaLLM(
                    model=self.llm_model,
                    temperature=self.temperature
                )
            except ImportError:
                # Fallback to deprecated class if new one not available
                from langchain.llms import Ollama
                llm = Ollama(
                    model=self.llm_model,
                    temperature=self.temperature
                )
            
            prompt_template = PromptTemplate(
                input_variables=["analysis"],
                template="{analysis}"
            )
            
            # Use modern RunnableSequence instead of deprecated LLMChain
            try:
                # Modern approach: prompt | llm
                chain = prompt_template | llm
                llm_response = chain.invoke({"analysis": prompt})
            except Exception:
                # Fallback to deprecated LLMChain if modern approach fails
                from langchain.chains import LLMChain
                chain = LLMChain(llm=llm, prompt=prompt_template)
                llm_response = chain.run({"analysis": prompt})
            
            try:
                logger.info(f"LLM report generated in {(datetime.now() - start_time).total_seconds():.2f}s")
            except Exception as e:
                error_msg = f"LLM report generation failed: {str(e)}"
                logger.error(error_msg)
                logger.error(f"Traceback: {traceback.format_exc()}")
                
                # Provide fallback response for memory errors
                if "out of memory" in str(e).lower() or "cudaMalloc failed" in str(e):
                    llm_response = f"""Executive Summary (Fallback due to memory constraints):

The dataset analysis has been completed successfully with advanced feature engineering. 
Key findings:
- Feature engineering created {feature_engineering_info.get('engineering_summary', {}).get('total_features_created', 0)} new features
- Data quality assessment completed
- Statistical analysis performed
- Visualizations generated

Note: Full LLM summary unavailable due to memory constraints. All data processing completed successfully."""
                    logger.info("✅ Provided fallback LLM response due to memory constraints")
                else:
                    raise e
            
            summary = llm_response.strip()
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            return LLMReportResult(
                summary=summary,
                prompt_used=prompt,
                llm_response=llm_response,
                execution_time=execution_time
            )
            
        except Exception as e:
            error_msg = f"LLM report generation failed: {str(e)}"
            logger.error(error_msg)
            logger.error(f"Traceback: {traceback.format_exc()}")
            execution_time = (datetime.now() - start_time).total_seconds()
            return LLMReportResult(
                summary="",
                prompt_used="",
                llm_response="",
                execution_time=execution_time,
                error=error_msg
            )