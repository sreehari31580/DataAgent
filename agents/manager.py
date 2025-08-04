"""
ManagerAgent - Orchestrates the DataAgent workflow.

This module implements the main orchestrator that coordinates all data processing agents.
It follows the Command Pattern and provides a robust, production-ready workflow management system.

Author: DataAgent Team
Version: 1.0.0
"""

import logging
import traceback
from typing import Dict, Any, Optional, List
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
import pandas as pd

# Configure logging for production
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('dataagent.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


@dataclass
class WorkflowResult:
    """
    Represents the result of a complete data processing workflow.
    
    Attributes:
        success (bool): Whether the workflow completed successfully
        cleaned_data_path (Optional[str]): Path to the cleaned data file
        analysis_results (Dict[str, Any]): Results from data analysis
        plot_paths (List[str]): Paths to generated visualization files
        report_path (Optional[str]): Path to the generated report
        error_message (Optional[str]): Error message if workflow failed
        execution_time (float): Total execution time in seconds
        workflow_results (Optional[Dict[str, Any]]): Full workflow results for UI display
    """
    success: bool
    cleaned_data_path: Optional[str] = None
    analysis_results: Dict[str, Any] = None
    plot_paths: List[str] = None
    report_path: Optional[str] = None
    error_message: Optional[str] = None
    execution_time: float = 0.0
    workflow_results: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.analysis_results is None:
            self.analysis_results = {}
        if self.plot_paths is None:
            self.plot_paths = []
        if self.workflow_results is None:
            self.workflow_results = {}


class ManagerAgent:
    """
    Main orchestrator for the DataAgent workflow.
    
    This class coordinates the execution of all data processing agents:
    - CleanerAgent: Data cleaning and preprocessing
    - AnalyserAgent: Data analysis and statistics
    - PlotAgent: Visualization generation
    - LLMReportAgent: Natural language report generation
    
    The ManagerAgent follows the Command Pattern and provides robust
    error handling, logging, and workflow management.
    """
    
    def __init__(self, output_dir: str = "outputs"):
        """
        Initialize the ManagerAgent.
        
        Args:
            output_dir (str): Directory to store all output files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize agent references (will be set later)
        self.cleaner_agent = None
        self.analyser_agent = None
        self.plot_agent = None
        self.llm_report_agent = None
        
        logger.info(f"ManagerAgent initialized with output directory: {self.output_dir}")
    
    def set_agents(self, cleaner_agent, analyser_agent, plot_agent, llm_report_agent):
        """
        Set the agent instances for workflow coordination.
        
        Args:
            cleaner_agent: Instance of CleanerAgent
            analyser_agent: Instance of AnalyserAgent
            plot_agent: Instance of PlotAgent
            llm_report_agent: Instance of LLMReportAgent
        """
        self.cleaner_agent = cleaner_agent
        self.analyser_agent = analyser_agent
        self.plot_agent = plot_agent
        self.llm_report_agent = llm_report_agent
        
        logger.info("All agents have been registered with ManagerAgent")
    
    def validate_input_file(self, file_path: str) -> bool:
        """
        Validate the input file before processing.
        
        Args:
            file_path (str): Path to the input file
            
        Returns:
            bool: True if file is valid, False otherwise
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is not supported
        """
        try:
            path = Path(file_path)
            
            if not path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            
            # Check file size (prevent processing extremely large files)
            file_size_mb = path.stat().st_size / (1024 * 1024)
            if file_size_mb > 100:  # 100MB limit
                raise ValueError(f"File too large: {file_size_mb:.2f}MB (max 100MB)")
            
            # Check file extension
            supported_extensions = {'.csv', '.xlsx', '.xls'}
            if path.suffix.lower() not in supported_extensions:
                raise ValueError(f"Unsupported file format: {path.suffix}")
            
            logger.info(f"Input file validated: {file_path} ({file_size_mb:.2f}MB)")
            return True
            
        except Exception as e:
            logger.error(f"File validation failed: {str(e)}")
            raise
    
    def execute_workflow(self, input_file_path: str) -> WorkflowResult:
        """
        Execute the complete data processing workflow.
        
        This method orchestrates the entire data processing pipeline:
        1. Validate input file
        2. Clean and preprocess data
        3. Analyze data structure and statistics
        4. Generate visualizations
        5. Create natural language report
        
        Args:
            input_file_path (str): Path to the input data file
            
        Returns:
            WorkflowResult: Complete workflow results including all outputs
        """
        start_time = datetime.now()
        result = WorkflowResult(success=False)
        
        try:
            logger.info(f"Starting workflow for file: {input_file_path}")
            
            # Step 1: Validate input file
            self.validate_input_file(input_file_path)
            
            # Step 2: Clean and preprocess data
            logger.info("Step 2: Executing data cleaning...")
            cleaned_data = self.cleaner_agent.clean_data(input_file_path)
            cleaned_data_path = self._save_cleaned_data(cleaned_data)
            result.cleaned_data_path = str(cleaned_data_path)
            
            # Step 3: Analyze data
            logger.info("Step 3: Executing data analysis...")
            analysis_results = self.analyser_agent.analyze_data(cleaned_data)
            result.analysis_results = analysis_results
            
            # Step 4: Generate visualizations
            logger.info("Step 4: Generating visualizations...")
            plot_paths = self.plot_agent.generate_plots(cleaned_data, analysis_results)
            result.plot_paths = plot_paths
            
            # Step 5: Generate natural language report
            logger.info("Step 5: Generating natural language report...")
            report_path = self.llm_report_agent.generate_report(
                cleaned_data, analysis_results, plot_paths
            )
            result.report_path = report_path
            
            # Workflow completed successfully
            result.success = True
            execution_time = (datetime.now() - start_time).total_seconds()
            result.execution_time = execution_time
            
            logger.info(f"Workflow completed successfully in {execution_time:.2f} seconds")
            
        except Exception as e:
            error_msg = f"Workflow failed: {str(e)}"
            logger.error(error_msg)
            logger.error(f"Traceback: {traceback.format_exc()}")
            
            result.success = False
            result.error_message = error_msg
            result.execution_time = (datetime.now() - start_time).total_seconds()
        
        return result
    
    def _save_cleaned_data(self, cleaned_data: pd.DataFrame) -> Path:
        """
        Save the cleaned data to the output directory.
        
        Args:
            cleaned_data (pd.DataFrame): The cleaned dataset
            
        Returns:
            Path: Path to the saved cleaned data file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = self.output_dir / f"cleaned_data_{timestamp}.csv"
        
        try:
            cleaned_data.to_csv(output_path, index=False)
            logger.info(f"Cleaned data saved to: {output_path}")
            return output_path
        except Exception as e:
            logger.error(f"Failed to save cleaned data: {str(e)}")
            raise
    
    def get_workflow_status(self) -> Dict[str, Any]:
        """
        Get the current status of the workflow and system.
        
        Returns:
            Dict[str, Any]: Status information including agent availability
        """
        status = {
            "manager_agent": "active",
            "agents_configured": {
                "cleaner_agent": self.cleaner_agent is not None,
                "analyser_agent": self.analyser_agent is not None,
                "plot_agent": self.plot_agent is not None,
                "llm_report_agent": self.llm_report_agent is not None
            },
            "output_directory": str(self.output_dir),
            "timestamp": datetime.now().isoformat()
        }
        
        return status

    def orchestrate_workflow(self, file_path: str, extra_context: str = None, sample_size: Optional[int] = None) -> dict:
        """
        Unified workflow: Clean, analyze, visualize, and summarize a dataset.
        This is the industry-standard orchestration pattern for modular AI pipelines.

        Args:
            file_path (str): Path to the input data file
            extra_context (str): Optional extra instructions for the LLMReportAgent
        Returns:
            dict: Structured results from all agents (cleaned data, analysis, plots, summary, errors)
        """
        results = {
            "cleaning": None,
            "analysis": None,
            "plots": None,
            "llm_report": None,
            "errors": []
        }
        try:
            # --- 1. Data Cleaning ---
            # CleanerAgent handles missing values, outliers, encoding, etc.
            from agents.cleaner import CleanerAgent
            cleaner = CleanerAgent()
            cleaning_result = cleaner.clean_data(file_path, sample_size=sample_size)
            results["cleaning"] = cleaning_result
            cleaned_file = self._save_cleaned_data(cleaning_result.cleaned_data)
        except Exception as e:
            results["errors"].append(f"Cleaning error: {str(e)}")
            return results  # Stop if cleaning fails

        try:
            # --- 2. Data Analysis ---
            # AnalyserAgent computes stats, correlations, quality, etc.
            from agents.analyser import AnalyserAgent
            analyser = AnalyserAgent()
            analysis_result = analyser.analyze_data(
                file_path=cleaned_file, 
                raw_stats=cleaning_result.raw_stats,
                original_data=cleaning_result.original_data  # Pass original data for insights
            )
            results["analysis"] = analysis_result
        except Exception as e:
            results["errors"].append(f"Analysis error: {str(e)}")
            return results  # Stop if analysis fails

        try:
            # --- 3. Visualization ---
            # PlotAgent generates all plots and dashboards
            from agents.plotter import PlotAgent
            plotter = PlotAgent()
            plot_result = plotter.create_plots(cleaned_file)
            results["plots"] = plot_result
        except Exception as e:
            results["errors"].append(f"Plotting error: {str(e)}")
            # Continue: LLM can still summarize analysis even if plots fail

        try:
            # --- 4. LLM Reporting ---
            # LLMReportAgent generates a natural language summary
            from agents.llm_reporter import LLMReportAgent
            llm_agent = LLMReportAgent()
            llm_report = llm_agent.generate_report(
                analysis_results=analysis_result.__dict__,  # Pass entire analysis result
                plot_summary=plot_result.plot_summary if results["plots"] else None,
                extra_context=extra_context,
                raw_stats=cleaning_result.raw_stats,  # Pass raw_stats from cleaner
                categorical_summaries=cleaning_result.categorical_summaries,  # Pass categorical summaries
                dataset_metadata=analysis_result.dataset_metadata,  # Pass advanced EDA/metadata from analysis
                data_driven_insights=analysis_result.data_driven_insights,  # Pass data-driven insights
                feature_engineering_info=cleaning_result.feature_engineering_info  # Pass feature engineering info
            )
            results["llm_report"] = llm_report
        except Exception as e:
            results["errors"].append(f"LLM reporting error: {str(e)}")

        return results
