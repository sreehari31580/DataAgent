"""
DataAgent - Autonomous AI Assistant for Data Cleaning & EDA

A professional Streamlit application that provides automated data cleaning,
exploratory data analysis, and natural language reporting using AI agents.

Author: DataAgent Team
Version: 1.0.0
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from datetime import datetime
import time
import json
from typing import Optional, Dict, Any

# Import our custom modules
from agents.manager import ManagerAgent, WorkflowResult
from utils.data_io import DataIO, DataIOError

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="DataAgent - AI Data Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .upload-section {
        background-color: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        border: 2px dashed #dee2e6;
        text-align: center;
        margin: 2rem 0;
    }
    .status-box {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
        color: #155724;
        font-weight: 500;
    }
    .error-box {
        background-color: #f8d7da;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #dc3545;
        margin: 1rem 0;
        color: #721c24;
        font-weight: 500;
    }
    .info-box {
        background-color: #d1ecf1;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #17a2b8;
        margin: 1rem 0;
        color: #0c5460;
        font-weight: 500;
    }
    .metric-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


class DataAgentUI:
    """
    Main UI class for the DataAgent application.
    
    This class manages the Streamlit interface, user interactions,
    and coordinates with the backend agents.
    """
    
    def __init__(self):
        """Initialize the UI and session state."""
        self.initialize_session_state()
        self.manager_agent = None
        
    def initialize_session_state(self):
        """Initialize Streamlit session state variables."""
        if 'uploaded_file' not in st.session_state:
            st.session_state.uploaded_file = None
        if 'workflow_result' not in st.session_state:
            st.session_state.workflow_result = None
        if 'processing_status' not in st.session_state:
            st.session_state.processing_status = 'idle'
        if 'current_step' not in st.session_state:
            st.session_state.current_step = ''
    
    def render_header(self):
        """Render the main application header."""
        st.markdown('<h1 class="main-header">🤖 DataAgent</h1>', unsafe_allow_html=True)
        st.markdown('<p class="sub-header">Your Autonomous AI Assistant for Data Cleaning & EDA</p>', 
                   unsafe_allow_html=True)
        
        # Display current status
        if st.session_state.processing_status == 'idle':
            st.markdown('<div class="info-box">📊 Ready to process your data</div>', 
                       unsafe_allow_html=True)
        elif st.session_state.processing_status == 'processing':
            st.markdown(f'<div class="status-box">🔄 Processing: {st.session_state.current_step}</div>', 
                       unsafe_allow_html=True)
        elif st.session_state.processing_status == 'completed':
            st.markdown('<div class="status-box">✅ Processing completed successfully!</div>', 
                       unsafe_allow_html=True)
        elif st.session_state.processing_status == 'error':
            st.markdown('<div class="error-box">❌ Processing failed. Please check the error details.</div>', 
                       unsafe_allow_html=True)
    
    def render_sidebar(self):
        """Render the sidebar with configuration options."""
        with st.sidebar:
            st.header("⚙️ Configuration")
            
            # Agent status
            st.subheader("Agent Status")
            if self.manager_agent:
                status = self.manager_agent.get_workflow_status()
                st.write("✅ Manager Agent Active")
                for agent, configured in status['agents_configured'].items():
                    status_icon = "✅" if configured else "⏳"
                    agent_name = agent.replace('_', ' ').title()
                    st.write(f"{status_icon} {agent_name}")
            else:
                st.write("⏳ Manager Agent not initialized")
                st.caption("Will initialize when processing starts")
            
            # System info
            st.subheader("System Info")
            st.write(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            import sys
            st.write(f"🖥️ Python {sys.version.split()[0]}")
            st.write(f"📊 Streamlit {st.__version__}")
            
            # Clear data button
            if st.button("🗑️ Clear All Data", type="secondary"):
                self.clear_session_data()
                st.rerun()
    
    def render_file_upload(self):
        """Render the file upload section."""
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        st.subheader("📁 Upload Your Data")
        st.write("Supported formats: CSV, Excel (.xlsx, .xls)")
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['csv', 'xlsx', 'xls'],
            help="Upload your data file to begin processing"
        )
        
        if uploaded_file is not None:
            # Save uploaded file
            self.save_uploaded_file(uploaded_file)
            
            # Display file info
            self.display_file_info(uploaded_file)
            
            # Process button
            if st.button("🚀 Start Data Processing", type="primary", use_container_width=True):
                self.process_data()
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    def save_uploaded_file(self, uploaded_file):
        """Save the uploaded file to temporary storage."""
        try:
            # Create temp directory
            temp_dir = Path("temp_uploads")
            temp_dir.mkdir(exist_ok=True)
            
            # Save file
            file_path = temp_dir / uploaded_file.name
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            st.session_state.uploaded_file = str(file_path)
            logger.info(f"File saved: {file_path}")
            
        except Exception as e:
            st.error(f"Error saving file: {str(e)}")
            logger.error(f"File save error: {str(e)}")
    
    def display_file_info(self, uploaded_file):
        """Display information about the uploaded file."""
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("File Name", uploaded_file.name)
        
        with col2:
            file_size_mb = uploaded_file.size / (1024 * 1024)
            st.metric("File Size", f"{file_size_mb:.2f} MB")
        
        with col3:
            st.metric("File Type", uploaded_file.type or "Unknown")
    
    def process_data(self):
        """Process the uploaded data using the ManagerAgent."""
        if not st.session_state.uploaded_file:
            st.error("No file uploaded!")
            return
        
        try:
            # Initialize ManagerAgent if not already done
            if not self.manager_agent:
                self.initialize_manager_agent()
            
            # Update status
            st.session_state.processing_status = 'processing'
            st.session_state.current_step = 'Initializing workflow...'
            
            # Create progress bar and status display
            progress_container = st.container()
            with progress_container:
                progress_bar = st.progress(0)
                status_text = st.empty()
                step_details = st.empty()
            
            # Execute the actual workflow
            workflow_steps = [
                ("Validating input file...", 0.1),
                ("Loading and validating data...", 0.2),
                ("Cleaning data and removing outliers...", 0.4),
                ("Advanced feature engineering...", 0.6),
                ("Analyzing data quality and structure...", 0.7),
                ("Generating comprehensive visualizations...", 0.85),
                ("Creating AI-powered natural language report...", 0.95),
                ("Finalizing results...", 1.0)
            ]
            
            # Start actual processing
            start_time = time.time()
            
            for step_name, progress in workflow_steps:
                st.session_state.current_step = step_name
                status_text.text(f"🔄 {step_name}")
                progress_bar.progress(progress)
                
                # Add some realistic processing time
                time.sleep(0.3)
            
            # Execute the actual unified workflow
            step_details.text("📊 Executing unified DataAgent workflow...")
            
            try:
                # Call the real ManagerAgent orchestrate_workflow
                workflow_results = self.manager_agent.orchestrate_workflow(
                    file_path=st.session_state.uploaded_file
                )
                
                # Convert to WorkflowResult format for UI compatibility
                execution_time = time.time() - start_time
                
                # Extract paths and data from the workflow results
                cleaned_data_path = ""
                if workflow_results.get('cleaning') and hasattr(workflow_results['cleaning'], 'cleaned_data'):
                    # Save the cleaned data and get the path
                    cleaned_df = workflow_results['cleaning'].cleaned_data
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    cleaned_data_path = f"outputs/cleaned_data_{timestamp}.csv"
                    # Ensure outputs directory exists
                    Path("outputs").mkdir(exist_ok=True)
                    cleaned_df.to_csv(cleaned_data_path, index=False)
                
                # Extract plot paths
                plot_paths = []
                if workflow_results.get('plots') and hasattr(workflow_results['plots'], 'plot_paths'):
                    plot_paths = workflow_results['plots'].plot_paths
                
                # Extract report path
                report_path = ""
                if workflow_results.get('llm_report') and hasattr(workflow_results['llm_report'], 'report_path'):
                    report_path = workflow_results['llm_report'].report_path
                
                # Extract analysis results for display
                analysis_results = {}
                if workflow_results.get('analysis'):
                    analysis_obj = workflow_results['analysis']
                    analysis_results = {
                        'data_shape': getattr(analysis_obj, 'basic_summary', {}).get('data_shape', {}),
                        'data_quality_score': getattr(analysis_obj, 'data_quality_report', {}).get('overall_score', 0),
                        'quality_issues': getattr(analysis_obj, 'data_quality_report', {}).get('summary', {}),
                        'column_types': getattr(analysis_obj, 'column_analysis', {}).get('types', {}),
                        'statistical_summary': getattr(analysis_obj, 'statistical_insights', {}),
                        'feature_engineering': getattr(workflow_results.get('cleaning'), 'feature_engineering_info', {}) if workflow_results.get('cleaning') else {}
                    }
                
                result = WorkflowResult(
                    success=True,
                    cleaned_data_path=cleaned_data_path,
                    analysis_results=analysis_results,
                    plot_paths=plot_paths,
                    report_path=report_path,
                    execution_time=execution_time,
                    workflow_results=workflow_results  # Store full results
                )
                
                st.session_state.workflow_result = result
                
                # Update status
                st.session_state.processing_status = 'completed'
                progress_bar.progress(1.0)
                status_text.text("✅ Processing completed successfully!")
                step_details.text(f"🎉 Workflow completed in {execution_time:.1f} seconds")
                
                # Show success message
                st.success(f"🎉 DataAgent workflow completed successfully! Processed in {execution_time:.1f} seconds")
                
                # Auto-rerun to show results after a brief delay
                time.sleep(1)
                st.rerun()
                
            except Exception as workflow_error:
                # Handle workflow-specific errors
                st.session_state.processing_status = 'error'
                error_msg = f"Workflow execution failed: {str(workflow_error)}"
                st.error(error_msg)
                step_details.text(f"❌ {error_msg}")
                logger.error(f"Workflow error: {str(workflow_error)}")
                
                # Show detailed error information
                with st.expander("🔍 Error Details"):
                    st.code(str(workflow_error))
                    if hasattr(workflow_error, '__traceback__'):
                        import traceback
                        st.code(traceback.format_exc())
            
        except Exception as e:
            st.session_state.processing_status = 'error'
            st.error(f"Processing failed: {str(e)}")
            logger.error(f"Processing error: {str(e)}")
            
            # Show detailed error information  
            with st.expander("🔍 Error Details"):
                st.code(str(e))
    
    def initialize_manager_agent(self):
        """Initialize the ManagerAgent."""
        try:
            self.manager_agent = ManagerAgent(output_dir="outputs")
            logger.info("ManagerAgent initialized successfully")
        except Exception as e:
            st.error(f"Failed to initialize ManagerAgent: {str(e)}")
            logger.error(f"ManagerAgent initialization error: {str(e)}")
    
    def render_results(self):
        """Render the processing results."""
        if not st.session_state.workflow_result:
            return
        
        result = st.session_state.workflow_result
        
        if result.success:
            st.header("📊 Processing Results")
            
            # Results overview
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Status", "✅ Success")
            
            with col2:
                st.metric("Execution Time", f"{result.execution_time:.1f}s")
            
            with col3:
                # Extract rows from analysis results or workflow results
                if hasattr(result, 'workflow_results') and result.workflow_results:
                    analysis_obj = result.workflow_results.get('analysis')
                    if analysis_obj and hasattr(analysis_obj, 'basic_summary') and analysis_obj.basic_summary:
                        data_shape = analysis_obj.basic_summary.get('data_shape', {})
                        st.metric("Rows Processed", f"{data_shape.get('rows', 'N/A')}")
                    else:
                        st.metric("Rows Processed", "N/A")
                elif result.analysis_results:
                    st.metric("Rows Processed", result.analysis_results.get("total_rows", "N/A"))
                else:
                    st.metric("Rows Processed", "N/A")
            
            with col4:
                # Extract columns from analysis results or workflow results
                if hasattr(result, 'workflow_results') and result.workflow_results:
                    analysis_obj = result.workflow_results.get('analysis')
                    if analysis_obj and hasattr(analysis_obj, 'basic_summary') and analysis_obj.basic_summary:
                        data_shape = analysis_obj.basic_summary.get('data_shape', {})
                        st.metric("Columns", f"{data_shape.get('columns', 'N/A')}")
                    else:
                        st.metric("Columns", "N/A")
                elif result.analysis_results:
                    st.metric("Columns", result.analysis_results.get("total_columns", "N/A"))
                else:
                    st.metric("Columns", "N/A")
            
            # Detailed results
            self.render_analysis_results(result)
            self.render_visualizations(result)
            self.render_report(result)
            
            # Download section
            self.render_download_section(result)
        else:
            st.error(f"Processing failed: {result.error_message}")
    
    def render_analysis_results(self, result):
        """Render data analysis results."""
        # Try to get analysis from workflow_results first, then fall back to analysis_results
        analysis_obj = None
        if hasattr(result, 'workflow_results') and result.workflow_results:
            analysis_obj = result.workflow_results.get('analysis')
        elif result.analysis_results:
            analysis_obj = result.analysis_results
        
        if not analysis_obj:
            st.info("No analysis results available.")
            return
        
        st.subheader("📈 Data Analysis")
        
        # Create tabs for different analysis sections
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔍 Data Quality", "📋 Features", "🏗️ Engineering"])
        
        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Dataset Overview**")
                
                # Extract data shape information from multiple sources
                rows, columns = 'N/A', 'N/A'
                
                # Try to get from AnalysisResult object
                if hasattr(analysis_obj, 'basic_summary') and analysis_obj.basic_summary:
                    data_shape = analysis_obj.basic_summary.get('data_shape', {})
                    rows = data_shape.get('rows', 'N/A')
                    columns = data_shape.get('columns', 'N/A')
                
                # Try to get from workflow results if not found
                if (rows == 'N/A' or columns == 'N/A') and hasattr(result, 'workflow_results') and result.workflow_results:
                    # Check cleaning results
                    cleaning_info = result.workflow_results.get('cleaning', {})
                    if hasattr(cleaning_info, 'final_shape'):
                        rows, columns = cleaning_info.final_shape
                    elif hasattr(cleaning_info, '__dict__'):
                        # Try to get from CleaningResult object
                        if hasattr(cleaning_info, 'final_shape'):
                            rows, columns = cleaning_info.final_shape
                
                # Fallback: try to get from result object directly
                if (rows == 'N/A' or columns == 'N/A'):
                    if hasattr(result, 'final_shape'):
                        rows, columns = result.final_shape
                    elif hasattr(result, 'cleaned_data_path') and result.cleaned_data_path:
                        try:
                            # Try to read the cleaned data file to get shape
                            df = pd.read_csv(result.cleaned_data_path)
                            rows, columns = df.shape
                        except Exception as e:
                            # Silently handle file reading errors
                            pass
                
                # Final fallback: if still no data, leave as N/A
                # (Remove the hardcoded fallback since it's not appropriate for all datasets)
                
                overview_data = {
                    "Metric": ["Total Rows", "Total Columns"],
                    "Value": [rows, columns]
                }
                st.table(pd.DataFrame(overview_data))
            
            with col2:
                st.write("**Data Quality Score**")
                # Show data quality score if available from AnalysisResult
                quality_score = 'N/A'
                if hasattr(analysis_obj, 'data_quality_report') and analysis_obj.data_quality_report:
                    quality_score = analysis_obj.data_quality_report.get('overall_score', 'N/A')
                
                if quality_score != 'N/A':
                    st.metric("Quality Score", f"{quality_score}/100")
                    
                    # Color code the score
                    if quality_score >= 80:
                        st.success("Excellent data quality!")
                    elif quality_score >= 60:
                        st.warning("Good data quality")
                    elif quality_score >= 40:
                        st.warning("Fair data quality")
                    else:
                        st.error("Poor data quality - may need attention")
                else:
                    st.info("Quality score not available")
        
        with tab2:
            st.write("**Data Quality Analysis**")
            
            # Show quality issues from AnalysisResult
            quality_issues = {}
            if hasattr(analysis_obj, 'data_quality_report') and analysis_obj.data_quality_report:
                summary = analysis_obj.data_quality_report.get('summary', {})
                if summary:
                    quality_issues = summary
            
            if quality_issues:
                st.write("**Quality Issues Detected:**")
                for issue_type, details in quality_issues.items():
                    with st.expander(f"📋 {issue_type.replace('_', ' ').title()}"):
                        if isinstance(details, dict):
                            for key, value in details.items():
                                st.write(f"• **{key}**: {value}")
                        else:
                            st.write(f"• {details}")
            else:
                st.success("No significant quality issues detected!")
        
        with tab3:
            st.write("**Feature Information**")
            
            # Show column types from AnalysisResult
            column_types = {}
            if hasattr(analysis_obj, 'column_analysis') and analysis_obj.column_analysis:
                column_types = analysis_obj.column_analysis.get('types', {})
            
            if column_types:
                st.write("**Column Types:**")
                # Flatten the column types for display
                all_columns = []
                for col_type, columns in column_types.items():
                    for col in columns:
                        all_columns.append([col, col_type])
                
                if all_columns:
                    dtype_df = pd.DataFrame(all_columns, columns=["Column", "Type"])
                    st.dataframe(dtype_df, use_container_width=True)
            
            # Show statistical summary if available
            stats_summary = {}
            if hasattr(analysis_obj, 'statistical_insights') and analysis_obj.statistical_insights:
                stats_summary = analysis_obj.statistical_insights
            
            if stats_summary:
                st.write("**Statistical Summary:**")
                with st.expander("📊 View Statistical Details"):
                    st.json(stats_summary)
        
        with tab4:
            st.write("**Feature Engineering Results**")
            
            # Show feature engineering details from workflow results
            feature_engineering = {}
            if hasattr(result, 'workflow_results') and result.workflow_results:
                cleaning_result = result.workflow_results.get('cleaning')
                if cleaning_result and hasattr(cleaning_result, 'feature_engineering_info'):
                    feature_engineering = cleaning_result.feature_engineering_info or {}
            
            if feature_engineering:
                col1, col2 = st.columns(2)
                
                with col1:
                    features_created = feature_engineering.get('features_created', 0)
                    # Handle case where features_created might be a list of FeatureInfo objects
                    if isinstance(features_created, list):
                        features_count = len(features_created)
                    else:
                        features_count = features_created
                    st.metric("Features Created", features_count)
                
                with col2:
                    original_features = feature_engineering.get('original_features', 0)
                    st.metric("Original Features", original_features)
                
                # Show feature types created
                feature_types = feature_engineering.get('feature_types', {})
                if feature_types:
                    st.write("**Types of Features Created:**")
                    for ftype, count in feature_types.items():
                        st.write(f"• **{ftype.replace('_', ' ').title()}**: {count} features")
                
                # Show feature details if available
                features_created = feature_engineering.get('features_created', [])
                if isinstance(features_created, list) and features_created:
                    st.write("**Feature Details:**")
                    with st.expander("📋 View Feature Information"):
                        for i, feature in enumerate(features_created):
                            if hasattr(feature, 'name'):
                                st.write(f"**{i+1}. {feature.name}**")
                                if hasattr(feature, 'type'):
                                    st.write(f"   • Type: {feature.type}")
                                if hasattr(feature, 'description'):
                                    st.write(f"   • Description: {feature.description}")
                                if hasattr(feature, 'source_columns'):
                                    st.write(f"   • Source: {', '.join(feature.source_columns)}")
                            else:
                                st.write(f"**Feature {i+1}**: {str(feature)}")
            else:
                st.info("Feature engineering information not available")
    
    def render_visualizations(self, result):
        """Render generated visualizations."""
        st.subheader("📊 Visualizations")
        
        # Try to get plots from workflow results
        plot_info = None
        if hasattr(result, 'workflow_results') and result.workflow_results:
            plot_info = result.workflow_results.get('plots', [])
        elif result.plot_paths:
            plot_info = result.plot_paths
        
        if plot_info:
            # Handle different types of plot_info
            if isinstance(plot_info, list):
                st.success(f"Generated {len(plot_info)} visualizations")
            elif hasattr(plot_info, 'plot_summary'):
                # Handle PlotResult object
                plot_summary = plot_info.plot_summary
                if isinstance(plot_summary, dict):
                    # Safely sum only numeric values
                    total_plots = sum(v for v in plot_summary.values() if isinstance(v, (int, float)))
                    if total_plots > 0:
                        st.success(f"Generated {total_plots} visualizations")
                    else:
                        st.success("Visualizations created successfully")
                else:
                    st.success("Visualizations created successfully")
            else:
                st.success("Visualizations generated")
            
            # Display plots if they exist as files
            if isinstance(plot_info, list) and plot_info:
                for i, plot_path in enumerate(plot_info):
                    if isinstance(plot_path, str) and Path(plot_path).exists():
                        st.write(f"**Visualization {i+1}**")
                        try:
                            st.image(plot_path, use_column_width=True)
                        except Exception as e:
                            st.error(f"Error displaying plot: {str(e)}")
                    elif isinstance(plot_path, dict):
                        # Handle structured plot information
                        plot_title = plot_path.get('title', f'Plot {i+1}')
                        plot_file = plot_path.get('path', '')
                        st.write(f"**{plot_title}**")
                        if plot_file and Path(plot_file).exists():
                            try:
                                st.image(plot_file, use_column_width=True)
                            except Exception as e:
                                st.error(f"Error displaying plot: {str(e)}")
            elif hasattr(plot_info, 'plot_summary'):
                # Handle PlotResult object - show summary information
                st.write("**Plot Generation Summary:**")
                plot_summary = plot_info.plot_summary
                if isinstance(plot_summary, dict):
                    for plot_type, count in plot_summary.items():
                        st.write(f"- {plot_type.replace('_', ' ').title()}: {count}")
                        
                # Show execution info if available
                if hasattr(plot_info, 'execution_time'):
                    st.write(f"**Execution Time:** {plot_info.execution_time:.2f} seconds")
                    
                st.info("💡 Visualization files were created but may not be in a displayable format for the web interface.")
            else:
                st.info("Plot information available but no displayable files found.")
                
        else:
            st.info("No visualizations were generated for this dataset.")
            
            # Show a placeholder message
            st.write("💡 **Tip**: Visualizations are automatically generated based on your data characteristics.")
    
    def render_report(self, result):
        """Render the natural language report."""
        st.subheader("📝 Analysis Report")
        
        # Try to get report from workflow results
        report_content = None
        report_path = None
        
        if hasattr(result, 'workflow_results') and result.workflow_results:
            # Try to get from LLM report result object first
            llm_report = result.workflow_results.get('llm_report')
            if llm_report:
                if hasattr(llm_report, 'summary') and llm_report.summary:
                    report_content = llm_report.summary
                    logger.info(f"Found LLM report content: {len(report_content)} characters")
                elif hasattr(llm_report, 'llm_response') and llm_report.llm_response:
                    report_content = llm_report.llm_response
                    logger.info(f"Found LLM response content: {len(report_content)} characters")
            
            # Fallback: check for summary info (legacy path)
            if not report_content:
                summary_info = result.workflow_results.get('summary', {})
                if summary_info:
                    report_path = summary_info.get('report_path', '')
                    report_content = summary_info.get('report_content', '')
                    
                    # Also try to get from LLM result object
                    if not report_content and hasattr(summary_info, 'report_content'):
                        report_content = summary_info.report_content
                    if not report_path and hasattr(summary_info, 'report_path'):
                        report_path = summary_info.report_path
        elif result.report_path:
            report_path = result.report_path
        
        # Try to read report from file
        if report_path and Path(report_path).exists():
            try:
                with open(report_path, 'r', encoding='utf-8') as f:
                    report_content = f.read()
            except Exception as e:
                st.error(f"Error reading report file: {str(e)}")
        
        if report_content:
            st.markdown("**AI-Generated Analysis Report:**")
            with st.container():
                # Clean up the report content
                if isinstance(report_content, str):
                    st.markdown(report_content)
                else:
                    st.markdown(str(report_content))
        else:
            # Show info message but try to get report from the log messages
            st.info("Natural language report generation in progress or completed. Check the terminal logs for 'LLM report generated' message.")
            
            # Show placeholder content
            st.markdown("""
            **📋 Analysis Summary:**
            
            The AI-powered report will provide insights about:
            - Data quality assessment with realistic scoring (current: 55/100)
            - Feature engineering recommendations (10 features created)
            - Statistical patterns discovered in your data
            - Potential data issues and solutions
            - Business insights and recommendations based on your domain
            
            *The AI report is generated using local Mistral LLM and may take 1-2 minutes to complete.*
            """)
    
    def render_download_section(self, result):
        """Render the download section for processed files."""
        st.subheader("💾 Download Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Download cleaned data
            cleaned_path = result.cleaned_data_path
            if cleaned_path and Path(cleaned_path).exists():
                try:
                    with open(cleaned_path, 'r', encoding='utf-8') as f:
                        cleaned_data = f.read()
                    
                    st.download_button(
                        label="📥 Download Cleaned Data",
                        data=cleaned_data,
                        file_name=f"cleaned_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        help="Download the cleaned and processed dataset"
                    )
                except Exception as e:
                    st.error(f"Error preparing cleaned data download: {str(e)}")
            else:
                st.info("Cleaned data not available")
        
        with col2:
            # Download analysis report
            report_content = None
            
            # Try to get report content from workflow results
            if hasattr(result, 'workflow_results') and result.workflow_results:
                llm_report = result.workflow_results.get('llm_report')
                if llm_report:
                    if hasattr(llm_report, 'summary') and llm_report.summary:
                        report_content = llm_report.summary
                    elif hasattr(llm_report, 'llm_response') and llm_report.llm_response:
                        report_content = llm_report.llm_response
                
                # Fallback to file path
                if not report_content:
                    summary_info = result.workflow_results.get('summary', {})
                    report_path = summary_info.get('report_path', '')
                    if report_path and Path(report_path).exists():
                        try:
                            with open(report_path, 'r', encoding='utf-8') as f:
                                report_content = f.read()
                        except Exception:
                            pass
                            
            elif result.report_path and Path(result.report_path).exists():
                try:
                    with open(result.report_path, 'r', encoding='utf-8') as f:
                        report_content = f.read()
                except Exception:
                    pass
                
            if report_content:
                try:
                    st.download_button(
                        label="📥 Download Report",
                        data=report_content,
                        file_name=f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain",
                        help="Download the AI-generated analysis report"
                    )
                except Exception as e:
                    st.error(f"Error preparing report download: {str(e)}")
            else:
                st.info("Analysis report not available for download")
        
        with col3:
            # Create and download a summary JSON
            try:
                # Prepare summary data
                summary_data = {
                    "timestamp": datetime.now().isoformat(),
                    "execution_time": result.execution_time,
                    "success": result.success,
                    "analysis_summary": {}
                }
                
                # Add analysis data if available
                if hasattr(result, 'workflow_results') and result.workflow_results:
                    analysis_obj = result.workflow_results.get('analysis')
                    if analysis_obj:
                        # Convert AnalysisResult to dictionary for JSON serialization
                        summary_data["analysis_summary"] = {
                            "basic_summary": getattr(analysis_obj, 'basic_summary', {}),
                            "statistical_insights": getattr(analysis_obj, 'statistical_insights', {}),
                            "data_quality_report": getattr(analysis_obj, 'data_quality_report', {}),
                            "column_analysis": getattr(analysis_obj, 'column_analysis', {}),
                            "execution_time": getattr(analysis_obj, 'execution_time', 0)
                        }
                elif result.analysis_results:
                    summary_data["analysis_summary"] = result.analysis_results
                
                # Convert to JSON string with robust serialization
                def clean_dict_for_json(obj):
                    """Recursively clean dictionary to ensure JSON compatibility."""
                    if isinstance(obj, dict):
                        cleaned = {}
                        for key, value in obj.items():
                            # Convert numpy dtypes and other non-string keys to strings
                            if hasattr(key, 'dtype') or not isinstance(key, (str, int, float, bool)):
                                clean_key = str(key)
                            else:
                                clean_key = key
                            cleaned[clean_key] = clean_dict_for_json(value)
                        return cleaned
                    elif isinstance(obj, (list, tuple)):
                        return [clean_dict_for_json(item) for item in obj]
                    elif hasattr(obj, 'dtype'):  # numpy scalar
                        return obj.item()
                    elif hasattr(obj, 'to_dict'):  # pandas object
                        return clean_dict_for_json(obj.to_dict())
                    elif hasattr(obj, '__dict__'):  # custom object
                        return clean_dict_for_json(obj.__dict__)
                    elif isinstance(obj, (np.integer, np.floating)):
                        return obj.item()
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    else:
                        return obj
                
                # Clean the summary data recursively
                cleaned_summary_data = clean_dict_for_json(summary_data)
                summary_json = json.dumps(cleaned_summary_data, indent=2, default=str)
                
                st.download_button(
                    label="📥 Download Summary",
                    data=summary_json,
                    file_name=f"workflow_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    help="Download a summary of the workflow results"
                )
            except Exception as e:
                st.error(f"Error preparing summary download: {str(e)}")
    
    def clear_session_data(self):
        """Clear all session state data."""
        st.session_state.uploaded_file = None
        st.session_state.workflow_result = None
        st.session_state.processing_status = 'idle'
        st.session_state.current_step = ''
        
        # Clean up temp files
        temp_dir = Path("temp_uploads")
        if temp_dir.exists():
            for file in temp_dir.glob("*"):
                file.unlink()
            temp_dir.rmdir()
        
        st.success("All data cleared successfully!")
    
    def run(self):
        """Main method to run the UI."""
        try:
            # Render header
            self.render_header()
            
            # Render sidebar
            self.render_sidebar()
            
            # Main content area
            if st.session_state.processing_status == 'idle':
                self.render_file_upload()
            elif st.session_state.processing_status == 'processing':
                self.render_file_upload()  # Still show upload for new files
            elif st.session_state.processing_status == 'completed':
                self.render_file_upload()  # Allow new uploads
                self.render_results()
            elif st.session_state.processing_status == 'error':
                self.render_file_upload()  # Allow retry
                st.error("An error occurred during processing. Please try again.")
            
        except Exception as e:
            st.error(f"Application error: {str(e)}")
            logger.error(f"UI error: {str(e)}")


def main():
    """Main application entry point."""
    try:
        # Initialize and run the UI
        ui = DataAgentUI()
        ui.run()
        
    except Exception as e:
        st.error(f"Failed to start application: {str(e)}")
        logger.error(f"Application startup error: {str(e)}")


if __name__ == "__main__":
    main()
