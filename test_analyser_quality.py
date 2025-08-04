#!/usr/bin/env python3
"""
Test if AnalyserAgent uses the updated quality engine
"""

import logging
import pandas as pd
import sys
import importlib

# Force complete module reload
modules_to_reload = ['utils.data_quality_engine', 'agents.analyser', 'utils.column_analyzer']
for module in modules_to_reload:
    if module in sys.modules:
        del sys.modules[module]

from agents.analyser import AnalyserAgent
import os

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_analyser_quality():
    """Test if AnalyserAgent uses updated quality engine"""
    
    # Use the same cleaned data from the workflow
    cleaned_files = [f for f in os.listdir('outputs') if f.startswith('cleaned_data_') and f.endswith('.csv')]
    if not cleaned_files:
        logger.error("No cleaned data files found in outputs/")
        return
    
    latest_file = f"outputs/{max(cleaned_files)}"
    logger.info(f"Using latest cleaned file: {latest_file}")
    
    # Create analyser agent
    analyser = AnalyserAgent()
    logger.info("Created AnalyserAgent")
    
    # Test if quality engine has the fix
    logger.info(f"Quality engine has _is_engineered_feature: {hasattr(analyser.quality_engine, '_is_engineered_feature')}")
    
    # Test engineered feature detection
    test_cols = ['price_div_quantity', 'quantity_div_total_amount', 'price', 'quantity']
    for col in test_cols:
        is_eng = analyser.quality_engine._is_engineered_feature(col)
        logger.info(f"AnalyserAgent: Column '{col}' is engineered: {is_eng}")
    
    # Load data manually and test quality assessment
    df = pd.read_csv(latest_file)
    logger.info(f"Loaded data: {df.shape}")
    
    # Get column analysis
    column_analysis = analyser.column_analyzer.analyze_columns(df)
    logger.info("Column analysis completed")
    
    # Run quality assessment directly
    quality_report = analyser._assess_data_quality(df, column_analysis)
    logger.info(f"Quality assessment result keys: {list(quality_report.keys())}")
    
    if 'summary' in quality_report and 'quality_score' in quality_report['summary']:
        score = quality_report['summary']['quality_score']
        logger.info(f"AnalyserAgent Quality Score: {score}/100")
    else:
        logger.error(f"Unexpected quality report format: {quality_report}")
    
    return quality_report

if __name__ == "__main__":
    test_analyser_quality()
