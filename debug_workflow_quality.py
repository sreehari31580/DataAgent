#!/usr/bin/env python3
"""
Debug why workflow shows different quality scores than isolated test
"""

import logging
import pandas as pd
import sys
import importlib
import os

# Force module reload to bypass caching
if 'utils.data_quality_engine' in sys.modules:
    importlib.reload(sys.modules['utils.data_quality_engine'])

from utils.data_quality_engine import DataQualityEngine
from utils.column_analyzer import ColumnAnalyzer

# Setup detailed logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def debug_workflow_quality():
    """Debug workflow quality assessment step by step"""
    
    # Use the same cleaned data from the workflow
    cleaned_files = [f for f in os.listdir('outputs') if f.startswith('cleaned_data_') and f.endswith('.csv')]
    if not cleaned_files:
        logger.error("No cleaned data files found in outputs/")
        return
    
    latest_file = f"outputs/{max(cleaned_files)}"
    logger.info(f"Using latest cleaned file: {latest_file}")
    
    # Load the data
    df = pd.read_csv(latest_file)
    logger.info(f"Loaded data: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")
    
    # Analyze columns (same as workflow)
    column_analyzer = ColumnAnalyzer()
    column_types = column_analyzer.analyze_columns(df)
    logger.info(f"Column analysis: {column_types}")
    
    # Create quality engine
    quality_engine = DataQualityEngine()
    logger.info("Created DataQualityEngine")
    
    # Test if _is_engineered_feature method exists
    logger.info(f"_is_engineered_feature method exists: {hasattr(quality_engine, '_is_engineered_feature')}")
    
    # Test engineered feature detection
    test_cols = ['price_div_quantity', 'quantity_div_total_amount', 'price', 'quantity']
    for col in test_cols:
        if col in df.columns:
            is_eng = quality_engine._is_engineered_feature(col)
            logger.info(f"Column '{col}' is engineered: {is_eng}")
    
    # Run quality assessment
    logger.info("Running quality assessment...")
    quality_result = quality_engine.assess_data_quality(df, column_types)
    
    logger.info(f"Quality result keys: {list(quality_result.keys())}")
    logger.info(f"Quality result: {quality_result}")
    
    return quality_result

if __name__ == "__main__":
    debug_workflow_quality()
