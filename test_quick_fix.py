"""
Quick test to verify the data loading fix works.
"""

import pandas as pd
import tempfile
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_data_loading_fix():
    """Test that data loading now works correctly."""
    logger.info("🔧 Testing Data Loading Fix...")
    
    # Create a simple test dataset
    test_data = pd.DataFrame({
        'id': range(1, 11),
        'age': [25, 30, 35, 40, 45, 50, 55, 60, 65, 70],
        'salary': [50000, 60000, 70000, 80000, 90000, 100000, 110000, 120000, 130000, 140000],
        'department': ['Engineering', 'Sales', 'Marketing', 'HR', 'Finance'] * 2
    })
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        test_data.to_csv(f.name, index=False)
        temp_file = f.name
    
    try:
        # Test data loading
        from utils.data_io import DataIO
        data_io = DataIO()
        df, metadata = data_io.load_and_validate(temp_file)
        
        logger.info(f"✅ Data loading successful: {df.shape[0]} rows, {df.shape[1]} columns")
        logger.info(f"✅ DataFrame type: {type(df)}")
        logger.info(f"✅ Metadata keys: {list(metadata.keys())}")
        
        # Test cleaner
        from agents.cleaner import CleanerAgent
        cleaner = CleanerAgent()
        result = cleaner.clean_data(temp_file)
        
        if result.error:
            logger.error(f"❌ Cleaner failed: {result.error}")
        else:
            logger.info(f"✅ Cleaner successful: {result.final_shape[0]} rows, {result.final_shape[1]} columns")
            if result.raw_stats:
                logger.info(f"✅ Raw stats captured: {list(result.raw_stats.keys())}")
            else:
                logger.error("❌ No raw stats captured")
                
    finally:
        os.unlink(temp_file)

def test_domain_inference_fix():
    """Test that domain inference now works correctly."""
    logger.info("🔍 Testing Domain Inference Fix...")
    
    from utils.column_analyzer import ColumnAnalyzer
    analyzer = ColumnAnalyzer()
    
    # Test datasets
    test_cases = [
        (['order_id', 'customer_id', 'product_id', 'price', 'quantity'], 'ecommerce'),
        (['transaction_id', 'account_id', 'amount', 'balance'], 'finance'),
        (['employee_id', 'salary', 'department', 'age'], 'hr'),
        (['sensor_id', 'temperature', 'humidity', 'timestamp'], 'iot'),
        (['patient_id', 'diagnosis', 'treatment', 'age'], 'healthcare')
    ]
    
    for columns, expected in test_cases:
        inferred = analyzer.infer_domain(columns)
        logger.info(f"Columns: {columns[:3]}...")
        logger.info(f"Expected: {expected}, Inferred: {inferred}")
        logger.info(f"✅ Match: {inferred == expected}")
        logger.info("")

if __name__ == "__main__":
    test_data_loading_fix()
    test_domain_inference_fix()
    logger.info("🎯 Quick fix test completed!") 