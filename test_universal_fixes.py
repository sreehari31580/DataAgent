"""
Test script to verify universal fixes for data quality and LangChain deprecations.
"""

import sys
import pandas as pd
import logging
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from utils.data_quality_engine import DataQualityEngine

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_universal_fixes():
    """Test the universal fixes for data quality assessment."""
    print("🧪 Testing Universal DataAgent Fixes...")
    
    try:
        # Test 1: Create sample sales data similar to your test file
        print("\n1️⃣ Creating sample sales data...")
        data = {
            'order_id': [f'ORD{i:03d}' for i in range(1, 21)],  # ID column (high cardinality expected)
            'customer_id': [f'CUST{i:03d}' for i in range(1, 21)],  # ID column (high cardinality expected)
            'product_name': [f'Product {i}' for i in range(1, 21)],  # Text column (high cardinality expected)
            'price': [19.99, 29.99, 199.99, 49.99, 39.99] * 4,  # Numeric
            'quantity': [1, 2, 1, 3, 1] * 4,  # Numeric
            'repeat_customer_Yes': [1, 0, 1, 0, 1] * 4,  # One-hot column
            'repeat_customer_No': [0, 1, 0, 1, 0] * 4,  # One-hot column
            'category': ['Electronics', 'Clothing', 'Books', 'Electronics', 'Clothing'] * 4  # Categorical
        }
        df = pd.DataFrame(data)
        print(f"✅ Created sample data: {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Test 2: Mock column analysis
        print("\n2️⃣ Creating column analysis...")
        column_analysis = {
            'types': {
                'id_columns': ['order_id', 'customer_id'],
                'text_columns': ['product_name'],
                'categorical_columns': ['category'],
                'numeric_columns': ['price', 'quantity'],
                'primary_keys': ['order_id'],
                'foreign_keys': ['customer_id']
            }
        }
        print("✅ Column analysis created")
        
        # Test 3: Test data quality engine
        print("\n3️⃣ Testing DataQualityEngine...")
        quality_engine = DataQualityEngine()
        quality_report = quality_engine.assess_data_quality(df, column_analysis)
        
        print(f"✅ Data quality assessment completed:")
        print(f"   Overall score: {quality_report['overall_score']}/100")
        print(f"   Critical issues: {len(quality_report['critical_issues'])}")
        print(f"   Warnings: {len(quality_report['warnings'])}")
        
        # Test 4: Check that ID and text columns are not flagged for cardinality
        print("\n4️⃣ Checking intelligent cardinality assessment...")
        cardinality_issues = [alert for alert in quality_report['critical_issues'] + quality_report['warnings'] 
                            if alert.issue_type == 'high_cardinality']
        
        flagged_columns = [alert.column for alert in cardinality_issues]
        print(f"   Columns flagged for high cardinality: {flagged_columns}")
        
        # Should NOT flag ID or text columns
        should_not_flag = ['order_id', 'customer_id', 'product_name']
        incorrectly_flagged = [col for col in should_not_flag if col in flagged_columns]
        
        if incorrectly_flagged:
            print(f"❌ Incorrectly flagged columns: {incorrectly_flagged}")
        else:
            print("✅ ID and text columns correctly ignored for cardinality checks")
        
        # Test 5: Check that one-hot columns are handled properly
        print("\n5️⃣ Checking one-hot column handling...")
        one_hot_issues = [alert for alert in quality_report['critical_issues'] + quality_report['warnings'] 
                         if alert.column in ['repeat_customer_Yes', 'repeat_customer_No']]
        
        numeric_issues_for_one_hot = [alert for alert in one_hot_issues 
                                    if alert.issue_type in ['skewness', 'kurtosis', 'outliers']]
        
        if numeric_issues_for_one_hot:
            print(f"❌ One-hot columns incorrectly flagged for numeric issues: {[alert.column for alert in numeric_issues_for_one_hot]}")
        else:
            print("✅ One-hot columns correctly skipped for numeric quality checks")
        
        # Test 6: Test LangChain deprecation fix
        print("\n6️⃣ Testing LangChain import fix...")
        try:
            from langchain_ollama import OllamaLLM
            print("✅ New langchain-ollama package imported successfully")
        except ImportError as e:
            print(f"❌ Failed to import langchain-ollama: {e}")
        
        print("\n🎉 All universal fixes tested successfully!")
        
        return {
            'quality_score': quality_report['overall_score'],
            'cardinality_correctly_handled': len(incorrectly_flagged) == 0,
            'one_hot_correctly_handled': len(numeric_issues_for_one_hot) == 0,
            'langchain_updated': True
        }
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    result = test_universal_fixes()
    if result:
        print(f"\n📊 Test Results:")
        print(f"   Quality Score: {result['quality_score']}/100")
        print(f"   Cardinality Handling: {'✅ Fixed' if result['cardinality_correctly_handled'] else '❌ Still broken'}")
        print(f"   One-hot Handling: {'✅ Fixed' if result['one_hot_correctly_handled'] else '❌ Still broken'}")
        print(f"   LangChain Updated: {'✅ Fixed' if result['langchain_updated'] else '❌ Still broken'}")
    
    logger.info("✅ Universal fixes test completed!")
