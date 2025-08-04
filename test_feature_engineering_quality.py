"""
Test script to verify feature engineering-aware data quality assessment.
"""

import sys
import pandas as pd
import numpy as np
import logging
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from utils.data_quality_engine import DataQualityEngine

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_feature_engineering_awareness():
    """Test the feature engineering-aware data quality assessment."""
    print("🧪 Testing Feature Engineering-Aware Quality Assessment...")
    
    try:
        # Test 1: Create sample data with engineered features
        print("\n1️⃣ Creating sample data with engineered features...")
        data = {
            # Original columns (should be assessed normally)
            'price': [19.99, 29.99, 199.99, 49.99, 39.99] * 4,
            'quantity': [1, 2, 1, 3, 1] * 4,
            'category': ['Electronics', 'Clothing', 'Books', 'Electronics', 'Clothing'] * 4,
            
            # Engineered features (should have relaxed assessment)
            'price_div_quantity': [],  # Will create extreme ratios
            'price_minus_quantity': [],  # Will create extreme differences
            'price_squared': [],  # Will create extreme values
            'quantity_binned': [],  # Will create categorical from numeric
        }
        
        # Create engineered features that will have extreme distributions
        base_data = pd.DataFrame({k: v for k, v in data.items() if v})
        
        # Add engineered features with extreme distributions
        base_data['price_div_quantity'] = base_data['price'] / base_data['quantity']  # High skew/kurtosis
        base_data['price_minus_quantity'] = base_data['price'] - base_data['quantity']  # High skew
        base_data['price_squared'] = base_data['price'] ** 2  # Extreme skew/kurtosis
        base_data['quantity_binned'] = pd.cut(base_data['quantity'], bins=3, labels=['Low', 'Medium', 'High']).astype(str)
        
        df = base_data
        print(f"✅ Created sample data: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f"   Original columns: price, quantity, category")
        print(f"   Engineered columns: price_div_quantity, price_minus_quantity, price_squared, quantity_binned")
        
        # Test 2: Mock column analysis
        print("\n2️⃣ Creating column analysis...")
        column_analysis = {
            'types': {
                'numeric_columns': ['price', 'quantity', 'price_div_quantity', 'price_minus_quantity', 'price_squared'],
                'categorical_columns': ['category', 'quantity_binned']
            }
        }
        print("✅ Column analysis created")
        
        # Test 3: Test data quality engine
        print("\n3️⃣ Testing Feature Engineering-Aware DataQualityEngine...")
        quality_engine = DataQualityEngine()
        quality_report = quality_engine.assess_data_quality(df, column_analysis)
        
        print(f"✅ Data quality assessment completed:")
        print(f"   Overall score: {quality_report['overall_score']}/100")
        print(f"   Critical issues: {len(quality_report['critical_issues'])}")
        print(f"   Warnings: {len(quality_report['warnings'])}")
        
        # Test 4: Check that engineered features are treated differently
        print("\n4️⃣ Checking engineered feature handling...")
        
        # Get issues for original vs engineered columns
        original_issues = [alert for alert in quality_report['critical_issues'] + quality_report['warnings'] 
                         if alert.column in ['price', 'quantity', 'category']]
        engineered_issues = [alert for alert in quality_report['critical_issues'] + quality_report['warnings'] 
                           if alert.column in ['price_div_quantity', 'price_minus_quantity', 'price_squared', 'quantity_binned']]
        
        print(f"   Original column issues: {len(original_issues)}")
        print(f"   Engineered column issues: {len(engineered_issues)}")
        
        # Check if engineered features with extreme distributions are flagged less severely
        engineered_critical = [alert for alert in engineered_issues if alert.severity == 'critical']
        original_critical = [alert for alert in original_issues if alert.severity == 'critical']
        
        print(f"   Original critical issues: {len(original_critical)}")
        print(f"   Engineered critical issues: {len(engineered_critical)}")
        
        # Test 5: Check feature pattern recognition
        print("\n5️⃣ Checking feature pattern recognition...")
        test_cols = ['price_div_quantity', 'price_minus_quantity', 'original_column', 'normal_data']
        
        for col in test_cols:
            is_engineered = quality_engine._is_engineered_feature(col)
            print(f"   {col}: {'✅ Recognized as engineered' if is_engineered else '❌ Not recognized as engineered'}")
        
        # Expected results
        expected_engineered = ['price_div_quantity', 'price_minus_quantity']
        expected_original = ['original_column', 'normal_data']
        
        correct_recognition = all(quality_engine._is_engineered_feature(col) for col in expected_engineered) and \
                            all(not quality_engine._is_engineered_feature(col) for col in expected_original)
        
        print(f"   Pattern recognition: {'✅ Working correctly' if correct_recognition else '❌ Not working correctly'}")
        
        print("\n🎉 Feature engineering-aware quality assessment tested!")
        
        return {
            'quality_score': quality_report['overall_score'],
            'original_issues': len(original_issues),
            'engineered_issues': len(engineered_issues),
            'pattern_recognition': correct_recognition,
            'score_improved': quality_report['overall_score'] > 50  # Should be much better than 12/100
        }
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    result = test_feature_engineering_awareness()
    if result:
        print(f"\n📊 Test Results:")
        print(f"   Quality Score: {result['quality_score']}/100 ({'✅ Improved' if result['score_improved'] else '❌ Still low'})")
        print(f"   Original Column Issues: {result['original_issues']}")
        print(f"   Engineered Column Issues: {result['engineered_issues']}")
        print(f"   Pattern Recognition: {'✅ Working' if result['pattern_recognition'] else '❌ Broken'}")
    
    logger.info("✅ Feature engineering-aware quality test completed!")
