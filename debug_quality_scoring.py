"""
Debug script to understand why quality scoring is still 0/100 after fixes.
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

def debug_quality_scoring():
    """Debug why quality scoring is still 0/100."""
    print("🔍 Debugging Quality Scoring Issue...")
    
    try:
        # Load the actual processed data from your workflow
        print("\n1️⃣ Loading processed data from workflow...")
        df = pd.read_csv('outputs/cleaned_data_20250803_142051.csv')
        print(f"✅ Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Mock column analysis (simplified)
        print("\n2️⃣ Creating column analysis...")
        column_analysis = {
            'types': {
                'id_columns': ['order_id', 'customer_id'],
                'text_columns': ['product_name', 'payment_method'],
                'categorical_columns': ['category', 'customer_region', 'return_status'],
                'numeric_columns': [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])],
                'primary_keys': ['order_id'],
                'foreign_keys': ['customer_id']
            }
        }
        print("✅ Column analysis created")
        
        # Test quality engine
        print("\n3️⃣ Testing DataQualityEngine on actual workflow data...")
        quality_engine = DataQualityEngine()
        
        # Debug: Check feature engineering detection
        print("\n4️⃣ Testing feature engineering detection...")
        sample_columns = ['price', 'price_div_quantity', 'price_minus_quantity', 'order_id', 'category']
        for col in sample_columns:
            is_engineered = quality_engine._is_engineered_feature(col)
            print(f"   {col}: {'✅ Engineered' if is_engineered else '❌ Original'}")
        
        # Run full assessment
        print("\n5️⃣ Running quality assessment...")
        quality_report = quality_engine.assess_data_quality(df, column_analysis)
        
        print(f"✅ Quality assessment results:")
        print(f"   Overall score: {quality_report['overall_score']}/100")
        print(f"   Critical issues: {len(quality_report['critical_issues'])}")
        print(f"   Warnings: {len(quality_report['warnings'])}")
        
        # Debug: Analyze issues by column type
        print("\n6️⃣ Analyzing issues by column type...")
        all_alerts = quality_report['critical_issues'] + quality_report['warnings']
        
        original_alerts = [alert for alert in all_alerts if not quality_engine._is_engineered_feature(alert.column)]
        engineered_alerts = [alert for alert in all_alerts if quality_engine._is_engineered_feature(alert.column)]
        
        print(f"   Original column alerts: {len(original_alerts)}")
        print(f"   Engineered column alerts: {len(engineered_alerts)}")
        
        if original_alerts:
            print("   Original column issues:")
            for alert in original_alerts[:5]:  # Show first 5
                print(f"     • {alert.column}: {alert.message} ({alert.severity})")
        
        if engineered_alerts:
            print("   Engineered column issues:")
            for alert in engineered_alerts[:5]:  # Show first 5
                print(f"     • {alert.column}: {alert.message} ({alert.severity})")
        
        # Debug: Test scoring calculation manually
        print("\n7️⃣ Manual scoring calculation...")
        original_critical = len([alert for alert in original_alerts if alert.severity == 'critical'])
        original_warnings = len([alert for alert in original_alerts if alert.severity == 'warning'])
        engineered_critical = len([alert for alert in engineered_alerts if alert.severity == 'critical'])
        engineered_warnings = len([alert for alert in engineered_alerts if alert.severity == 'warning'])
        
        print(f"   Original critical: {original_critical}")
        print(f"   Original warnings: {original_warnings}")
        print(f"   Engineered critical: {engineered_critical}")
        print(f"   Engineered warnings: {engineered_warnings}")
        
        # Manual calculation
        base_score = 100
        deductions = (original_critical * 15) + (original_warnings * 5) + (engineered_critical * 3) + (engineered_warnings * 1)
        bonus = 10 if original_critical == 0 and original_warnings <= 2 else (5 if original_critical == 0 else 0)
        manual_score = max(0, min(100, base_score - deductions + bonus))
        
        print(f"   Manual calculation: {base_score} - {deductions} + {bonus} = {manual_score}")
        print(f"   Actual score: {quality_report['overall_score']}")
        
        print("\n🎉 Quality scoring debug completed!")
        
        return {
            'actual_score': quality_report['overall_score'],
            'manual_score': manual_score,
            'original_issues': len(original_alerts),
            'engineered_issues': len(engineered_alerts),
            'scoring_matches': quality_report['overall_score'] == manual_score
        }
        
    except Exception as e:
        print(f"❌ Debug failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    result = debug_quality_scoring()
    if result:
        print(f"\n📊 Debug Results:")
        print(f"   Actual Score: {result['actual_score']}/100")
        print(f"   Manual Score: {result['manual_score']}/100")
        print(f"   Original Issues: {result['original_issues']}")
        print(f"   Engineered Issues: {result['engineered_issues']}")
        print(f"   Scoring Logic: {'✅ Working' if result['scoring_matches'] else '❌ Broken'}")
    
    logger.info("✅ Quality scoring debug completed!")
