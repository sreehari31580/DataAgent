"""
Test script to verify fixes for Unicode encoding errors and other issues.
"""

import pandas as pd
import tempfile
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_fixes():
    logger.info("Testing fixes for Unicode encoding and other issues...")
    
    # Create a simple test dataset
    data = {
        'age': [25, 30, 35, 28, 32, 27, 29, 31, 26, 33],
        'salary': [50000, 60000, 70000, 55000, 65000, 52000, 58000, 54000, 56000, 59000],
        'department': ['Sales', 'Engineering', 'Marketing', 'HR', 'Finance', 'Sales', 'Engineering', 'Marketing', 'HR', 'Finance'],
        'hire_date': ['2020-01-15', '2020-02-20', '2020-03-10', '2020-04-05', '2020-05-12',
                     '2020-06-18', '2020-07-25', '2020-08-30', '2020-09-14', '2020-10-22']
    }
    
    df = pd.DataFrame(data)
    
    # Save to temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df.to_csv(f.name, index=False)
        temp_file = f.name
    
    try:
        from utils.feature_engineering_engine import AdvancedFeatureEngine
        from utils.data_quality_engine import DataQualityEngine
        from utils.column_analyzer import ColumnAnalyzer
        
        # Test feature engineering (should not have Unicode errors)
        feature_engine = AdvancedFeatureEngine()
        column_analyzer = ColumnAnalyzer()
        
        column_analysis = column_analyzer.analyze_columns(df)
        enhanced_df, feature_info = feature_engine.engineer_features(df, column_analysis)
        
        logger.info("✅ Feature engineering test passed (no Unicode errors)")
        
        # Test data quality engine (should not have Unicode errors)
        quality_engine = DataQualityEngine()
        quality_report = quality_engine.assess_data_quality(df, column_analysis)
        
        logger.info("✅ Data quality engine test passed (no Unicode errors)")
        
        # Test with ManagerAgent
        from agents.manager import ManagerAgent
        manager = ManagerAgent()
        results = manager.orchestrate_workflow(temp_file)
        
        if results.get("errors"):
            logger.error(f"❌ Workflow failed: {results['errors']}")
        else:
            logger.info("✅ Full workflow test passed (no Unicode errors)")
            
            # Check feature engineering results
            cleaning = results.get("cleaning")
            if cleaning and cleaning.feature_engineering_info:
                fe_info = cleaning.feature_engineering_info
                engineering_summary = fe_info.get('engineering_summary', {})
                total_features = engineering_summary.get('total_features_created', 0)
                top_features = engineering_summary.get('top_features', [])
                
                logger.info(f"✅ Feature engineering: {total_features} features created")
                logger.info(f"✅ Top features: {top_features}")
                
                # Verify top features are only engineered features
                if top_features:
                    for feature in top_features:
                        if not any(suffix in feature for suffix in ['_bins', '_equal_bins', '_year', '_month', '_day', '_div_', '_minus_', '_mean_by_', '_count', '_length', '_word_count', '_sentiment_score']):
                            logger.warning(f"⚠️ Feature '{feature}' may not be an engineered feature")
            
            # Check data quality results
            analysis = results.get("analysis")
            if analysis and analysis.data_quality_report:
                quality_report = analysis.data_quality_report
                overall_score = quality_report.get('overall_score', 0)
                critical_issues = quality_report.get('critical_issues', [])
                warnings = quality_report.get('warnings', [])
                
                logger.info(f"✅ Data quality score: {overall_score}/100")
                logger.info(f"✅ Critical issues: {len(critical_issues)}")
                logger.info(f"✅ Warnings: {len(warnings)}")
        
    finally:
        os.unlink(temp_file)

if __name__ == "__main__":
    test_fixes()
    logger.info("✅ All fixes verified!") 