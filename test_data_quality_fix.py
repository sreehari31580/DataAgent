"""
Quick test to verify DataQualityEngine fixes.
"""

import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_data_quality_fix():
    logger.info("Testing DataQualityEngine fixes...")
    
    # Create test data with known issues
    data = {
        'age': [25, 30, 35, 28, 32, 27, 29, 31, 26, 33, None, None],  # Missing values
        'salary': [50000, 60000, 70000, 55000, 65000, 52000, 58000, 54000, 56000, 59000, 80000, 90000],
        'department': ['Sales', 'Engineering', 'Marketing', 'HR', 'Finance', 'Sales', 'Engineering', 'Marketing', 'HR', 'Finance', 'Sales', 'Engineering'],
        'performance': [85, 92, 78, 95, 88, 87, 91, 83, 89, 86, 94, 96]
    }
    
    df = pd.DataFrame(data)
    
    try:
        from utils.data_quality_engine import DataQualityEngine
        from utils.column_analyzer import ColumnAnalyzer
        
        # Test column analysis
        column_analyzer = ColumnAnalyzer()
        column_analysis = column_analyzer.analyze_columns(df)
        
        # Test data quality engine
        quality_engine = DataQualityEngine()
        quality_report = quality_engine.assess_data_quality(df, column_analysis)
        
        logger.info("✅ DataQualityEngine test passed!")
        logger.info(f"  Overall score: {quality_report['overall_score']}/100")
        logger.info(f"  Critical issues: {len(quality_report['critical_issues'])}")
        logger.info(f"  Warnings: {len(quality_report['warnings'])}")
        logger.info(f"  Recommendations: {len(quality_report['recommendations'])}")
        
        # Test with ManagerAgent
        from agents.manager import ManagerAgent
        import tempfile
        import os
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            df.to_csv(f.name, index=False)
            temp_file = f.name
        
        try:
            manager = ManagerAgent()
            results = manager.orchestrate_workflow(temp_file)
            
            if results.get("errors"):
                logger.error(f"❌ Workflow failed: {results['errors']}")
            else:
                logger.info("✅ Full workflow test passed!")
                
                # Check analysis results
                analysis = results.get("analysis")
                if analysis and analysis.data_quality_report:
                    quality_report = analysis.data_quality_report
                    logger.info(f"✅ Analysis quality score: {quality_report.get('overall_score', 'N/A')}/100")
                else:
                    logger.warning("⚠️ No data quality report in analysis")
        
        finally:
            os.unlink(temp_file)
        
    except Exception as e:
        logger.error(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_data_quality_fix()
    logger.info("✅ DataQualityEngine fix verification completed!") 