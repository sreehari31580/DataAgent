"""
Test Data Quality Hot-Spot Alerts
Verifies the enhanced data quality assessment with intelligent alerts and recommendations.
"""

import pandas as pd
import tempfile
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_data_quality_alerts():
    logger.info("🔍 Testing Data Quality Hot-Spot Alerts...")
    
    # Create a dataset with intentional quality issues
    data = {
        # Good quality columns
        'user_id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve', 'Frank', 'Grace', 'Henry', 'Ivy', 'Jack'],
        'age': [25, 30, 35, 28, 32, 27, 29, 31, 26, 33],
        
        # Quality issues for testing
        'salary': [50000, 60000, None, 55000, 65000, 52000, 58000, 54000, 56000, 59000],  # Missing data
        'performance_score': [85, 92, 78, 95, 88, 87, 91, 83, 89, 86],
        'department': ['Sales', 'Engineering', 'Sales', 'Marketing', 'Engineering', 'HR', 'Finance', 'Sales', 'Engineering', 'Marketing'],
        
        # High skewness column
        'bonus': [1000, 1200, 800, 1500, 1100, 5000, 3000, 2000, 1800, 1600],  # Added outliers
        
        # High cardinality column
        'email': [f'user{i}@company.com' for i in range(10)],  # All unique
        
        # Negative values in non-negative context
        'price': [100, -50, 200, 150, 300, 250, 180, 220, 190, 280],  # Negative price
        
        # High zeros column
        'active_projects': [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 90% zeros
        
        # High kurtosis column
        'error_count': [0, 0, 0, 0, 0, 0, 0, 0, 0, 100],  # Extreme outlier
    }
    
    df = pd.DataFrame(data)
    
    # Save to temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df.to_csv(f.name, index=False)
        temp_file = f.name
    
    try:
        from utils.data_quality_engine import DataQualityEngine
        from utils.column_analyzer import ColumnAnalyzer
        
        # Test standalone quality engine
        quality_engine = DataQualityEngine()
        column_analyzer = ColumnAnalyzer()
        
        # Analyze columns
        column_analysis = column_analyzer.analyze_columns(df)
        
        # Assess quality
        quality_report = quality_engine.assess_data_quality(df, column_analysis)
        
        logger.info("✅ Data Quality Assessment Results:")
        logger.info(f"  Overall Score: {quality_report['overall_score']}/100")
        logger.info(f"  Quality Level: {quality_report['summary']['quality_level']}")
        logger.info(f"  Critical Issues: {len(quality_report['critical_issues'])}")
        logger.info(f"  Warnings: {len(quality_report['warnings'])}")
        logger.info(f"  Top Issues: {quality_report['summary']['top_issues']}")
        
        # Verify quality alerts
        assert quality_report['overall_score'] < 100, "Should detect quality issues"
        assert len(quality_report['critical_issues']) > 0, "Should detect critical issues"
        assert len(quality_report['warnings']) > 0, "Should detect warnings"
        assert len(quality_report['recommendations']) > 0, "Should provide recommendations"
        
        # Test specific quality issues
        critical_issues = [issue.issue_type for issue in quality_report['critical_issues']]
        warnings = [warning.issue_type for warning in quality_report['warnings']]
        
        logger.info(f"  Critical Issue Types: {critical_issues}")
        logger.info(f"  Warning Types: {warnings}")
        
        # Test with ManagerAgent integration
        from agents.manager import ManagerAgent
        manager = ManagerAgent()
        results = manager.orchestrate_workflow(temp_file)
        
        if results.get("errors"):
            logger.error(f"❌ Workflow failed: {results['errors']}")
        else:
            logger.info("✅ Data quality alerts integrated with workflow!")
            
            # Check if quality info is in LLM report
            llm_report = results.get("llm_report")
            if llm_report and not llm_report.error:
                if "Critical Issues" in llm_report.summary or "Data Quality" in llm_report.summary:
                    logger.info("✅ Quality alerts included in LLM report!")
                else:
                    logger.warning("⚠️ Quality alerts not found in LLM report")
            
    finally:
        os.unlink(temp_file)

if __name__ == "__main__":
    test_data_quality_alerts()
    logger.info("🔍 Data quality alerts test completed!") 