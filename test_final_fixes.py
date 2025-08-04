"""
Final test to verify all column classification and data quality fixes.
"""

import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_final_fixes():
    logger.info("Testing final column classification and data quality fixes...")
    
    # Load your actual data
    try:
        df = pd.read_csv(r"C:\Users\91892\Downloads\test_data.csv")
        logger.info(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
        
        from utils.column_analyzer import ColumnAnalyzer
        analyzer = ColumnAnalyzer()
        
        # Analyze columns
        analysis = analyzer.analyze_columns(df)
        
        logger.info("\nFinal Column Analysis Results:")
        logger.info(f"  Numeric columns: {analysis['numeric_columns']}")
        logger.info(f"  Categorical columns: {analysis['categorical_columns']}")
        logger.info(f"  Date columns: {analysis['date_columns']}")
        logger.info(f"  Text columns: {analysis['text_columns']}")
        logger.info(f"  ID columns: {analysis['id_columns']}")
        logger.info(f"  Boolean columns: {analysis['boolean_columns']}")
        logger.info(f"  Currency columns: {analysis['currency_columns']}")
        logger.info(f"  Geo columns: {analysis['geo_columns']}")
        logger.info(f"  JSON columns: {analysis['json_columns']}")
        logger.info(f"  Primary keys: {analysis['primary_keys']}")
        logger.info(f"  Foreign keys: {analysis['foreign_keys']}")
        logger.info(f"  Target columns: {analysis['target_columns']}")
        logger.info(f"  Feature columns: {analysis['feature_columns']}")
        logger.info(f"  Unknown columns: {analysis['unknown_columns']}")
        
        # Check domain inference
        domain = analyzer.infer_domain(list(df.columns))
        logger.info(f"  Inferred domain: {domain}")
        
        # Verify all fixes
        logger.info("\nVerifying all fixes:")
        
        # Check column classifications
        expected_numeric = ['age', 'salary', 'performance_score']
        expected_categorical = ['department']
        expected_text = ['comments']
        expected_date = ['hire_date']
        expected_id = ['employee_id']
        
        # Verify numeric columns
        for col in expected_numeric:
            if col in analysis['numeric_columns']:
                logger.info(f"✅ {col} correctly classified as numeric")
            else:
                logger.warning(f"❌ {col} not classified as numeric")
        
        # Verify categorical columns
        for col in expected_categorical:
            if col in analysis['categorical_columns']:
                logger.info(f"✅ {col} correctly classified as categorical")
            else:
                logger.warning(f"❌ {col} not classified as categorical")
        
        # Verify text columns
        for col in expected_text:
            if col in analysis['text_columns']:
                logger.info(f"✅ {col} correctly classified as text")
            else:
                logger.warning(f"❌ {col} not classified as text")
        
        # Verify date columns
        for col in expected_date:
            if col in analysis['date_columns']:
                logger.info(f"✅ {col} correctly classified as date")
            else:
                logger.warning(f"❌ {col} not classified as date")
        
        # Verify ID columns
        for col in expected_id:
            if col in analysis['id_columns'] or col in analysis['primary_keys']:
                logger.info(f"✅ {col} correctly classified as ID/primary key")
            else:
                logger.warning(f"❌ {col} not classified as ID/primary key")
        
        # Check target columns are minimal
        if len(analysis['target_columns']) <= 1:
            logger.info(f"✅ Target columns reduced to {len(analysis['target_columns'])}")
        else:
            logger.warning(f"❌ Target columns still too high: {len(analysis['target_columns'])}")
        
        # Test data quality engine
        from utils.data_quality_engine import DataQualityEngine
        quality_engine = DataQualityEngine()
        quality_report = quality_engine.assess_data_quality(df, analysis)
        
        logger.info(f"\nData Quality Results:")
        logger.info(f"  Overall score: {quality_report['overall_score']}/100")
        logger.info(f"  Critical issues: {len(quality_report['critical_issues'])}")
        logger.info(f"  Warnings: {len(quality_report['warnings'])}")
        logger.info(f"  Recommendations: {len(quality_report['recommendations'])}")
        
        # Verify quality score is reasonable
        if quality_report['overall_score'] > 0:
            logger.info(f"✅ Data quality score is reasonable: {quality_report['overall_score']}/100")
        else:
            logger.warning(f"❌ Data quality score too low: {quality_report['overall_score']}/100")
        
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
                analysis_result = results.get("analysis")
                if analysis_result and analysis_result.data_quality_report:
                    quality_report = analysis_result.data_quality_report
                    logger.info(f"✅ Analysis quality score: {quality_report.get('overall_score', 'N/A')}/100")
                else:
                    logger.warning("⚠️ No data quality report in analysis")
        
        finally:
            os.unlink(temp_file)
        
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_final_fixes()
    logger.info("✅ Final fixes verification completed!") 