"""
Test script to verify column classification fixes.
"""

import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_column_fixes():
    logger.info("Testing column classification fixes...")
    
    # Load your actual data
    try:
        df = pd.read_csv(r"C:\Users\91892\Downloads\test_data.csv")
        logger.info(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
        
        from utils.column_analyzer import ColumnAnalyzer
        analyzer = ColumnAnalyzer()
        
        # Analyze columns
        analysis = analyzer.analyze_columns(df)
        
        logger.info("\nFixed Column Analysis Results:")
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
        
        # Verify fixes
        logger.info("\nVerifying fixes:")
        
        # Check if age is now numeric (not target)
        if 'age' in analysis['numeric_columns']:
            logger.info("✅ age correctly classified as numeric")
        else:
            logger.warning("❌ age not classified as numeric")
        
        # Check if department is now categorical (not target)
        if 'department' in analysis['categorical_columns']:
            logger.info("✅ department correctly classified as categorical")
        else:
            logger.warning("❌ department not classified as categorical")
        
        # Check if comments is now text (not target)
        if 'comments' in analysis['text_columns']:
            logger.info("✅ comments correctly classified as text")
        else:
            logger.warning("❌ comments not classified as text")
        
        # Check if performance_score is now numeric (not target)
        if 'performance_score' in analysis['numeric_columns']:
            logger.info("✅ performance_score correctly classified as numeric")
        else:
            logger.warning("❌ performance_score not classified as numeric")
        
        # Check if target columns are reduced
        if len(analysis['target_columns']) < 4:
            logger.info(f"✅ Target columns reduced from 4 to {len(analysis['target_columns'])}")
        else:
            logger.warning(f"❌ Target columns still too high: {len(analysis['target_columns'])}")
        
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
    test_column_fixes()
    logger.info("✅ Column classification fix verification completed!") 