"""
Debug script to analyze column classification issues.
"""

import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def debug_column_analysis():
    logger.info("Debugging column analysis issues...")
    
    # Load your actual data
    try:
        df = pd.read_csv(r"C:\Users\91892\Downloads\test_data.csv")
        logger.info(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
        logger.info(f"Columns: {list(df.columns)}")
        logger.info(f"Data types: {df.dtypes.to_dict()}")
        
        # Show sample data
        logger.info("\nSample data:")
        logger.info(df.head())
        
        from utils.column_analyzer import ColumnAnalyzer
        analyzer = ColumnAnalyzer()
        
        # Analyze columns
        analysis = analyzer.analyze_columns(df)
        
        logger.info("\nColumn Analysis Results:")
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
        
        # Debug specific columns
        logger.info("\nDebugging specific columns:")
        for col in df.columns:
            col_lower = col.lower()
            dtype = df[col].dtype
            
            logger.info(f"\n  Column: {col} (dtype: {dtype})")
            logger.info(f"    Sample values: {df[col].dropna().head(3).tolist()}")
            logger.info(f"    Unique ratio: {df[col].nunique() / len(df[col]):.2f}")
            logger.info(f"    Null ratio: {df[col].isnull().sum() / len(df[col]):.2f}")
            
            # Check if it's being classified as currency
            if col in analysis['currency_columns']:
                logger.info(f"    -> Classified as CURRENCY")
            if col in analysis['target_columns']:
                logger.info(f"    -> Classified as TARGET")
            if col in analysis['primary_keys']:
                logger.info(f"    -> Classified as PRIMARY KEY")
            if col in analysis['feature_columns']:
                logger.info(f"    -> Classified as FEATURE")
        
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_column_analysis() 