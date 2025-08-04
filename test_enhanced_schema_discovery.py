"""
Test Enhanced Schema Discovery
Verifies the new extended type inference and column role identification features.
"""

import pandas as pd
import tempfile
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_enhanced_schema_discovery():
    logger.info("🔍 Testing Enhanced Schema Discovery...")
    
    # Create a comprehensive test dataset with various column types
    data = {
        # Primary keys
        'user_id': [1, 2, 3, 4, 5],
        'product_id': ['P001', 'P002', 'P003', 'P004', 'P005'],
        
        # Foreign keys
        'category_id': [1, 2, 1, 3, 2],
        'supplier_id': [101, 102, 101, 103, 102],
        
        # Target variables
        'target': [0, 1, 0, 1, 0],
        'label': ['spam', 'ham', 'spam', 'ham', 'spam'],
        
        # Currency columns
        'price': [29.99, 49.99, 19.99, 79.99, 39.99],
        'cost': [20.00, 35.00, 15.00, 60.00, 25.00],
        'revenue': [299.90, 499.90, 199.90, 799.90, 399.90],
        
        # Geographic columns
        'latitude': [40.7128, 34.0522, 41.8781, 29.7604, 37.7749],
        'longitude': [-74.0060, -118.2437, -87.6298, -95.3698, -122.4194],
        'city': ['New York', 'Los Angeles', 'Chicago', 'Houston', 'San Francisco'],
        
        # JSON columns
        'metadata': ['{"color": "red", "size": "M"}', '{"color": "blue", "size": "L"}', 
                    '{"color": "green", "size": "S"}', '{"color": "black", "size": "XL"}', 
                    '{"color": "white", "size": "M"}'],
        'config': ['{"enabled": true, "version": "1.0"}', '{"enabled": false, "version": "1.1"}',
                  '{"enabled": true, "version": "1.2"}', '{"enabled": false, "version": "1.0"}',
                  '{"enabled": true, "version": "1.3"}'],
        
        # Boolean columns
        'is_active': [True, False, True, False, True],
        'has_permission': ['yes', 'no', 'yes', 'no', 'yes'],
        'is_verified': [1, 0, 1, 0, 1],
        
        # Regular columns
        'name': ['Product A', 'Product B', 'Product C', 'Product D', 'Product E'],
        'category': ['Electronics', 'Clothing', 'Electronics', 'Books', 'Clothing'],
        'rating': [4.5, 3.8, 4.2, 4.7, 3.9],
        'quantity': [10, 25, 5, 15, 30],
        
        # Date columns
        'created_date': ['2023-01-15', '2023-02-20', '2023-01-30', '2023-03-10', '2023-02-05'],
        'updated_date': ['2023-06-15', '2023-07-20', '2023-06-30', '2023-08-10', '2023-07-05'],
        
        # Text columns
        'description': ['High-quality product with great features', 'Standard product for everyday use',
                       'Premium product with advanced features', 'Basic product for beginners',
                       'Professional grade product'],
        'comments': ['Great product!', 'Good value for money', 'Excellent quality', 'Satisfied customer', 'Highly recommended']
    }
    
    df = pd.DataFrame(data)
    
    # Save to temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df.to_csv(f.name, index=False)
        temp_file = f.name
    
    try:
        from utils.column_analyzer import ColumnAnalyzer
        analyzer = ColumnAnalyzer()
        
        # Test enhanced column analysis
        analysis = analyzer.analyze_columns(df)
        
        logger.info("✅ Enhanced Schema Discovery Results:")
        logger.info(f"  Primary Keys: {analysis['primary_keys']}")
        logger.info(f"  Foreign Keys: {analysis['foreign_keys']}")
        logger.info(f"  Target Columns: {analysis['target_columns']}")
        logger.info(f"  Currency Columns: {analysis['currency_columns']}")
        logger.info(f"  Geo Columns: {analysis['geo_columns']}")
        logger.info(f"  JSON Columns: {analysis['json_columns']}")
        logger.info(f"  Boolean Columns: {analysis['boolean_columns']}")
        logger.info(f"  Feature Columns: {analysis['feature_columns']}")
        
        # Assertions to verify enhanced detection
        assert len(analysis['primary_keys']) >= 2, "Should detect primary keys"
        assert len(analysis['foreign_keys']) >= 2, "Should detect foreign keys"
        assert len(analysis['target_columns']) >= 2, "Should detect target columns"
        assert len(analysis['currency_columns']) >= 3, "Should detect currency columns"
        assert len(analysis['geo_columns']) >= 3, "Should detect geo columns"
        assert len(analysis['json_columns']) >= 2, "Should detect JSON columns"
        assert len(analysis['boolean_columns']) >= 3, "Should detect boolean columns"
        
        logger.info("✅ All enhanced schema discovery features working correctly!")
        
        # Test domain inference
        domain = analyzer.infer_domain(df.columns.tolist())
        logger.info(f"  Inferred Domain: {domain}")
        
        # Test with ManagerAgent to ensure integration
        from agents.manager import ManagerAgent
        manager = ManagerAgent()
        results = manager.orchestrate_workflow(temp_file)
        
        if results.get("errors"):
            logger.error(f"❌ Workflow failed: {results['errors']}")
        else:
            logger.info("✅ Enhanced schema discovery integrated with workflow!")
            
    finally:
        os.unlink(temp_file)

if __name__ == "__main__":
    test_enhanced_schema_discovery()
    logger.info("🔍 Enhanced schema discovery test completed!") 