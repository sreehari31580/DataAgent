"""
Test script for ColumnAnalyzer - Verify intelligent column detection.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.append(str(Path(__file__).parent))

from utils.column_analyzer import ColumnAnalyzer

def create_test_datasets():
    """Create various test datasets to verify column detection."""
    
    # Dataset 1: Employee data (like your test data)
    employee_data = {
        'employee_id': [1001, 1002, 1003, 1004, 1005],
        'name': ['John', 'Jane', 'Bob', 'Alice', 'Charlie'],
        'age': [25, 30, 35, 28, 32],
        'salary': [50000, 60000, 70000, 55000, 65000],
        'department': ['IT', 'HR', 'IT', 'Finance', 'HR'],
        'hire_date': ['2020-01-15', '2019-03-20', '2018-11-10', '2021-06-01', '2020-09-15'],
        'performance_score': [4.2, 3.8, 4.5, 4.0, 3.9],
        'comments': ['Great team player', 'Needs improvement', 'Excellent work', 'Good progress', 'Meeting expectations']
    }
    
    # Dataset 2: E-commerce data
    ecommerce_data = {
        'order_id': ['ORD001', 'ORD002', 'ORD003', 'ORD004', 'ORD005'],
        'customer_id': ['CUST001', 'CUST002', 'CUST001', 'CUST003', 'CUST002'],
        'product_id': ['PROD001', 'PROD002', 'PROD003', 'PROD001', 'PROD004'],
        'order_date': ['2023-01-15', '2023-01-16', '2023-01-17', '2023-01-18', '2023-01-19'],
        'amount': [150.00, 75.50, 200.00, 150.00, 300.00],
        'quantity': [2, 1, 3, 2, 1],
        'category': ['Electronics', 'Clothing', 'Books', 'Electronics', 'Home'],
        'status': ['Delivered', 'Shipped', 'Processing', 'Delivered', 'Shipped'],
        'review_text': ['Great product!', 'Good quality', 'Excellent service', 'Fast delivery', 'Highly recommend']
    }
    
    # Dataset 3: Sensor data
    sensor_data = {
        'sensor_id': ['SENSOR001', 'SENSOR002', 'SENSOR003', 'SENSOR004', 'SENSOR005'],
        'timestamp': ['2023-01-01 10:00:00', '2023-01-01 10:01:00', '2023-01-01 10:02:00', 
                     '2023-01-01 10:03:00', '2023-01-01 10:04:00'],
        'temperature': [25.5, 25.6, 25.4, 25.7, 25.5],
        'humidity': [60.2, 60.5, 60.1, 60.8, 60.3],
        'pressure': [1013.2, 1013.5, 1013.1, 1013.8, 1013.4],
        'location': ['Room A', 'Room B', 'Room A', 'Room C', 'Room B'],
        'status': [True, True, False, True, True],
        'alert_message': ['Normal', 'Normal', 'High temperature detected', 'Normal', 'Normal']
    }
    
    return {
        'employee': pd.DataFrame(employee_data),
        'ecommerce': pd.DataFrame(ecommerce_data),
        'sensor': pd.DataFrame(sensor_data)
    }

def test_column_analyzer():
    """Test the ColumnAnalyzer with various datasets."""
    print("🧪 Testing ColumnAnalyzer...")
    
    # Create test datasets
    datasets = create_test_datasets()
    analyzer = ColumnAnalyzer()
    
    for dataset_name, df in datasets.items():
        print(f"\n{'='*60}")
        print(f"📊 Testing Dataset: {dataset_name.upper()}")
        print(f"{'='*60}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"Data types: {df.dtypes.to_dict()}")
        
        # Analyze columns
        analysis = analyzer.analyze_columns(df)
        
        # Display results
        print(f"\n📋 Column Analysis Results:")
        print(f"   ID columns: {analysis['id_columns']}")
        print(f"   Date columns: {analysis['date_columns']}")
        print(f"   Text columns: {analysis['text_columns']}")
        print(f"   Categorical columns: {analysis['categorical_columns']}")
        print(f"   Numeric columns: {analysis['numeric_columns']}")
        print(f"   Boolean columns: {analysis['boolean_columns']}")
        print(f"   Unknown columns: {analysis['unknown_columns']}")
        
        # Display recommendations
        print(f"\n💡 Recommendations:")
        for col, rec in analysis['recommendations'].items():
            print(f"   {col}: {rec['action']} - {rec['reason']}")
        
        # Display summary
        summary = analysis['summary']
        print(f"\n📈 Summary:")
        print(f"   Total columns: {summary['total_columns']}")
        print(f"   Analysis-ready columns: {summary['analysis_ready_columns']}")
        print(f"   Feature engineering needed: {summary['feature_engineering_needed']}")
        print(f"   Text processing needed: {summary['text_processing_needed']}")
        print(f"   ID columns present: {summary['id_columns_present']}")
        
        print(f"\n🎯 Summary Recommendations:")
        for rec in summary['recommendations']:
            print(f"   • {rec}")
        
        print(f"\n✅ Dataset {dataset_name} analysis completed!")

def test_edge_cases():
    """Test edge cases and special scenarios."""
    print(f"\n{'='*60}")
    print("🔍 Testing Edge Cases")
    print(f"{'='*60}")
    
    analyzer = ColumnAnalyzer()
    
    # Edge case 1: Mixed data types
    mixed_data = {
        'mixed_column': ['123', 'abc', '456', 'def', '789'],
        'numeric_strings': ['1.5', '2.3', '3.7', '4.1', '5.9'],
        'boolean_strings': ['true', 'false', 'yes', 'no', 'true'],
        'date_strings': ['2023-01-01', '2023-02-15', '2023-03-20', '2023-04-10', '2023-05-05']
    }
    
    df_mixed = pd.DataFrame(mixed_data)
    print(f"\n📊 Mixed Data Types Test:")
    print(f"Data: {df_mixed.head()}")
    
    analysis = analyzer.analyze_columns(df_mixed)
    print(f"Analysis: {analysis['recommendations']}")
    
    # Edge case 2: Empty dataset
    df_empty = pd.DataFrame()
    print(f"\n📊 Empty Dataset Test:")
    analysis_empty = analyzer.analyze_columns(df_empty)
    print(f"Analysis: {analysis_empty}")

if __name__ == "__main__":
    test_column_analyzer()
    test_edge_cases()
    print(f"\n🎉 All ColumnAnalyzer tests completed!") 