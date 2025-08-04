"""
Test script for the enhanced CleanerAgent with ColumnAnalyzer integration.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.append(str(Path(__file__).parent))

from agents.cleaner import CleanerAgent

def create_test_datasets():
    """Create test datasets with various column types."""
    
    # Dataset 1: Employee data with dates and text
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
    
    # Add some missing values and outliers
    employee_df = pd.DataFrame(employee_data)
    employee_df.loc[0, 'age'] = np.nan
    employee_df.loc[1, 'salary'] = np.nan
    employee_df.loc[2, 'department'] = np.nan
    employee_df.loc[3, 'comments'] = np.nan
    employee_df.loc[4, 'age'] = 120  # Outlier
    employee_df.loc[0, 'salary'] = 200000  # Outlier
    
    return {
        'employee': employee_df
    }

def test_enhanced_cleaner():
    """Test the enhanced CleanerAgent."""
    print("🧪 Testing Enhanced CleanerAgent...")
    
    # Create test datasets
    datasets = create_test_datasets()
    
    # Test different configurations
    configs = [
        {
            "name": "Default Config",
            "config": {}
        },
        {
            "name": "Aggressive Config",
            "config": {
                "id_column_handling": "drop",
                "outlier_strategy": "cap",
                "encoding_strategy": "onehot",
                "scaling_strategy": "standard"
            }
        },
        {
            "name": "Conservative Config",
            "config": {
                "id_column_handling": "preserve",
                "outlier_strategy": "remove",
                "encoding_strategy": "label",
                "scaling_strategy": "none"
            }
        }
    ]
    
    for config_info in configs:
        print(f"\n{'='*60}")
        print(f"📊 Testing: {config_info['name']}")
        print(f"{'='*60}")
        
        # Initialize agent with config
        agent = CleanerAgent(config=config_info['config'])
        
        for dataset_name, df in datasets.items():
            print(f"\n📁 Dataset: {dataset_name}")
            print(f"Original shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            print(f"Missing values: {df.isnull().sum().sum()}")
            
            # Save to temporary file
            temp_file = f"temp_{dataset_name}.csv"
            df.to_csv(temp_file, index=False)
            
            try:
                # Run cleaning
                result = agent.clean_data(temp_file)
                
                if result.error:
                    print(f"❌ Error: {result.error}")
                else:
                    print(f"✅ Cleaning completed successfully!")
                    print(f"Original shape: {result.original_shape}")
                    print(f"Final shape: {result.final_shape}")
                    print(f"Rows removed: {result.original_shape[0] - result.final_shape[0]}")
                    print(f"Columns removed: {result.original_shape[1] - result.final_shape[1]}")
                    print(f"Execution time: {result.execution_time:.2f}s")
                    
                    # Show column analysis
                    analysis = result.column_analysis
                    print(f"\n📋 Column Analysis:")
                    print(f"   ID columns: {analysis['id_columns']}")
                    print(f"   Date columns: {analysis['date_columns']}")
                    print(f"   Text columns: {analysis['text_columns']}")
                    print(f"   Categorical columns: {analysis['categorical_columns']}")
                    print(f"   Numeric columns: {analysis['numeric_columns']}")
                    
                    # Show cleaning summary
                    summary = result.cleaning_summary
                    print(f"\n🧹 Cleaning Summary:")
                    print(f"   Feature engineering applied: {summary['feature_engineering_applied']}")
                    print(f"   Text preservation: {summary['text_preservation']}")
                    print(f"   Column types processed: {summary['column_types']}")
                    
                    # Show sample of cleaned data
                    print(f"\n📊 Sample of cleaned data:")
                    print(result.cleaned_data.head())
                    print(f"Final columns: {list(result.cleaned_data.columns)}")
                
            except Exception as e:
                print(f"❌ Test failed: {str(e)}")
            
            finally:
                # Clean up temp file
                import os
                if os.path.exists(temp_file):
                    os.remove(temp_file)

def test_edge_cases():
    """Test edge cases and special scenarios."""
    print(f"\n{'='*60}")
    print("🔍 Testing Edge Cases")
    print(f"{'='*60}")
    
    # Test with empty dataset
    empty_df = pd.DataFrame()
    empty_file = "temp_empty.csv"
    empty_df.to_csv(empty_file, index=False)
    
    agent = CleanerAgent()
    try:
        result = agent.clean_data(empty_file)
        print(f"Empty dataset test: {result.error if result.error else 'Success'}")
    except Exception as e:
        print(f"Empty dataset test failed: {str(e)}")
    finally:
        import os
        if os.path.exists(empty_file):
            os.remove(empty_file)
    
    # Test with single column dataset
    single_col_df = pd.DataFrame({'id': [1, 2, 3, 4, 5]})
    single_file = "temp_single.csv"
    single_col_df.to_csv(single_file, index=False)
    
    try:
        result = agent.clean_data(single_file)
        print(f"Single column test: {result.error if result.error else 'Success'}")
    except Exception as e:
        print(f"Single column test failed: {str(e)}")
    finally:
        import os
        if os.path.exists(single_file):
            os.remove(single_file)

if __name__ == "__main__":
    test_enhanced_cleaner()
    test_edge_cases()
    print(f"\n🎉 All Enhanced CleanerAgent tests completed!") 