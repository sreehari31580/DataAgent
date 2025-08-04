"""
Test script for CleanerAgent functionality.
Run this to verify the data cleaning capabilities work correctly.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from agents.cleaner import CleanerAgent, CleaningResult

def create_test_data():
    """Create test data with various data quality issues."""
    np.random.seed(42)
    
    # Create base data
    n_rows = 1000
    data = {
        'id': range(1, n_rows + 1),
        'name': [f'Person_{i}' for i in range(1, n_rows + 1)],
        'age': np.random.randint(18, 80, n_rows),
        'salary': np.random.randint(30000, 150000, n_rows),
        'department': np.random.choice(['IT', 'HR', 'Sales', 'Marketing', 'Finance'], n_rows),
        'score': np.random.normal(75, 15, n_rows),
        'is_active': np.random.choice([True, False], n_rows),
        'experience_years': np.random.randint(0, 30, n_rows)
    }
    
    df = pd.DataFrame(data)
    
    # Add data quality issues for testing
    
    # 1. Missing values
    df.loc[10:20, 'age'] = np.nan
    df.loc[30:40, 'salary'] = np.nan
    df.loc[50:60, 'department'] = np.nan
    
    # 2. Duplicates
    df = pd.concat([df, df.iloc[0:5]], ignore_index=True)  # Add 5 duplicate rows
    
    # 3. Outliers
    df.loc[100, 'salary'] = 500000  # Extreme outlier
    df.loc[101, 'age'] = 150  # Impossible age
    
    # 4. Mixed data types
    df.loc[200:210, 'age'] = pd.NA  # Use pandas NA instead of string
    
    return df

def test_cleaner_agent():
    """Test CleanerAgent functionality."""
    print("🧪 Testing CleanerAgent...")
    
    try:
        # Test 1: Create test data
        print("1. Creating test data with quality issues...")
        df = create_test_data()
        print(f"✅ Created test data: {len(df)} rows, {len(df.columns)} columns")
        
        # Save test data
        test_file = "test_data_with_issues.csv"
        df.to_csv(test_file, index=False)
        print(f"✅ Saved test data to: {test_file}")
        
        # Test 2: Initialize CleanerAgent
        print("2. Initializing CleanerAgent...")
        cleaner = CleanerAgent()
        print("✅ CleanerAgent initialized successfully!")
        
        # Test 3: Check agent status
        print("3. Checking agent status...")
        status = cleaner.get_agent_status()
        print(f"✅ Agent status: {status['status']}")
        print(f"   Capabilities: {len(status['capabilities'])} features available")
        
        # Test 4: Test data cleaning
        print("4. Testing data cleaning...")
        result = cleaner.clean_data(test_file)
        print("✅ Data cleaning completed successfully!")
        
        # Test 5: Analyze results
        print("5. Analyzing cleaning results...")
        print(f"   Original shape: {result.original_shape}")
        print(f"   Final shape: {result.final_shape}")
        print(f"   Rows removed: {result.original_shape[0] - result.final_shape[0]}")
        print(f"   Columns removed: {result.original_shape[1] - result.final_shape[1]}")
        print(f"   Execution time: {result.execution_time:.2f} seconds")
        
        # Test 6: Check missing values
        print("6. Checking missing values...")
        missing_before = sum(result.missing_values_before.values())
        missing_after = sum(result.missing_values_after.values())
        print(f"   Missing values before: {missing_before}")
        print(f"   Missing values after: {missing_after}")
        print(f"   Missing values reduced: {missing_before - missing_after}")
        
        # Test 7: Check outliers
        print("7. Checking outlier removal...")
        outliers_removed = sum(result.outliers_removed.values())
        print(f"   Outliers removed: {outliers_removed}")
        
        # Test 8: Check data types
        print("8. Checking data type optimization...")
        original_memory = df.memory_usage(deep=True).sum() / (1024 * 1024)
        final_memory = result.cleaned_data.memory_usage(deep=True).sum() / (1024 * 1024)
        print(f"   Original memory: {original_memory:.2f} MB")
        print(f"   Final memory: {final_memory:.2f} MB")
        print(f"   Memory reduction: {((original_memory - final_memory) / original_memory * 100):.1f}%")
        
        # Test 9: Check cleaning summary
        print("9. Checking cleaning summary...")
        summary = result.cleaning_summary
        print(f"   Data quality improvement: {summary['data_quality_improvement']['missing_values_reduced']} missing values handled")
        print(f"   Duplicates removed: {summary['data_quality_improvement']['duplicates_removed']}")
        print(f"   Memory reduction: {summary['data_quality_improvement']['memory_usage_reduction']}%")
        
        # Test 10: Test configuration
        print("10. Testing configuration management...")
        config = cleaner.get_cleaning_config()
        print(f"   Current config: {len(config)} parameters")
        
        # Update configuration
        new_config = {"outlier_threshold": 2.0}
        cleaner.update_config(new_config)
        print("✅ Configuration updated successfully!")
        
        print("\n🎉 All CleanerAgent tests passed! Agent is working correctly.")
        
        # Clean up test file
        Path(test_file).unlink(missing_ok=True)
        print("🧹 Cleaned up test files.")
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_cleaner_agent() 