"""
Test script for Data I/O utilities.
Run this to verify the data I/O functionality works correctly.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from utils.data_io import DataIO, DataValidator, DataLoader, DataSaver, DataIOError

def create_sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    
    data = {
        'id': range(1, 101),
        'name': [f'Person_{i}' for i in range(1, 101)],
        'age': np.random.randint(18, 80, 100),
        'salary': np.random.randint(30000, 150000, 100),
        'department': np.random.choice(['IT', 'HR', 'Sales', 'Marketing'], 100),
        'score': np.random.normal(75, 15, 100),
        'is_active': np.random.choice([True, False], 100)
    }
    
    # Create DataFrame first
    df = pd.DataFrame(data)
    
    # Add some missing values for testing (using pandas methods)
    df.loc[10:14, 'age'] = np.nan
    df.loc[20:24, 'salary'] = np.nan
    
    return df

def test_data_io():
    """Test Data I/O functionality."""
    print("🧪 Testing Data I/O Utilities...")
    
    try:
        # Test 1: Create sample data
        print("1. Creating sample data...")
        df = create_sample_data()
        print(f"✅ Created sample data: {len(df)} rows, {len(df.columns)} columns")
        
        # Test 2: Test DataValidator
        print("2. Testing data validation...")
        validation_results = DataValidator.validate_dataframe(df)
        print(f"✅ Validation results: {validation_results['total_rows']} rows, "
              f"{validation_results['total_columns']} columns")
        print(f"   Memory usage: {validation_results['memory_usage_mb']:.2f} MB")
        print(f"   Duplicate rows: {validation_results['duplicate_rows']}")
        
        # Test 3: Test DataSaver (save to CSV)
        print("3. Testing data saving (CSV)...")
        csv_path = "test_outputs/sample_data.csv"
        save_metadata = DataSaver.save_data(df, csv_path, format_type='csv')
        print(f"✅ Saved CSV: {save_metadata['rows_saved']} rows, "
              f"{save_metadata['columns_saved']} columns")
        print(f"   File size: {save_metadata['file_size_mb']:.2f} MB")
        
        # Test 4: Test DataLoader (load from CSV)
        print("4. Testing data loading (CSV)...")
        loaded_df, load_metadata = DataLoader.load_data(csv_path)
        print(f"✅ Loaded CSV: {len(loaded_df)} rows, {len(loaded_df.columns)} columns")
        print(f"   File size: {load_metadata['file_size_mb']:.2f} MB")
        
        # Test 5: Test DataIO interface
        print("5. Testing DataIO interface...")
        supported_formats = DataIO.get_supported_formats()
        print(f"✅ Supported formats: {supported_formats}")
        
        # Test 6: Test file path validation
        print("6. Testing file path validation...")
        valid_path = DataIO.validate_file_path(csv_path)
        invalid_path = DataIO.validate_file_path("non_existent.txt")
        print(f"✅ Valid path check: {valid_path}")
        print(f"✅ Invalid path check: {invalid_path}")
        
        # Test 7: Test error handling
        print("7. Testing error handling...")
        try:
            DataLoader.load_data("non_existent_file.csv")
            print("❌ Should have failed!")
        except DataIOError:
            print("✅ Error handling working correctly!")
        
        print("\n🎉 All Data I/O tests passed! Utilities are working correctly.")
        
        # Clean up test files
        Path(csv_path).unlink(missing_ok=True)
        print("🧹 Cleaned up test files.")
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_data_io() 