#!/usr/bin/env python3
"""
Quick test script to verify PlotAgent fixes work correctly.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from agents.plotter import PlotAgent
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def create_test_data():
    """Create test datasets to verify PlotAgent functionality."""
    
    # Test 1: Employee data (should work)
    employee_data = {
        'employee_id': range(1, 21),
        'name': [f'Employee_{i}' for i in range(1, 21)],
        'age': np.random.randint(25, 65, 20),
        'salary': np.random.randint(30000, 120000, 20),
        'department': np.random.choice(['IT', 'HR', 'Sales', 'Marketing'], 20),
        'hire_date': pd.date_range('2020-01-01', periods=20, freq='M'),
        'performance_score': np.random.uniform(3.0, 5.0, 20),
        'comments': [f'Comment for employee {i}' for i in range(1, 21)]
    }
    
    # Test 2: Sensor data (was failing before)
    sensor_data = {
        'sensor_id': range(1, 101),
        'timestamp': pd.date_range('2024-01-01', periods=100, freq='H'),
        'temperature': np.random.normal(25, 5, 100),
        'humidity': np.random.uniform(30, 80, 100),
        'pressure': np.random.normal(1013, 10, 100),
        'status': np.random.choice(['Active', 'Inactive', 'Maintenance'], 100),
        'location': np.random.choice(['Building A', 'Building B', 'Building C'], 100),
        'maintenance_notes': [f'Note for sensor {i}' for i in range(1, 101)]
    }
    
    return employee_data, sensor_data

def test_plotter():
    """Test the PlotAgent with different datasets."""
    
    print("🧪 Testing PlotAgent Fixes...")
    print("=" * 50)
    
    # Create test data
    employee_data, sensor_data = create_test_data()
    
    # Initialize PlotAgent
    plotter = PlotAgent()
    
    # Test datasets
    test_datasets = [
        ("employee", pd.DataFrame(employee_data)),
        ("sensor", pd.DataFrame(sensor_data))
    ]
    
    for dataset_name, df in test_datasets:
        print(f"\n📊 Testing: {dataset_name.upper()} Dataset")
        print("-" * 30)
        
        # Save to temporary file
        temp_file = f"temp_{dataset_name}.csv"
        df.to_csv(temp_file, index=False)
        
        try:
            # Test plot creation
            result = plotter.create_plots(temp_file)
            
            if result.error:
                print(f"❌ Error: {result.error}")
            else:
                print(f"✅ Success! Execution time: {result.execution_time:.2f}s")
                print(f"📈 Plots created: {result.plot_summary.get('plot_overview', {}).get('total_plots_created', 0)}")
                print(f"📋 Column analysis: {len(result.column_analysis.get('id_columns', []))} IDs, "
                      f"{len(result.column_analysis.get('numeric_columns', []))} numeric, "
                      f"{len(result.column_analysis.get('categorical_columns', []))} categorical")
                
        except Exception as e:
            print(f"❌ Exception: {str(e)}")
            import traceback
            traceback.print_exc()
        
        finally:
            # Clean up
            if os.path.exists(temp_file):
                os.remove(temp_file)
    
    print("\n🎉 PlotAgent test completed!")

if __name__ == "__main__":
    test_plotter() 