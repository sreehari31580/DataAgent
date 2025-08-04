"""
Test script for enhanced AnalyserAgent and PlotAgent with intelligent column handling.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import tempfile
import os
from agents.analyser import AnalyserAgent
from agents.plotter import PlotAgent

def create_test_datasets():
    """Create various test datasets to test the enhanced agents."""
    datasets = {}
    
    # 1. Employee dataset (same as before)
    np.random.seed(42)
    n_employees = 20
    
    employee_data = {
        'employee_id': range(1001, 1001 + n_employees),
        'name': [f'Employee_{i}' for i in range(n_employees)],
        'age': np.random.randint(22, 65, n_employees),
        'salary': np.random.randint(30000, 120000, n_employees),
        'department': np.random.choice(['IT', 'HR', 'Finance', 'Marketing'], n_employees),
        'hire_date': [(datetime.now() - timedelta(days=np.random.randint(100, 2000))).strftime('%Y-%m-%d') for _ in range(n_employees)],
        'performance_score': np.random.uniform(1.0, 5.0, n_employees),
        'comments': [f'Comment for employee {i}' for i in range(n_employees)]
    }
    
    # Add some missing values and outliers
    # Convert to DataFrame first, then add NaN values
    df_employee = pd.DataFrame(employee_data)
    df_employee.loc[5, 'age'] = np.nan
    df_employee.loc[8, 'salary'] = np.nan
    df_employee.loc[12, 'hire_date'] = np.nan
    df_employee.loc[15, 'performance_score'] = np.nan
    df_employee.loc[3, 'comments'] = np.nan
    
    # Add outliers
    df_employee.loc[0, 'age'] = 120  # Extreme age
    df_employee.loc[1, 'salary'] = 200000  # Extreme salary
    
    datasets['employee'] = df_employee
    
    # 2. E-commerce dataset
    n_orders = 50
    ecommerce_data = {
        'order_id': range(10001, 10001 + n_orders),
        'customer_id': np.random.randint(1000, 9999, n_orders),
        'product_name': np.random.choice(['Laptop', 'Phone', 'Tablet', 'Headphones', 'Mouse'], n_orders),
        'price': np.random.uniform(50, 2000, n_orders),
        'quantity': np.random.randint(1, 10, n_orders),
        'order_date': [(datetime.now() - timedelta(days=np.random.randint(1, 365))).strftime('%Y-%m-%d') for _ in range(n_orders)],
        'customer_review': [f'Review for order {i}' for i in range(n_orders)],
        'is_premium': np.random.choice([True, False], n_orders)
    }
    
    # Add some missing values
    df_ecommerce = pd.DataFrame(ecommerce_data)
    df_ecommerce.loc[10, 'price'] = np.nan
    df_ecommerce.loc[15, 'customer_review'] = np.nan
    df_ecommerce.loc[20, 'is_premium'] = np.nan
    
    datasets['ecommerce'] = df_ecommerce
    
    # 3. Sensor dataset
    n_readings = 100
    sensor_data = {
        'sensor_id': range(1, n_readings + 1),
        'timestamp': [(datetime.now() - timedelta(minutes=i)) for i in range(n_readings)],
        'temperature': np.random.normal(25, 5, n_readings),
        'humidity': np.random.normal(60, 10, n_readings),
        'pressure': np.random.normal(1013, 50, n_readings),
        'status': np.random.choice(['normal', 'warning', 'error'], n_readings),
        'location': np.random.choice(['room_a', 'room_b', 'room_c'], n_readings),
        'maintenance_notes': [f'Maintenance note {i}' for i in range(n_readings)]
    }
    
    # Add some missing values and outliers
    df_sensor = pd.DataFrame(sensor_data)
    df_sensor.loc[25, 'temperature'] = np.nan
    df_sensor.loc[30, 'humidity'] = np.nan
    df_sensor.loc[40, 'maintenance_notes'] = np.nan
    
    # Add outliers
    df_sensor.loc[0, 'temperature'] = 100  # Extreme temperature
    df_sensor.loc[1, 'pressure'] = 2000  # Extreme pressure
    
    datasets['sensor'] = df_sensor
    
    return datasets

def test_enhanced_analyser():
    """Test the enhanced AnalyserAgent."""
    print("🧪 Testing Enhanced AnalyserAgent...")
    print("=" * 60)
    
    datasets = create_test_datasets()
    
    # Test different configurations
    configs = {
        "Default": {},
        "Conservative": {
            "correlation_threshold": 0.8,
            "max_categories_for_analysis": 10,
            "exclude_id_columns": True
        },
        "Aggressive": {
            "correlation_threshold": 0.5,
            "max_categories_for_analysis": 30,
            "exclude_id_columns": False
        }
    }
    
    for config_name, config in configs.items():
        print(f"\n📊 Testing: {config_name} Config")
        print("=" * 40)
        
        analyser = AnalyserAgent(config)
        
        for dataset_name, df in datasets.items():
            print(f"\n📁 Dataset: {dataset_name}")
            print(f"Original shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            print(f"Missing values: {df.isnull().sum().sum()}")
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
                df.to_csv(f.name, index=False)
                temp_file = f.name
            
            try:
                # Analyze data
                result = analyser.analyze_data(temp_file)
                
                if result.error:
                    print(f"❌ Error: {result.error}")
                else:
                    print(f"✅ Analysis completed successfully!")
                    print(f"Execution time: {result.execution_time:.2f}s")
                    
                    # Print key insights
                    print(f"\n📋 Column Analysis:")
                    print(f"   ID columns: {result.column_analysis['id_columns']}")
                    print(f"   Date columns: {result.column_analysis['date_columns']}")
                    print(f"   Text columns: {result.column_analysis['text_columns']}")
                    print(f"   Categorical columns: {result.column_analysis['categorical_columns']}")
                    print(f"   Numeric columns: {result.column_analysis['numeric_columns']}")
                    
                    print(f"\n📊 Analysis Summary:")
                    print(f"   Data quality score: {result.analysis_summary['dataset_overview']['data_quality_score']:.1f}/100")
                    print(f"   Numeric columns analyzed: {result.analysis_summary['key_insights']['numeric_columns_analyzed']}")
                    print(f"   Strong correlations found: {result.analysis_summary['key_insights']['strong_correlations_found']}")
                    print(f"   Top features: {result.analysis_summary['key_insights']['top_features']}")
                    
                    print(f"\n💡 Recommendations:")
                    for rec in result.analysis_summary['recommendations']:
                        print(f"   • {rec}")
                
            except Exception as e:
                print(f"❌ Error: {str(e)}")
            finally:
                # Clean up temporary file
                if os.path.exists(temp_file):
                    os.unlink(temp_file)

def test_enhanced_plotter():
    """Test the enhanced PlotAgent."""
    print("\n🎨 Testing Enhanced PlotAgent...")
    print("=" * 60)
    
    datasets = create_test_datasets()
    
    # Test different configurations
    configs = {
        "Default": {},
        "Interactive": {
            "interactive_plots": True,
            "max_categories_for_plot": 20
        },
        "Static": {
            "interactive_plots": False,
            "max_categories_for_plot": 10
        }
    }
    
    for config_name, config in configs.items():
        print(f"\n📊 Testing: {config_name} Config")
        print("=" * 40)
        
        plotter = PlotAgent(config)
        
        for dataset_name, df in datasets.items():
            print(f"\n📁 Dataset: {dataset_name}")
            print(f"Original shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            print(f"Missing values: {df.isnull().sum().sum()}")
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
                df.to_csv(f.name, index=False)
                temp_file = f.name
            
            try:
                # Create plots
                result = plotter.create_plots(temp_file)
                
                if result.error:
                    print(f"❌ Error: {result.error}")
                else:
                    print(f"✅ Plot creation completed successfully!")
                    print(f"Execution time: {result.execution_time:.2f}s")
                    
                    # Print key insights
                    print(f"\n📋 Column Analysis:")
                    print(f"   ID columns: {result.column_analysis['id_columns']}")
                    print(f"   Date columns: {result.column_analysis['date_columns']}")
                    print(f"   Text columns: {result.column_analysis['text_columns']}")
                    print(f"   Categorical columns: {result.column_analysis['categorical_columns']}")
                    print(f"   Numeric columns: {result.column_analysis['numeric_columns']}")
                    
                    print(f"\n📊 Plot Summary:")
                    print(f"   Total plots created: {result.plot_summary['plot_overview']['total_plots_created']}")
                    print(f"   Columns plotted: {result.plot_summary['plot_overview']['columns_plotted']}")
                    print(f"   Numeric columns: {result.plot_summary['plot_overview']['numeric_columns']}")
                    print(f"   Categorical columns: {result.plot_summary['plot_overview']['categorical_columns']}")
                    
                    print(f"\n📈 Plot Types:")
                    for plot_type, count in result.plot_summary['plot_types'].items():
                        print(f"   {plot_type}: {count}")
                    
                    print(f"\n💡 Visualization Insights:")
                    for insight in result.plot_summary['visualization_insights']:
                        print(f"   • {insight}")
                
            except Exception as e:
                print(f"❌ Error: {str(e)}")
            finally:
                # Clean up temporary file
                if os.path.exists(temp_file):
                    os.unlink(temp_file)

def test_edge_cases():
    """Test edge cases for both agents."""
    print("\n🔍 Testing Edge Cases...")
    print("=" * 60)
    
    # Test empty dataset
    print("\n📁 Testing: Empty Dataset")
    # Create a CSV with headers but no data
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write("column1,column2,column3\n")  # Headers only
        temp_file = f.name
    
    try:
        analyser = AnalyserAgent()
        result = analyser.analyze_data(temp_file)
        if result.error:
            print(f"Empty dataset test: {result.error}")
        else:
            print(f"Empty dataset test: Success - Empty dataset handled gracefully")
    except Exception as e:
        print(f"Empty dataset test: Error - {str(e)}")
    finally:
        if os.path.exists(temp_file):
            os.unlink(temp_file)
    
    # Test single column dataset
    print("\n📁 Testing: Single Column Dataset")
    single_col_df = pd.DataFrame({'id': range(10)})
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        single_col_df.to_csv(f.name, index=False)
        temp_file = f.name
    
    try:
        plotter = PlotAgent()
        result = plotter.create_plots(temp_file)
        if result.error:
            print(f"Single column test: {result.error}")
        else:
            print(f"Single column test: Success - Single column dataset handled gracefully")
    except Exception as e:
        print(f"Single column test: Error - {str(e)}")
    finally:
        if os.path.exists(temp_file):
            os.unlink(temp_file)

if __name__ == "__main__":
    print("🚀 Enhanced Analysis & Plotting Test Suite")
    print("=" * 60)
    
    # Test AnalyserAgent
    test_enhanced_analyser()
    
    # Test PlotAgent
    test_enhanced_plotter()
    
    # Test edge cases
    test_edge_cases()
    
    print("\n🎉 All Enhanced Analysis & Plotting tests completed!") 