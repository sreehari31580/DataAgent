#!/usr/bin/env python3
"""
Universal Dataset Compatibility Test for DataAgent
Tests the system with various dataset types to ensure it works for ANY CSV file.
"""

import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path
import time

sys.path.append(str(Path(__file__).parent))

from agents.manager import ManagerAgent

def create_test_datasets():
    """Create various test datasets to verify universal compatibility."""
    
    datasets = {}
    
    # 1. Employee Dataset (Business/HR)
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
    datasets['employee'] = pd.DataFrame(employee_data)
    
    # 2. E-commerce Dataset (Sales/Retail)
    ecommerce_data = {
        'order_id': range(1, 51),
        'customer_id': np.random.randint(1000, 9999, 50),
        'product_name': np.random.choice(['Laptop', 'Phone', 'Tablet', 'Headphones', 'Mouse'], 50),
        'price': np.random.uniform(50, 2000, 50),
        'quantity': np.random.randint(1, 5, 50),
        'order_date': pd.date_range('2024-01-01', periods=50, freq='D'),
        'customer_review': [f'Review for order {i}' for i in range(1, 51)],
        'is_premium': np.random.choice([True, False], 50)
    }
    datasets['ecommerce'] = pd.DataFrame(ecommerce_data)
    
    # 3. Sensor Dataset (IoT/Technical)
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
    datasets['sensor'] = pd.DataFrame(sensor_data)
    
    # 4. Financial Dataset (Banking/Finance)
    financial_data = {
        'transaction_id': range(1, 31),
        'account_number': np.random.randint(100000, 999999, 30),
        'transaction_type': np.random.choice(['Deposit', 'Withdrawal', 'Transfer'], 30),
        'amount': np.random.uniform(10, 10000, 30),
        'balance': np.random.uniform(1000, 50000, 30),
        'transaction_date': pd.date_range('2024-01-01', periods=30, freq='D'),
        'merchant': [f'Merchant_{i}' for i in range(1, 31)],
        'is_fraudulent': np.random.choice([True, False], 30, p=[0.05, 0.95])
    }
    datasets['financial'] = pd.DataFrame(financial_data)
    
    # 5. Healthcare Dataset (Medical/Health)
    healthcare_data = {
        'patient_id': range(1, 41),
        'age': np.random.randint(18, 85, 40),
        'gender': np.random.choice(['M', 'F'], 40),
        'blood_pressure': np.random.randint(90, 180, 40),
        'heart_rate': np.random.randint(60, 100, 40),
        'temperature': np.random.uniform(36.5, 38.5, 40),
        'diagnosis': np.random.choice(['Healthy', 'Hypertension', 'Diabetes', 'Cardiac'], 40),
        'visit_date': pd.date_range('2024-01-01', periods=40, freq='D'),
        'notes': [f'Medical note for patient {i}' for i in range(1, 41)]
    }
    datasets['healthcare'] = pd.DataFrame(healthcare_data)
    
    return datasets

def test_universal_compatibility():
    """Test DataAgent with multiple dataset types."""
    
    print("🌍 DataAgent Universal Compatibility Test")
    print("=" * 60)
    print("Testing system with 5 different dataset types...")
    print()
    
    # Create test datasets
    datasets = create_test_datasets()
    
    # Initialize ManagerAgent
    manager = ManagerAgent(output_dir="outputs")
    
    results_summary = {
        'total_tests': 0,
        'successful_tests': 0,
        'failed_tests': 0,
        'dataset_results': {}
    }
    
    for dataset_name, df in datasets.items():
        print(f"📊 Testing: {dataset_name.upper()} Dataset")
        print("-" * 40)
        
        # Save dataset to temporary file
        temp_file = f"temp_{dataset_name}.csv"
        df.to_csv(temp_file, index=False)
        
        try:
            # Test the complete workflow
            start_time = time.time()
            results = manager.orchestrate_workflow(temp_file)
            total_time = time.time() - start_time
            
            # Check if all components worked
            success = all(results[key] is not None for key in ['cleaning', 'analysis', 'plots', 'llm_report'])
            no_errors = len(results.get('errors', [])) == 0
            
            if success and no_errors:
                print(f"✅ SUCCESS! Execution time: {total_time:.2f}s")
                results_summary['successful_tests'] += 1
                
                # Store detailed results
                results_summary['dataset_results'][dataset_name] = {
                    'success': True,
                    'execution_time': total_time,
                    'original_shape': df.shape,
                    'final_shape': results['cleaning'].final_shape if results['cleaning'] else None,
                    'data_quality': results['analysis'].data_quality_report.get('overall_score', 'N/A') if results['analysis'] else 'N/A',
                    'plots_created': results['plots'].plot_summary.get('plot_overview', {}).get('total_plots_created', 0) if results['plots'] else 0,
                    'llm_summary_length': len(results['llm_report'].summary) if results['llm_report'] else 0
                }
                
            else:
                print(f"❌ FAILED! Errors: {results.get('errors', [])}")
                results_summary['failed_tests'] += 1
                results_summary['dataset_results'][dataset_name] = {
                    'success': False,
                    'errors': results.get('errors', [])
                }
                
        except Exception as e:
            print(f"❌ EXCEPTION: {str(e)}")
            results_summary['failed_tests'] += 1
            results_summary['dataset_results'][dataset_name] = {
                'success': False,
                'exception': str(e)
            }
        
        finally:
            # Clean up
            if os.path.exists(temp_file):
                os.remove(temp_file)
        
        results_summary['total_tests'] += 1
        print()
    
    # Print comprehensive summary
    print("=" * 60)
    print("📋 UNIVERSAL COMPATIBILITY TEST RESULTS")
    print("=" * 60)
    
    success_rate = (results_summary['successful_tests'] / results_summary['total_tests']) * 100
    print(f"🎯 Overall Success Rate: {success_rate:.1f}% ({results_summary['successful_tests']}/{results_summary['total_tests']})")
    print()
    
    print("📊 Detailed Results:")
    for dataset_name, result in results_summary['dataset_results'].items():
        if result['success']:
            print(f"   ✅ {dataset_name.upper()}: {result['execution_time']:.2f}s, "
                  f"Quality: {result['data_quality']}/100, "
                  f"Plots: {result['plots_created']}, "
                  f"LLM: {result['llm_summary_length']} chars")
        else:
            print(f"   ❌ {dataset_name.upper()}: FAILED - {result.get('errors', result.get('exception', 'Unknown error'))}")
    
    print()
    print("🎉 Universal Compatibility Test Completed!")
    
    if success_rate >= 80:
        print("🚀 EXCELLENT! DataAgent is ready for production use with any dataset!")
    elif success_rate >= 60:
        print("⚠️  GOOD! Most datasets work, but some improvements needed.")
    else:
        print("❌ NEEDS WORK! Significant issues with dataset compatibility.")

if __name__ == "__main__":
    test_universal_compatibility() 