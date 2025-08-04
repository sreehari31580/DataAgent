#!/usr/bin/env python3
"""
Quick test script to verify error fixes work correctly.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from agents.analyser import AnalyserAgent
from agents.plotter import PlotAgent
import logging
import tempfile

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def test_empty_dataset():
    """Test empty dataset handling."""
    print("🔍 Testing: Empty Dataset Handling")
    print("=" * 50)
    
    # Create empty CSV with headers
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write("column1,column2,column3\n")  # Headers only
        temp_file = f.name
    
    try:
        # Test AnalyserAgent
        print("\n📊 Testing AnalyserAgent with empty dataset:")
        analyser = AnalyserAgent()
        result = analyser.analyze_data(temp_file)
        
        if result.error:
            print(f"❌ AnalyserAgent Error: {result.error}")
        else:
            print(f"✅ AnalyserAgent Success: {result.analysis_summary.get('dataset_overview', {}).get('data_quality_score', 'N/A')}")
        
        # Test PlotAgent
        print("\n🎨 Testing PlotAgent with empty dataset:")
        plotter = PlotAgent()
        result = plotter.create_plots(temp_file)
        
        if result.error:
            print(f"❌ PlotAgent Error: {result.error}")
        else:
            print(f"✅ PlotAgent Success: {result.plot_summary.get('plot_overview', {}).get('total_plots_created', 'N/A')}")
            
    except Exception as e:
        print(f"❌ Unexpected Error: {str(e)}")
    finally:
        if os.path.exists(temp_file):
            os.unlink(temp_file)

def test_single_column():
    """Test single column dataset handling."""
    print("\n🔍 Testing: Single Column Dataset Handling")
    print("=" * 50)
    
    # Create single column dataset
    single_col_df = pd.DataFrame({'id': range(10)})
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        single_col_df.to_csv(f.name, index=False)
        temp_file = f.name
    
    try:
        # Test AnalyserAgent
        print("\n📊 Testing AnalyserAgent with single column:")
        analyser = AnalyserAgent()
        result = analyser.analyze_data(temp_file)
        
        if result.error:
            print(f"❌ AnalyserAgent Error: {result.error}")
        else:
            print(f"✅ AnalyserAgent Success: {result.analysis_summary.get('dataset_overview', {}).get('data_quality_score', 'N/A')}")
        
        # Test PlotAgent
        print("\n🎨 Testing PlotAgent with single column:")
        plotter = PlotAgent()
        result = plotter.create_plots(temp_file)
        
        if result.error:
            print(f"❌ PlotAgent Error: {result.error}")
        else:
            print(f"✅ PlotAgent Success: {result.plot_summary.get('plot_overview', {}).get('total_plots_created', 'N/A')}")
            
    except Exception as e:
        print(f"❌ Unexpected Error: {str(e)}")
    finally:
        if os.path.exists(temp_file):
            os.unlink(temp_file)

def test_normal_dataset():
    """Test normal dataset to ensure nothing broke."""
    print("\n🔍 Testing: Normal Dataset (Sanity Check)")
    print("=" * 50)
    
    # Create normal dataset
    normal_df = pd.DataFrame({
        'id': range(1, 11),
        'name': [f'Item_{i}' for i in range(1, 11)],
        'value': np.random.randint(10, 100, 10),
        'category': np.random.choice(['A', 'B', 'C'], 10)
    })
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        normal_df.to_csv(f.name, index=False)
        temp_file = f.name
    
    try:
        # Test AnalyserAgent
        print("\n📊 Testing AnalyserAgent with normal dataset:")
        analyser = AnalyserAgent()
        result = analyser.analyze_data(temp_file)
        
        if result.error:
            print(f"❌ AnalyserAgent Error: {result.error}")
        else:
            print(f"✅ AnalyserAgent Success: {result.analysis_summary.get('dataset_overview', {}).get('data_quality_score', 'N/A')}")
        
        # Test PlotAgent
        print("\n🎨 Testing PlotAgent with normal dataset:")
        plotter = PlotAgent()
        result = plotter.create_plots(temp_file)
        
        if result.error:
            print(f"❌ PlotAgent Error: {result.error}")
        else:
            print(f"✅ PlotAgent Success: {result.plot_summary.get('plot_overview', {}).get('total_plots_created', 'N/A')}")
            
    except Exception as e:
        print(f"❌ Unexpected Error: {str(e)}")
    finally:
        if os.path.exists(temp_file):
            os.unlink(temp_file)

if __name__ == "__main__":
    print("🚀 Error Fix Verification Test Suite")
    print("=" * 60)
    
    test_empty_dataset()
    test_single_column()
    test_normal_dataset()
    
    print("\n🎉 Error fix verification completed!") 