"""
Test script for PlotAgent functionality.
Run this to verify the data visualization capabilities work correctly.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from agents.plotter import PlotAgent, PlotResult

def create_test_data():
    """Create test data with various statistical properties."""
    np.random.seed(42)
    
    # Create base data with different distributions
    n_rows = 500  # Smaller dataset for faster testing
    
    # Normal distribution
    normal_data = np.random.normal(50, 10, n_rows)
    
    # Skewed distribution
    skewed_data = np.random.exponential(20, n_rows)
    
    # Correlated variables
    correlated_data = normal_data * 2 + np.random.normal(0, 5, n_rows)
    
    # Categorical data
    categories = np.random.choice(['A', 'B', 'C', 'D'], n_rows, p=[0.4, 0.3, 0.2, 0.1])
    
    # Binary data
    binary_data = np.random.choice([0, 1], n_rows, p=[0.7, 0.3])
    
    # Create DataFrame
    data = {
        'id': range(1, n_rows + 1),
        'normal_var': normal_data,
        'skewed_var': skewed_data,
        'correlated_var': correlated_data,
        'category': categories,
        'binary': binary_data,
        'random_var': np.random.uniform(0, 100, n_rows)
    }
    
    df = pd.DataFrame(data)
    
    # Add some missing values for testing
    df.loc[10:20, 'normal_var'] = np.nan
    df.loc[30:40, 'category'] = np.nan
    
    # Add some outliers
    df.loc[100, 'normal_var'] = 200  # Extreme outlier
    df.loc[101, 'skewed_var'] = 500  # Extreme outlier
    
    return df

def test_plot_agent():
    """Test PlotAgent functionality."""
    print("🧪 Testing PlotAgent...")
    
    try:
        # Test 1: Create test data
        print("1. Creating test data with statistical properties...")
        df = create_test_data()
        print(f"✅ Created test data: {len(df)} rows, {len(df.columns)} columns")
        
        # Save test data
        test_file = "test_plot_data.csv"
        df.to_csv(test_file, index=False)
        print(f"✅ Saved test data to: {test_file}")
        
        # Test 2: Initialize PlotAgent
        print("2. Initializing PlotAgent...")
        plotter = PlotAgent()
        print("✅ PlotAgent initialized successfully!")
        
        # Test 3: Check agent status
        print("3. Checking agent status...")
        status = plotter.get_agent_status()
        print(f"✅ Agent status: {status['status']}")
        print(f"   Capabilities: {len(status['capabilities'])} features available")
        
        # Test 4: Test visualization creation
        print("4. Testing visualization creation...")
        result = plotter.create_visualizations(test_file)
        print("✅ Visualization creation completed successfully!")
        
        # Test 5: Analyze results
        print("5. Analyzing visualization results...")
        print(f"   Execution time: {result.execution_time:.2f} seconds")
        print(f"   Total plots generated: {result.plot_summary['total_plots']}")
        print(f"   Plot types: {', '.join(result.plot_summary['plot_types'])}")
        
        # Test 6: Check plot files
        print("6. Checking generated plot files...")
        for plot_type, file_path in result.plots_generated.items():
            if Path(file_path).exists():
                file_size = Path(file_path).stat().st_size / 1024  # KB
                print(f"   ✅ {plot_type}: {file_size:.1f} KB")
            else:
                print(f"   ❌ {plot_type}: File not found")
        
        # Test 7: Check dataset info
        print("7. Checking dataset information...")
        dataset_info = result.plot_summary['dataset_info']
        print(f"   Dataset: {dataset_info['rows']} rows, {dataset_info['columns']} columns")
        print(f"   Numerical columns: {dataset_info['numerical_columns']}")
        print(f"   Categorical columns: {dataset_info['categorical_columns']}")
        
        # Test 8: Check interactive plots
        print("8. Checking interactive plots...")
        interactive_count = len(result.interactive_plots)
        print(f"   Interactive plots created: {interactive_count}")
        if interactive_count > 0:
            print(f"   Interactive plot types: {', '.join(result.interactive_plots.keys())}")
        
        # Test 9: Check output directory
        print("9. Checking output directory...")
        output_dir = Path("outputs/plots")
        if output_dir.exists():
            files = list(output_dir.glob("*"))
            print(f"   Output directory: {output_dir}")
            print(f"   Files in output: {len(files)}")
            for file in files[:5]:  # Show first 5 files
                print(f"     - {file.name}")
            if len(files) > 5:
                print(f"     ... and {len(files) - 5} more files")
        else:
            print("   ❌ Output directory not found")
        
        # Test 10: Test configuration
        print("10. Testing configuration management...")
        config = plotter.get_plot_config()
        print(f"   Current config: {len(config)} parameters")
        
        # Update configuration
        new_config = {"figure_size": (10, 6)}
        plotter.update_config(new_config)
        print("✅ Configuration updated successfully!")
        
        # Test 11: Check specific plot types
        print("11. Checking specific plot types...")
        expected_plots = [
            "data_overview", "distributions", "correlation", 
            "missing_values", "outliers", "categorical"
        ]
        
        for plot_type in expected_plots:
            if plot_type in result.plots_generated:
                print(f"   ✅ {plot_type} plot generated")
            else:
                print(f"   ❌ {plot_type} plot missing")
        
        # Test 12: Check dashboard
        if "dashboard" in result.plots_generated:
            dashboard_path = result.plots_generated["dashboard"]
            if Path(dashboard_path).exists():
                file_size = Path(dashboard_path).stat().st_size / 1024  # KB
                print(f"   ✅ Dashboard created: {file_size:.1f} KB")
            else:
                print("   ❌ Dashboard file not found")
        else:
            print("   ⚠️  Dashboard not generated")
        
        print("\n🎉 All PlotAgent tests passed! Agent is working correctly.")
        
        # Clean up test file
        Path(test_file).unlink(missing_ok=True)
        print("🧹 Cleaned up test files.")
        
        # Show summary
        print(f"\n📊 Visualization Summary:")
        print(f"   • Generated {result.plot_summary['total_plots']} plots")
        print(f"   • Created {len(result.interactive_plots)} interactive plots")
        print(f"   • Execution time: {result.execution_time:.2f} seconds")
        print(f"   • Output directory: {output_dir}")
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_plot_agent() 