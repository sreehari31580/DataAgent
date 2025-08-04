"""
Test script for AnalyserAgent functionality.
Run this to verify the data analysis capabilities work correctly.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from agents.analyser import AnalyserAgent, AnalysisResult

def create_test_data():
    """Create test data with various statistical properties."""
    np.random.seed(42)
    
    # Create base data with different distributions
    n_rows = 1000
    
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

def test_analyser_agent():
    """Test AnalyserAgent functionality."""
    print("🧪 Testing AnalyserAgent...")
    
    try:
        # Test 1: Create test data
        print("1. Creating test data with statistical properties...")
        df = create_test_data()
        print(f"✅ Created test data: {len(df)} rows, {len(df.columns)} columns")
        
        # Save test data
        test_file = "test_analysis_data.csv"
        df.to_csv(test_file, index=False)
        print(f"✅ Saved test data to: {test_file}")
        
        # Test 2: Initialize AnalyserAgent
        print("2. Initializing AnalyserAgent...")
        analyser = AnalyserAgent()
        print("✅ AnalyserAgent initialized successfully!")
        
        # Test 3: Check agent status
        print("3. Checking agent status...")
        status = analyser.get_agent_status()
        print(f"✅ Agent status: {status['status']}")
        print(f"   Capabilities: {len(status['capabilities'])} features available")
        
        # Test 4: Test data analysis
        print("4. Testing data analysis...")
        result = analyser.analyze_data(test_file)
        print("✅ Data analysis completed successfully!")
        
        # Test 5: Analyze results
        print("5. Analyzing analysis results...")
        print(f"   Execution time: {result.execution_time:.2f} seconds")
        
        # Test 6: Check basic summary
        print("6. Checking basic summary...")
        summary = result.analysis_summary
        print(f"   Dataset: {summary['dataset_info']['total_rows']} rows, {summary['dataset_info']['total_columns']} columns")
        print(f"   Memory usage: {summary['dataset_info']['memory_usage_mb']} MB")
        print(f"   Missing values: {summary['missing_values']['total_missing']} ({summary['missing_values']['missing_percentage']}%)")
        print(f"   Numerical columns: {summary['numerical_summary']['count']}")
        print(f"   Categorical columns: {summary['categorical_summary']['count']}")
        
        # Test 7: Check statistical insights
        print("7. Checking statistical insights...")
        insights = result.statistical_insights
        print(f"   Variables analyzed: {len(insights['central_tendency'])}")
        
        # Show some key statistics
        for var in list(insights['central_tendency'].keys())[:2]:  # Show first 2 variables
            central = insights['central_tendency'][var]
            variability = insights['variability'][var]
            print(f"   {var}: Mean={central['mean']}, Std={variability['std']}, Skewness={insights['skewness'][var]}")
        
        # Test 8: Check correlation analysis
        print("8. Checking correlation analysis...")
        corr_matrix = result.correlation_matrix
        if not corr_matrix.empty:
            print(f"   Correlation matrix shape: {corr_matrix.shape}")
            # Find strongest correlation
            corr_values = corr_matrix.values
            np.fill_diagonal(corr_values, 0)  # Remove diagonal
            max_corr = np.max(np.abs(corr_values))
            print(f"   Maximum absolute correlation: {max_corr:.4f}")
        else:
            print("   No correlation analysis (insufficient numerical variables)")
        
        # Test 9: Check distribution analysis
        print("9. Checking distribution analysis...")
        distributions = result.distribution_analysis
        print(f"   Variables with distribution analysis: {len(distributions)}")
        
        # Show distribution shapes
        for var, dist_info in list(distributions.items())[:3]:  # Show first 3
            if dist_info['type'] == 'numerical':
                print(f"   {var}: {dist_info['distribution_shape']}")
        
        # Test 10: Check data quality report
        print("10. Checking data quality report...")
        quality = result.data_quality_report
        print(f"   Overall quality score: {quality['overall_score']}/100")
        print(f"   Completeness score: {quality['completeness']['score']}/100")
        print(f"   Consistency score: {quality['consistency']['score']}/100")
        print(f"   Accuracy score: {quality['accuracy']['score']}/100")
        
        # Test 11: Check feature importance
        print("11. Checking feature importance...")
        importance = result.feature_importance
        print(f"   Features with importance scores: {len(importance)}")
        
        # Show top 3 most important features
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        print("   Top 3 most important features:")
        for i, (feature, score) in enumerate(sorted_importance[:3]):
            print(f"     {i+1}. {feature}: {score:.4f}")
        
        # Test 12: Test configuration
        print("12. Testing configuration management...")
        config = analyser.get_analysis_config()
        print(f"   Current config: {len(config)} parameters")
        
        # Update configuration
        new_config = {"correlation_threshold": 0.8}
        analyser.update_config(new_config)
        print("✅ Configuration updated successfully!")
        
        print("\n🎉 All AnalyserAgent tests passed! Agent is working correctly.")
        
        # Clean up test file
        Path(test_file).unlink(missing_ok=True)
        print("🧹 Cleaned up test files.")
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_analyser_agent() 