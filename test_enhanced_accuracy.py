"""
Test Enhanced Accuracy Features
Tests the improved DataAgent with factually accurate LLM reporting.
"""

import pandas as pd
import tempfile
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_enhanced_accuracy():
    """Test that the enhanced DataAgent provides factually accurate reports."""
    logger.info("🎯 Testing Enhanced Accuracy Features...")
    
    # Create a realistic HR dataset with known values
    hr_data = pd.DataFrame({
        'employee_id': range(1, 21),
        'name': [f'Employee_{i}' for i in range(1, 21)],
        'age': [25, 30, 35, 28, 42, 38, 45, 32, 29, 41, 33, 27, 39, 36, 31, 44, 26, 37, 34, 40],
        'salary': [50000, 65000, 75000, 55000, 85000, 80000, 90000, 60000, 58000, 82000, 68000, 52000, 78000, 72000, 62000, 88000, 48000, 76000, 70000, 83000],
        'department': ['Engineering', 'Sales', 'Engineering', 'Marketing', 'HR', 'Sales', 'Engineering', 'Marketing', 'HR', 'Sales', 'Engineering', 'Marketing', 'HR', 'Sales', 'Engineering', 'Marketing', 'HR', 'Sales', 'Engineering', 'Marketing'],
        'performance_score': [4.2, 3.8, 4.5, 3.9, 4.1, 4.3, 4.0, 3.7, 4.4, 3.6, 4.1, 3.8, 4.2, 4.0, 3.9, 4.3, 3.5, 4.1, 4.0, 3.8],
        'hire_date': pd.date_range('2020-01-01', periods=20, freq='M')
    })
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        hr_data.to_csv(f.name, index=False)
        temp_file = f.name
    
    try:
        # Test the complete workflow
        from agents.manager import ManagerAgent
        manager = ManagerAgent()
        results = manager.orchestrate_workflow(temp_file, "Testing enhanced accuracy features")
        
        if results.get("errors"):
            logger.error(f"❌ Workflow failed: {results['errors']}")
            return
        
        logger.info("✅ Workflow completed successfully")
        
        # Check raw stats capture
        cleaning_result = results.get("cleaning")
        if cleaning_result and cleaning_result.raw_stats:
            logger.info("✅ Raw stats captured:")
            for col, stats in cleaning_result.raw_stats.items():
                logger.info(f"  {col}: mean={stats.get('mean', 0):.2f}, median={stats.get('50%', 0):.2f}")
        
        # Check categorical summaries
        if cleaning_result and cleaning_result.categorical_summaries:
            logger.info("✅ Categorical summaries captured:")
            for col, summary in cleaning_result.categorical_summaries.items():
                logger.info(f"  {col}: {summary}")
        
        # Check data-driven insights
        analysis_result = results.get("analysis")
        if analysis_result and analysis_result.data_driven_insights:
            insights = analysis_result.data_driven_insights
            logger.info("✅ Data-driven insights captured:")
            
            if insights.get('pay_disparity'):
                pay_data = insights['pay_disparity']
                logger.info(f"  Pay disparity: {pay_data.get('max_disparity_pct', 0):.1f}%")
                logger.info(f"  Overall median: ${pay_data.get('overall_median', 0):,.0f}")
            
            if insights.get('performance_insights'):
                perf = insights['performance_insights']
                logger.info(f"  Performance: {perf.get('mean_performance', 0):.1f} avg")
                logger.info(f"  High performers: {perf.get('high_performers', 0)}")
        
        # Check LLM report
        llm_report = results.get("llm_report")
        if llm_report and not llm_report.error:
            logger.info("✅ LLM Report generated:")
            logger.info(f"  Summary: {llm_report.summary[:300]}...")
            
            # Check for factual accuracy indicators
            summary_lower = llm_report.summary.lower()
            
            # Should mention actual numbers
            if any(word in summary_lower for word in ['50000', '65000', '75000', '85000']):
                logger.info("✅ LLM mentions actual salary numbers")
            else:
                logger.warning("⚠️ LLM may not be using actual salary numbers")
            
            # Should mention departments
            if any(word in summary_lower for word in ['engineering', 'sales', 'marketing', 'hr']):
                logger.info("✅ LLM mentions actual departments")
            else:
                logger.warning("⚠️ LLM may not be using actual department names")
            
            # Should mention performance scores
            if any(word in summary_lower for word in ['4.2', '4.5', '3.8', 'performance']):
                logger.info("✅ LLM mentions performance data")
            else:
                logger.warning("⚠️ LLM may not be using actual performance data")
                
        else:
            logger.error(f"❌ LLM report failed: {llm_report.error if llm_report else 'No report'}")
            
    finally:
        os.unlink(temp_file)

if __name__ == "__main__":
    test_enhanced_accuracy()
    logger.info("🎯 Enhanced accuracy test completed!") 