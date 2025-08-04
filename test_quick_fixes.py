"""
Quick Test for Critical Fixes
Tests the fixes for performance insights, pay disparity, and salary accuracy.
"""

import pandas as pd
import tempfile
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_critical_fixes():
    """Test the critical fixes for data-driven insights."""
    logger.info("🔧 Testing Critical Fixes...")
    
    # Create test data with known values
    test_data = pd.DataFrame({
        'employee_id': [1, 2, 3, 4, 5],
        'name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
        'age': [25, 30, 35, 28, 42],
        'salary': [50000, 65000, 75000, 55000, 85000],  # Known values
        'department': ['Engineering', 'Sales', 'Engineering', 'Marketing', 'HR'],
        'performance_score': [4.2, 3.8, 4.5, 3.9, 4.1]  # Known values
    })
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        test_data.to_csv(f.name, index=False)
        temp_file = f.name
    
    try:
        # Test cleaner
        from agents.cleaner import CleanerAgent
        cleaner = CleanerAgent()
        cleaning_result = cleaner.clean_data(temp_file)
        
        logger.info("✅ Cleaner test completed")
        logger.info(f"  Original data shape: {cleaning_result.original_data.shape}")
        logger.info(f"  Raw stats captured: {list(cleaning_result.raw_stats.keys())}")
        
        # Test analyser with original data
        from agents.analyser import AnalyserAgent
        analyser = AnalyserAgent()
        analysis_result = analyser.analyze_data(
            file_path=temp_file,
            raw_stats=cleaning_result.raw_stats,
            original_data=cleaning_result.original_data
        )
        
        logger.info("✅ Analyser test completed")
        
        # Check data-driven insights
        if analysis_result.data_driven_insights:
            insights = analysis_result.data_driven_insights
            logger.info("✅ Data-driven insights generated:")
            
            # Check pay disparity
            if insights.get('pay_disparity'):
                pay_data = insights['pay_disparity']
                logger.info(f"  Pay disparity: {pay_data.get('max_disparity_pct', 0):.1f}%")
                logger.info(f"  Overall median: ${pay_data.get('overall_median', 0):,.0f}")
            else:
                logger.warning("⚠️ No pay disparity analysis found")
            
            # Check performance insights
            if insights.get('performance_insights'):
                perf = insights['performance_insights']
                logger.info(f"  Performance: {perf.get('mean_performance', 0):.1f} avg")
                logger.info(f"  High performers: {perf.get('high_performers', 0)}")
            else:
                logger.warning("⚠️ No performance insights found")
        
        # Test LLM reporter
        from agents.llm_reporter import LLMReportAgent
        llm_agent = LLMReportAgent()
        llm_report = llm_agent.generate_report(
            analysis_results=analysis_result.__dict__,
            raw_stats=cleaning_result.raw_stats,
            categorical_summaries=cleaning_result.categorical_summaries,
            dataset_metadata=cleaning_result.dataset_metadata,
            data_driven_insights=analysis_result.data_driven_insights
        )
        
        logger.info("✅ LLM report generated")
        logger.info(f"  Summary preview: {llm_report.summary[:200]}...")
        
        # Check for salary numbers in summary
        summary_lower = llm_report.summary.lower()
        if any(word in summary_lower for word in ['50000', '65000', '75000', '85000', '$50,000', '$65,000', '$75,000', '$85,000']):
            logger.info("✅ LLM mentions actual salary numbers")
        else:
            logger.warning("⚠️ LLM may not be using actual salary numbers")
            
    finally:
        os.unlink(temp_file)

if __name__ == "__main__":
    test_critical_fixes()
    logger.info("🔧 Critical fixes test completed!") 