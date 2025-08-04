"""
Test Streaming LLM Input (Smaller Dataset)
Verifies prompt chunking with a manageable dataset size.
"""

import pandas as pd
import tempfile
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_streaming_llm_small():
    logger.info("🌊 Testing Streaming LLM Input (Smaller Dataset)...")
    # Create a moderately wide dataset to test chunking
    n_rows = 200
    n_cols = 50  # Moderate width to test chunking
    data = {f'feature_{i:02d}': [j + i for j in range(n_rows)] for i in range(n_cols)}
    data['department'] = ['Sales', 'Engineering', 'HR', 'Marketing'] * (n_rows // 4)
    data['salary'] = [30000 + i * 1000 for i in range(n_rows)]
    df = pd.DataFrame(data)
    
    # Save to temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df.to_csv(f.name, index=False)
        temp_file = f.name
    
    try:
        from agents.manager import ManagerAgent
        manager = ManagerAgent()
        sample_size = 50  # Small sample
        results = manager.orchestrate_workflow(temp_file, sample_size=sample_size)
        
        if results.get("errors"):
            logger.error(f"❌ Workflow failed: {results['errors']}")
            return
        
        llm_report = results.get("llm_report")
        if llm_report and not llm_report.error:
            logger.info("✅ LLM Report generated successfully!")
            logger.info(f"  Summary length: {len(llm_report.summary)} characters")
            logger.info(f"  Prompt length: {len(llm_report.prompt_used)} characters")
            
            # Check if chunking was triggered
            if "Large prompt detected" in llm_report.prompt_used:
                logger.info("✅ Prompt chunking was triggered!")
            else:
                logger.info("ℹ️ Prompt was within normal size limits")
            
            # Show a snippet of the summary
            summary_preview = llm_report.summary[:200] + "..." if len(llm_report.summary) > 200 else llm_report.summary
            logger.info(f"  Summary preview: {summary_preview}")
            
        else:
            logger.error(f"❌ LLM report failed: {llm_report.error if llm_report else 'No report'}")
            
    finally:
        os.unlink(temp_file)

if __name__ == "__main__":
    test_streaming_llm_small()
    logger.info("🌊 Small streaming LLM test completed!") 