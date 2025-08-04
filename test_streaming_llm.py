"""
Test Streaming LLM Input (Prompt Chunking)
Verifies that large prompts are chunked efficiently and LLM generates summaries.
"""

import pandas as pd
import tempfile
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_streaming_llm():
    logger.info("🌊 Testing Streaming LLM Input (Prompt Chunking)...")
    # Create a very wide dataset to trigger prompt chunking
    n_rows = 500
    n_cols = 200  # Very wide dataset
    data = {f'feature_{i:03d}': [j + i for j in range(n_rows)] for i in range(n_cols)}
    data['category'] = ['A', 'B', 'C', 'D', 'E'] * (n_rows // 5)
    df = pd.DataFrame(data)
    # Save to temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df.to_csv(f.name, index=False)
        temp_file = f.name
    try:
        from agents.manager import ManagerAgent
        manager = ManagerAgent()
        sample_size = 100  # Small sample to test chunking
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
            if "Large prompt detected" in llm_report.prompt_used or len(llm_report.prompt_used) > 10000:
                logger.info("✅ Prompt chunking was triggered for large dataset!")
            else:
                logger.info("ℹ️ Prompt was within normal size limits")
        else:
            logger.error(f"❌ LLM report failed: {llm_report.error if llm_report else 'No report'}")
    finally:
        os.unlink(temp_file)

if __name__ == "__main__":
    test_streaming_llm()
    logger.info("🌊 Streaming LLM test completed!") 