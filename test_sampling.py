"""
Test Sampling for Large Datasets
Verifies that only the specified sample_size is loaded and processed.
"""

import pandas as pd
import tempfile
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_sampling():
    logger.info("🧪 Testing Sampling for Large Datasets...")
    # Create a large synthetic dataset (100,000 rows)
    n_rows = 100_000
    df = pd.DataFrame({
        'feature1': range(n_rows),
        'feature2': range(n_rows, 0, -1),
        'feature3': [x % 5 for x in range(n_rows)],
        'feature4': [x * 0.5 for x in range(n_rows)],
        'category': ['A', 'B', 'C', 'D', 'E'] * (n_rows // 5)
    })
    # Save to temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df.to_csv(f.name, index=False)
        temp_file = f.name
    try:
        from agents.manager import ManagerAgent
        manager = ManagerAgent()
        sample_size = 5000
        results = manager.orchestrate_workflow(temp_file, sample_size=sample_size)
        if results.get("errors"):
            logger.error(f"❌ Workflow failed: {results['errors']}")
            return
        cleaning_result = results.get("cleaning")
        if cleaning_result:
            logger.info(f"✅ Cleaning completed. Processed rows: {cleaning_result.cleaned_data.shape[0]}")
            if cleaning_result.cleaned_data.shape[0] == sample_size:
                logger.info("✅ Sampling worked as expected!")
            else:
                logger.warning(f"⚠️ Sampling mismatch: expected {sample_size}, got {cleaning_result.cleaned_data.shape[0]}")
        else:
            logger.error("❌ No cleaning result returned.")
    finally:
        os.unlink(temp_file)

if __name__ == "__main__":
    test_sampling()
    logger.info("🧪 Sampling test completed!")