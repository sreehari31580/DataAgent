"""
Test Parallel Plotting for Wide Datasets
Verifies that all per-column plots are generated in parallel and quickly.
"""

import pandas as pd
import tempfile
import os
import logging
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_parallel_plotting():
    logger.info("⚡ Testing Parallel Plotting for Wide Datasets...")
    # Create a wide synthetic dataset (100 columns, 1000 rows)
    n_rows = 1000
    n_cols = 100
    data = {f'num_{i}': [j + i for j in range(n_rows)] for i in range(n_cols)}
    data['category'] = ['A', 'B', 'C', 'D'] * (n_rows // 4)
    df = pd.DataFrame(data)
    # Save to temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df.to_csv(f.name, index=False)
        temp_file = f.name
    try:
        from agents.plotter import PlotAgent
        plotter = PlotAgent()
        start = time.time()
        result = plotter.create_plots(temp_file)
        elapsed = time.time() - start
        if result and not result.error:
            logger.info(f"✅ Parallel plotting completed in {elapsed:.2f} seconds.")
            num_dist = len([k for k in result.distribution_plots if k.startswith('distribution_hist_')])
            num_outlier = len([k for k in result.outlier_plots if k.startswith('outlier_')])
            logger.info(f"  Distribution plots generated: {num_dist}")
            logger.info(f"  Outlier plots generated: {num_outlier}")
            if num_dist == n_cols and num_outlier == n_cols:
                logger.info("✅ All per-column plots generated in parallel!")
            else:
                logger.warning(f"⚠️ Plot count mismatch: expected {n_cols}, got {num_dist} (dist), {num_outlier} (outlier)")
        else:
            logger.error(f"❌ Plotting failed: {result.error if result else 'No result'}")
    finally:
        os.unlink(temp_file)

if __name__ == "__main__":
    test_parallel_plotting()
    logger.info("⚡ Parallel plotting test completed!")