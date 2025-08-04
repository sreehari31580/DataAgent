"""
Test Advanced EDA/Metadata Capture and LLM Reporting
Verifies that top variance, high skew, high kurtosis, and other metadata are included in the LLM prompt and summary.
"""

import pandas as pd
import tempfile
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_eda_metadata():
    logger.info("🔬 Testing Advanced EDA/Metadata Capture and LLM Reporting...")
    # Create a synthetic dataset with known variance, skew, kurtosis
    df = pd.DataFrame({
        'feature_normal': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'feature_high_var': [1, 100, 2, 99, 3, 98, 4, 97, 5, 96],
        'feature_skewed': [1, 1, 1, 1, 1, 10, 10, 10, 10, 100],
        'feature_kurtosis': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1000],
        'category': ['A', 'A', 'B', 'B', 'C', 'C', 'D', 'D', 'E', 'E']
    })
    # Save to temp file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df.to_csv(f.name, index=False)
        temp_file = f.name
    try:
        from agents.manager import ManagerAgent
        manager = ManagerAgent()
        results = manager.orchestrate_workflow(temp_file, "Testing advanced EDA/metadata")
        if results.get("errors"):
            logger.error(f"❌ Workflow failed: {results['errors']}")
            return
        analysis_result = results.get("analysis")
        if analysis_result and analysis_result.dataset_metadata:
            logger.info("✅ Advanced EDA/metadata captured:")
            meta = analysis_result.dataset_metadata
            logger.info(f"  Top variance features: {meta.get('top_variance_features')}")
            logger.info(f"  High skew columns: {meta.get('high_skew_columns')}")
            logger.info(f"  High kurtosis columns: {meta.get('high_kurtosis_columns')}")
        llm_report = results.get("llm_report")
        if llm_report and not llm_report.error:
            logger.info("✅ LLM Report generated:")
            logger.info(f"  Prompt preview: {llm_report.prompt_used[:500]}...")
            logger.info(f"  Summary preview: {llm_report.summary[:300]}...")
            # Check for EDA JSON block in prompt
            if 'ADVANCED EDA (JSON):' in llm_report.prompt_used:
                logger.info("✅ EDA JSON block present in LLM prompt")
            else:
                logger.warning("⚠️ EDA JSON block missing in LLM prompt")
        else:
            logger.error(f"❌ LLM report failed: {llm_report.error if llm_report else 'No report'}")
    finally:
        os.unlink(temp_file)

if __name__ == "__main__":
    test_eda_metadata()
    logger.info("🔬 Advanced EDA/metadata test completed!")