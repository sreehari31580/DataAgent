"""
Test script for LLMReportAgent.
This will verify that the agent can generate a summary from mock analysis results using your local LLM.
"""

import sys
from pathlib import Path
from pprint import pprint

sys.path.append(str(Path(__file__).parent))

from agents.llm_reporter import LLMReportAgent

def test_llm_report_agent():
    print("🧪 Testing LLMReportAgent...")

    # Mock analysis results (in real use, pass actual results from AnalyserAgent, PlotAgent, etc.)
    analysis_results = {
        "summary": {
            "dataset_info": {
                "total_rows": 500,
                "total_columns": 7,
                "memory_usage_mb": 1.2,
                "data_types": {"float64": 4, "int64": 2, "object": 1}
            },
            "missing_values": {
                "total_missing": 15,
                "missing_percentage": 0.43,
                "columns_with_missing": {"normal_var": 11, "category": 4}
            }
        },
        "statistical_insights": {
            "central_tendency": {"normal_var": {"mean": 50.1, "median": 49.8, "mode": 48.2}},
            "variability": {"normal_var": {"std": 10.2, "variance": 104.1, "range": 60.0, "iqr": 15.0}},
            "skewness": {"normal_var": 0.1},
            "outliers": {"normal_var": {"iqr_method": {"count": 2, "values": [200, 180]}}}
        },
        "correlation_matrix": "normal_var and correlated_var: 0.98"
    }
    plot_summary = {
        "total_plots": 7,
        "plot_types": ["data_overview", "distributions", "correlation", "missing_values", "outliers", "categorical", "dashboard"]
    }

    # Initialize the agent
    agent = LLMReportAgent(llm_model="mistral", temperature=0.2, max_tokens=512)
    print("✅ LLMReportAgent initialized.")

    # Generate the report
    print("📝 Generating executive summary...")
    result = agent.generate_report(analysis_results, plot_summary)

    # Display results
    if result.error:
        print(f"❌ Error: {result.error}")
    else:
        print("✅ Executive summary generated successfully!\n")
        print("----- Executive Summary -----")
        print(result.summary)
        print("\n----- Prompt Used -----")
        print(result.prompt_used)
        print("\n----- Raw LLM Response -----")
        print(result.llm_response)
        print(f"\n⏱️  Execution time: {result.execution_time:.2f} seconds")

if __name__ == "__main__":
    test_llm_report_agent()