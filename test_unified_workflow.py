"""
Test script for the unified DataAgent workflow.
This tests the complete pipeline: Clean → Analyze → Visualize → Summarize
"""

import sys
from pathlib import Path
import time

sys.path.append(str(Path(__file__).parent))

from agents.manager import ManagerAgent

def test_unified_workflow(csv_file_path: str):
    """
    Test the complete DataAgent workflow with a real CSV file.
    
    Args:
        csv_file_path (str): Path to the CSV file to process
    """
    print("🚀 Testing Unified DataAgent Workflow...")
    print(f"📁 Input file: {csv_file_path}")
    
    # Check if file exists
    if not Path(csv_file_path).exists():
        print(f"❌ Error: File '{csv_file_path}' not found!")
        return
    
    # Initialize ManagerAgent
    print("\n1️⃣ Initializing ManagerAgent...")
    manager = ManagerAgent(output_dir="outputs")
    print("✅ ManagerAgent initialized successfully!")
    
    # Run the complete workflow
    print("\n2️⃣ Starting unified workflow...")
    start_time = time.time()
    
    try:
        results = manager.orchestrate_workflow(csv_file_path)
        total_time = time.time() - start_time
        
        print(f"✅ Workflow completed in {total_time:.2f} seconds!")
        
        # Display results summary
        print("\n" + "="*60)
        print("📊 WORKFLOW RESULTS SUMMARY")
        print("="*60)
        
        # Check for errors
        if results["errors"]:
            print(f"⚠️  Errors encountered: {len(results['errors'])}")
            for error in results["errors"]:
                print(f"   - {error}")
        else:
            print("✅ No errors encountered!")
        
        # Cleaning results
        if results["cleaning"]:
            cleaning = results["cleaning"]
            print(f"\n🧹 Data Cleaning:")
            print(f"   - Original shape: {cleaning.original_shape}")
            print(f"   - Final shape: {cleaning.final_shape}")
            print(f"   - Rows removed: {cleaning.original_shape[0] - cleaning.final_shape[0]}")
            net_columns = cleaning.final_shape[1] - cleaning.original_shape[1]
            if net_columns > 0:
                print(f"   - Net columns added: +{net_columns} (feature engineering)")
            elif net_columns < 0:
                print(f"   - Net columns removed: {net_columns}")
            else:
                print(f"   - Columns unchanged: {cleaning.original_shape[1]}")
            print(f"   - Execution time: {cleaning.execution_time:.2f}s")
            
            # Enhanced Schema Discovery
            if cleaning.column_analysis:
                column_analysis = cleaning.column_analysis
                print(f"\n🔍 Enhanced Schema Discovery:")
                print(f"   - Numeric columns: {len(column_analysis.get('numeric_columns', []))}")
                print(f"   - Categorical columns: {len(column_analysis.get('categorical_columns', []))}")
                print(f"   - Date columns: {len(column_analysis.get('date_columns', []))}")
                print(f"   - Text columns: {len(column_analysis.get('text_columns', []))}")
                print(f"   - ID columns: {len(column_analysis.get('id_columns', []))}")
                print(f"   - Boolean columns: {len(column_analysis.get('boolean_columns', []))}")
                print(f"   - Currency columns: {len(column_analysis.get('currency_columns', []))}")
                print(f"   - Geo columns: {len(column_analysis.get('geo_columns', []))}")
                print(f"   - JSON columns: {len(column_analysis.get('json_columns', []))}")
                print(f"   - Primary keys: {len(column_analysis.get('primary_keys', []))}")
                print(f"   - Foreign keys: {len(column_analysis.get('foreign_keys', []))}")
                print(f"   - Target columns: {len(column_analysis.get('target_columns', []))}")
                print(f"   - Feature columns: {len(column_analysis.get('feature_columns', []))}")
                print(f"   - Inferred domain: {column_analysis.get('inferred_domain', 'Unknown')}")
            
            # Feature Engineering Results
            if cleaning.feature_engineering_info:
                fe_info = cleaning.feature_engineering_info
                engineering_summary = fe_info.get('engineering_summary', {})
                print(f"\n🔧 Advanced Feature Engineering:")
                print(f"   - Total features created: {engineering_summary.get('total_features_created', 0)}")
                feature_types = engineering_summary.get('feature_types', {})
                if feature_types:
                    type_details = [f"{count} {feature_type}" for feature_type, count in feature_types.items()]
                    print(f"   - Feature types: {', '.join(type_details)}")
                top_features = engineering_summary.get('top_features', [])
                if top_features:
                    print(f"   - Top features: {', '.join(top_features[:5])}")
        
        # Analysis results
        if results["analysis"]:
            analysis = results["analysis"]
            print(f"\n📈 Data Analysis:")
            print(f"   - Variables analyzed: {len(analysis.statistical_insights.get('central_tendency', {}))}")
            print(f"   - Correlation analysis: {'Yes' if not analysis.correlation_matrix.empty else 'No'}")
            print(f"   - Data quality score: {analysis.data_quality_report.get('overall_score', 'N/A')}/100")
            print(f"   - Execution time: {analysis.execution_time:.2f}s")
            
            # Data Quality Alerts
            if analysis.data_quality_report:
                quality_report = analysis.data_quality_report
                print(f"\n🚨 Data Quality Hot-Spot Alerts:")
                print(f"   - Overall quality: {quality_report.get('overall_score', 'N/A')}/100 ({quality_report.get('summary', {}).get('quality_level', 'Unknown')})")
                critical_issues = quality_report.get('critical_issues', [])
                warnings = quality_report.get('warnings', [])
                recommendations = quality_report.get('recommendations', [])
                print(f"   - Critical issues: {len(critical_issues)}")
                print(f"   - Warnings: {len(warnings)}")
                print(f"   - Recommendations: {len(recommendations)}")
                
                if critical_issues:
                    print(f"   - Top critical issues:")
                    for issue in critical_issues[:3]:
                        print(f"     • {issue.column}: {issue.message}")
                
                if recommendations:
                    print(f"   - Top recommendations:")
                    for rec in recommendations[:3]:
                        print(f"     • {rec}")
            
            # Data-Driven Insights
            if analysis.data_driven_insights:
                insights = analysis.data_driven_insights
                print(f"\n💡 Data-Driven Insights:")
                for insight_type, insight_data in insights.items():
                    if insight_data:
                        print(f"   - {insight_type}: {insight_data}")
            
            # Advanced EDA Metadata
            if analysis.dataset_metadata:
                metadata = analysis.dataset_metadata
                print(f"\n📊 Advanced EDA Metadata:")
                print(f"   - Top variance features: {metadata.get('top_variance_features', [])}")
                print(f"   - High skew columns: {metadata.get('high_skew_columns', [])}")
                print(f"   - High kurtosis columns: {metadata.get('high_kurtosis_columns', [])}")
        
        # Plotting results
        if results["plots"]:
            plots = results["plots"]
            print(f"\n📊 Data Visualization:")
            if plots.error:
                print(f"   - ❌ Error: {plots.error}")
            else:
                plot_overview = plots.plot_summary.get('plot_overview', {})
                plot_types = plots.plot_summary.get('plot_types', {})
                total_plots = plot_overview.get('total_plots_created', 0)
                print(f"   - Total plots created: {total_plots}")
                if plot_types:
                    plot_details = []
                    for plot_type, count in plot_types.items():
                        if count > 0:
                            plot_details.append(f"{plot_type}: {count}")
                    if plot_details:
                        print(f"   - Plot breakdown: {', '.join(plot_details)}")
                print(f"   - Columns plotted: {plot_overview.get('columns_plotted', 0)}")
                print(f"   - Execution time: {plots.execution_time:.2f}s")
        
        # LLM Report results
        if results["llm_report"]:
            llm_report = results["llm_report"]
            if llm_report.error:
                print(f"\n🤖 LLM Report: ❌ Error - {llm_report.error}")
            else:
                print(f"\n🤖 LLM Report:")
                print(f"   - Summary length: {len(llm_report.summary)} characters")
                print(f"   - Execution time: {llm_report.execution_time:.2f}s")
                
                # Enhanced LLM Features
                if "Feature Engineering" in llm_report.summary:
                    print(f"   - ✅ Feature engineering insights included")
                if "Data Quality" in llm_report.summary or "quality" in llm_report.summary.lower():
                    print(f"   - ✅ Data quality alerts included")
                if "domain" in llm_report.summary.lower() or "HR" in llm_report.summary or "Sales" in llm_report.summary:
                    print(f"   - ✅ Domain-aware reporting")
                if "recommendations" in llm_report.summary.lower():
                    print(f"   - ✅ Actionable recommendations included")
                
                print(f"\n📝 Executive Summary:")
                print("-" * 40)
                print(llm_report.summary)
                print("-" * 40)
        
        # Final summary
        print(f"\n🎉 Workflow Summary:")
        print(f"   - Total execution time: {total_time:.2f}s")
        print(f"   - All agents completed: {all(results[key] is not None for key in ['cleaning', 'analysis', 'plots', 'llm_report'])}")
        print(f"   - Output files: Check the 'outputs/' directory")
        
    except Exception as e:
        print(f"❌ Workflow failed with error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("🚀 DataAgent Unified Workflow Test")
    print("=" * 50)
    print("Please provide the path to your CSV file:")
    print("Examples:")
    print("  - data.csv (if file is in this folder)")
    print("  - C:/Users/YourName/Downloads/myfile.csv (full path)")
    print("  - ../data/myfile.csv (relative path)")
    print()
    
    csv_file = input("Enter CSV file path: ").strip().strip('"').strip("'")
    
    if csv_file:
        test_unified_workflow(csv_file)
    else:
        print("❌ No file path provided. Exiting.") 