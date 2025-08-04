#!/usr/bin/env python3
"""
Test script to verify LLM context is dataset-specific.
"""

import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from agents.llm_reporter import LLMReportAgent
from agents.analyser import AnalyserAgent

def create_test_dataset():
    """Create a test dataset with specific characteristics."""
    data = {
        'employee_id': range(1, 11),
        'name': [f'Employee_{i}' for i in range(1, 11)],
        'age': [25, 30, 35, 28, 42, 29, 31, 27, 33, 38],
        'salary': [45000, 55000, 65000, 50000, 75000, 52000, 58000, 48000, 62000, 70000],
        'department': ['IT', 'HR', 'Sales', 'IT', 'Marketing', 'HR', 'Sales', 'IT', 'Marketing', 'Sales'],
        'hire_date': pd.date_range('2020-01-01', periods=10, freq='M'),
        'performance_score': [4.2, 3.8, 4.5, 4.0, 4.7, 3.9, 4.3, 4.1, 4.6, 4.4],
        'comments': [f'Comment for employee {i}' for i in range(1, 11)]
    }
    return pd.DataFrame(data)

def test_llm_context():
    """Test that LLM receives dataset-specific context."""
    
    print("🧪 Testing LLM Context Specificity")
    print("=" * 50)
    
    # Create test dataset
    df = create_test_dataset()
    temp_file = "test_employee_data.csv"
    df.to_csv(temp_file, index=False)
    
    try:
        # Analyze the data
        print("📊 Analyzing test dataset...")
        analyser = AnalyserAgent()
        analysis_result = analyser.analyze_data(temp_file)
        
        # Generate LLM report
        print("🤖 Generating LLM report...")
        llm_agent = LLMReportAgent()
        llm_report = llm_agent.generate_report(
            analysis_results=analysis_result.__dict__,
            plot_summary=None,
            extra_context="This is an employee performance dataset."
        )
        
        print("\n📋 LLM PROMPT ANALYSIS:")
        print("-" * 30)
        prompt_lines = llm_report.prompt_used.split('\n')
        
        # Check for specific indicators
        has_employee_columns = any('employee' in line.lower() for line in prompt_lines)
        has_age_salary = any('age' in line.lower() or 'salary' in line.lower() for line in prompt_lines)
        has_department = any('department' in line.lower() for line in prompt_lines)
        has_specific_instruction = any('actual column names' in line.lower() for line in prompt_lines)
        
        print(f"✅ Contains employee columns: {has_employee_columns}")
        print(f"✅ Contains age/salary: {has_age_salary}")
        print(f"✅ Contains department: {has_department}")
        print(f"✅ Has specific instruction: {has_specific_instruction}")
        
        print("\n📝 LLM RESPONSE:")
        print("-" * 30)
        print(llm_report.summary)
        
        print("\n🔍 CONTEXT VERIFICATION:")
        print("-" * 30)
        
        # Check if response mentions actual columns
        response_lower = llm_report.summary.lower()
        mentions_employee = 'employee' in response_lower
        mentions_age = 'age' in response_lower
        mentions_salary = 'salary' in response_lower
        mentions_department = 'department' in response_lower
        mentions_performance = 'performance' in response_lower
        
        print(f"✅ Mentions 'employee': {mentions_employee}")
        print(f"✅ Mentions 'age': {mentions_age}")
        print(f"✅ Mentions 'salary': {mentions_salary}")
        print(f"✅ Mentions 'department': {mentions_department}")
        print(f"✅ Mentions 'performance': {mentions_performance}")
        
        # Check for generic terms that shouldn't be there
        mentions_sales = 'sales' in response_lower and 'sales department' not in response_lower
        mentions_customer = 'customer' in response_lower
        mentions_product = 'product' in response_lower
        
        print(f"❌ Mentions generic 'sales': {mentions_sales}")
        print(f"❌ Mentions 'customer': {mentions_customer}")
        print(f"❌ Mentions 'product': {mentions_product}")
        
        # Overall assessment
        specific_mentions = sum([mentions_employee, mentions_age, mentions_salary, mentions_department, mentions_performance])
        generic_mentions = sum([mentions_sales, mentions_customer, mentions_product])
        
        print(f"\n🎯 SPECIFICITY SCORE: {specific_mentions}/5 specific mentions")
        print(f"🎯 GENERIC SCORE: {generic_mentions}/3 generic mentions")
        
        if specific_mentions >= 3 and generic_mentions <= 1:
            print("✅ EXCELLENT! LLM is using dataset-specific context!")
        elif specific_mentions >= 2:
            print("⚠️  GOOD! LLM is mostly using specific context.")
        else:
            print("❌ POOR! LLM is using too much generic context.")
            
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Clean up
        if os.path.exists(temp_file):
            os.remove(temp_file)

if __name__ == "__main__":
    test_llm_context() 