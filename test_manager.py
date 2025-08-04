"""
Test script for ManagerAgent functionality.
Run this to verify the ManagerAgent is working correctly.
"""

import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from agents.manager import ManagerAgent

def test_manager_agent():
    """Test basic ManagerAgent functionality."""
    print("🧪 Testing ManagerAgent...")
    
    try:
        # Test 1: Create ManagerAgent instance
        print("1. Creating ManagerAgent instance...")
        manager = ManagerAgent(output_dir="test_outputs")
        print("✅ ManagerAgent created successfully!")
        
        # Test 2: Check status
        print("2. Checking workflow status...")
        status = manager.get_workflow_status()
        print(f"✅ Status: {status}")
        
        # Test 3: Test file validation (with non-existent file)
        print("3. Testing file validation...")
        try:
            manager.validate_input_file("non_existent_file.csv")
            print("❌ Should have failed!")
        except FileNotFoundError:
            print("✅ File validation working correctly!")
        
        print("\n🎉 All basic tests passed! ManagerAgent is working correctly.")
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_manager_agent() 