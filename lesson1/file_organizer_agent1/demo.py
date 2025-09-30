#!/usr/bin/env python3
"""
Demo script to run the AI File Organizer Agent with sample data
"""

import asyncio
import os
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from agent_core import create_agent
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

async def demo_agent():
    """Run a demo of the AI File Organizer Agent"""
    
    print("🤖 AI File Organizer Agent - Demo")
    print("=" * 50)
    
    # Check API key
    if not os.getenv("GOOGLE_API_KEY"):
        print("❌ Error: GOOGLE_API_KEY not found in environment")
        return
    
    print(f"✅ Using Gemini API with key: {os.getenv('GOOGLE_API_KEY')[:10]}...")
    
    # Create agent
    try:
        agent = create_agent()
        print("✅ Agent initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize agent: {str(e)}")
        return
    
    # Demo parameters
    directory_path = "data/input"
    user_intent = "Organize files by type and clean up duplicates"
    
    print(f"\n📁 Target Directory: {directory_path}")
    print(f"🎯 User Intent: {user_intent}")
    
    if not Path(directory_path).exists():
        print(f"❌ Directory not found: {directory_path}")
        return
    
    try:
        print(f"\n🔍 Step 1: Analyzing directory structure...")
        analysis = await agent.analyze_directory(directory_path)
        
        print(f"✅ Analysis completed:")
        print(f"   • Total files: {analysis['total_files']}")
        print(f"   • File types: {list(analysis['file_types'].keys())}")
        print(f"   • Size distribution: {analysis['size_distribution']}")
        if analysis['potential_issues']:
            print(f"   • Issues found: {len(analysis['potential_issues'])}")
            for issue in analysis['potential_issues']:
                print(f"     - {issue}")
        
        print(f"\n🧠 Step 2: Generating AI organization strategy...")
        strategy = await agent.reason_about_organization(analysis, user_intent)
        
        print(f"✅ AI Strategy generated:")
        print(f"   • Analysis: {strategy.analysis}")
        print(f"   • Risk assessment: {strategy.risk_assessment}")
        print(f"   • Requires confirmation: {strategy.requires_confirmation}")
        print(f"   • Recommended actions: {len(strategy.recommended_actions)}")
        
        if strategy.recommended_actions:
            print(f"\n📋 Recommended Actions:")
            for i, action in enumerate(strategy.recommended_actions, 1):
                print(f"   {i}. {action.action.upper()}: {action.source_path}")
                if action.target_path:
                    print(f"      → {action.target_path}")
                print(f"      Reason: {action.reason}")
                print(f"      Confidence: {action.confidence:.2f}")
                print()
        
        print(f"\n🔧 Step 3: Executing strategy (DRY RUN)...")
        results = await agent.run_organization_task(
            directory_path, user_intent, dry_run=True
        )
        
        print(f"✅ Dry run completed:")
        print(f"   • Files processed: {results['state']['files_processed']}")
        print(f"   • Actions taken: {len(results['state']['actions_taken'])}")
        print(f"   • Errors encountered: {results['state']['errors_encountered']}")
        
        if results['execution_results']:
            print(f"\n📊 Execution Results:")
            for i, result in enumerate(results['execution_results'], 1):
                status = "✅" if result['success'] else "❌"
                print(f"   {i}. {status} {result['operation']['action']}: {result['operation']['source_path']}")
                if result.get('error'):
                    print(f"      Error: {result['error']}")
        
        print(f"\n🎉 Demo completed successfully!")
        print(f"\n💡 To run with real file operations, use:")
        print(f"   python3.11 src/main.py")
        print(f"   (Then choose 'No' for dry run when prompted)")
        
    except Exception as e:
        print(f"❌ Demo failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(demo_agent())
