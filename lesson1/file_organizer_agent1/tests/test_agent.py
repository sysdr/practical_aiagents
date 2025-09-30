"""
Comprehensive test suite for the AI File Organizer Agent
"""

import pytest
import asyncio
import tempfile
import json
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from agent_core import FileOrganizerAgent, AgentConfig, FileOperation, AgentResponse

class TestFileOrganizerAgent:
    
    @pytest.fixture
    def agent_config(self):
        """Create test configuration"""
        return AgentConfig(
            name="TestAgent",
            model="gemini-2.0-flash",
            max_retries=1,
            backup_enabled=False
        )
    
    @pytest.fixture
    def agent(self, agent_config):
        """Create test agent instance"""
        # Set a dummy API key for testing to avoid Gemini client initialization errors
        import os
        original_key = os.environ.get("GOOGLE_API_KEY")
        os.environ["GOOGLE_API_KEY"] = "test-key-for-testing"
        try:
            agent = FileOrganizerAgent(agent_config)
            yield agent
        finally:
            # Restore original API key
            if original_key:
                os.environ["GOOGLE_API_KEY"] = original_key
            elif "GOOGLE_API_KEY" in os.environ:
                del os.environ["GOOGLE_API_KEY"]
    
    @pytest.fixture
    def temp_directory(self):
        """Create temporary directory with test files"""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create test files
            (temp_path / "test1.txt").write_text("Test file 1")
            (temp_path / "test2.py").write_text("print('Hello')")
            (temp_path / "data.json").write_text('{"key": "value"}')
            
            # Create subdirectory
            subdir = temp_path / "subdir"
            subdir.mkdir()
            (subdir / "nested.md").write_text("# Nested file")
            
            yield temp_path
    
    @pytest.mark.asyncio
    async def test_directory_analysis(self, agent, temp_directory):
        """Test directory analysis functionality"""
        analysis = await agent.analyze_directory(str(temp_directory))
        
        assert analysis["total_files"] == 4
        assert ".txt" in analysis["file_types"]
        assert ".py" in analysis["file_types"]
        assert ".json" in analysis["file_types"]
        assert ".md" in analysis["file_types"]
        
        # Check size distribution
        assert "small" in analysis["size_distribution"]
    
    def test_file_operation_validation(self):
        """Test FileOperation model validation"""
        operation = FileOperation(
            action="move",
            source_path="/tmp/source.txt",
            target_path="/tmp/target.txt",
            reason="Test operation",
            confidence=0.95
        )
        
        assert operation.action == "move"
        assert operation.confidence == 0.95
    
    def test_agent_response_validation(self):
        """Test AgentResponse model validation"""
        response = AgentResponse(
            analysis="Test analysis",
            recommended_actions=[],
            risk_assessment="Low risk",
            requires_confirmation=False
        )
        
        assert response.analysis == "Test analysis"
        assert response.requires_confirmation == False
    
    @pytest.mark.asyncio
    async def test_action_execution_dry_run(self, agent, temp_directory):
        """Test file operation execution in dry run mode"""
        test_file = temp_directory / "test1.txt"
        target_file = temp_directory / "moved_test1.txt"
        
        operation = FileOperation(
            action="move",
            source_path=str(test_file),
            target_path=str(target_file),
            reason="Test move operation",
            confidence=0.9
        )
        
        result = await agent.execute_action(operation, dry_run=True)
        
        assert result["success"] == True
        assert result["dry_run"] == True
        assert test_file.exists()  # Original file should still exist in dry run
    
    def test_state_management(self, agent):
        """Test agent state management"""
        initial_state = agent.state
        
        assert initial_state.files_processed == 0
        assert initial_state.errors_encountered == 0
        assert initial_state.actions_taken == []
        
        # Simulate processing
        initial_state.files_processed += 1
        initial_state.actions_taken.append("test_action")
        
        assert initial_state.files_processed == 1
        assert len(initial_state.actions_taken) == 1

def test_agent_creation():
    """Test agent factory function"""
    from agent_core import create_agent
    import os
    
    # Set a dummy API key for testing
    original_key = os.environ.get("GOOGLE_API_KEY")
    os.environ["GOOGLE_API_KEY"] = "test-key-for-testing"
    
    try:
        # Test default creation
        agent = create_agent()
        assert agent.config.name == "FileOrganizerAgent"
        
        # Test with overrides
        agent_custom = create_agent({"name": "CustomAgent"})
        assert agent_custom.config.name == "CustomAgent"
    finally:
        # Restore original API key
        if original_key:
            os.environ["GOOGLE_API_KEY"] = original_key
        elif "GOOGLE_API_KEY" in os.environ:
            del os.environ["GOOGLE_API_KEY"]

if __name__ == "__main__":
    pytest.main([__file__])
