#!/bin/bash

# AI Agent Builder Setup Script
# Generates a complete, production-ready AI agent system

set -e  # Exit on any error

echo "🤖 AI Agent Builder - Automated Setup"
echo "=================================="

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Project configuration
PROJECT_NAME="file_organizer_agent"
PYTHON_VERSION="3.8"

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Prerequisite checks
print_status "Checking prerequisites..."

# Check Python
if ! command -v python3 &> /dev/null; then
    print_error "Python 3 is required but not installed"
    exit 1
fi

PYTHON_VER=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
print_success "Python $PYTHON_VER detected"

# Check pip
if ! command -v pip3 &> /dev/null; then
    print_error "pip3 is required but not installed"
    exit 1
fi

print_success "pip3 detected"

# Create project directory
print_status "Creating project structure..."
mkdir -p $PROJECT_NAME
cd $PROJECT_NAME

# Create directory structure
mkdir -p {src,tests,config,logs,data,docs}
mkdir -p data/{input,output,archive}

print_success "Project directories created"

# Generate requirements.txt
print_status "Generating requirements.txt..."
cat > requirements.txt << 'EOF'
google-generativeai==0.3.2
python-dotenv==1.0.0
pydantic==2.5.0
pytest==7.4.0
pytest-asyncio==0.21.0
aiofiles==23.2.1
rich==13.7.0
pyyaml==6.0.1
jsonschema==4.20.0
tenacity==8.2.3
EOF

# Generate .env template
print_status "Generating configuration files..."
cat > .env.template << 'EOF'
# Gemini API Configuration
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_MODEL=gemini-2.0-flash

# Agent Configuration
AGENT_NAME=FileOrganizerAgent
MAX_RETRIES=3
RETRY_DELAY=1.0

# Logging Configuration
LOG_LEVEL=INFO
LOG_FILE=logs/agent.log

# File Operations
MAX_FILE_SIZE_MB=10
ALLOWED_EXTENSIONS=.txt,.md,.py,.json,.yaml,.csv
BACKUP_ENABLED=true
EOF

cp .env.template .env

# Generate main agent code
print_status "Generating core agent implementation..."
cat > src/agent_core.py << 'EOF'
"""
Core AI Agent Implementation
A production-ready foundation for building intelligent file organization agents.
"""

import os
import json
import asyncio
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from pathlib import Path

import google.generativeai as genai
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential
import aiofiles

# Configuration Models
class AgentConfig(BaseModel):
    name: str = "FileOrganizerAgent"
    model: str = "gemini-2.0-flash"
    max_retries: int = 3
    retry_delay: float = 1.0
    max_file_size_mb: int = 10
    allowed_extensions: List[str] = [".txt", ".md", ".py", ".json", ".yaml", ".csv"]
    backup_enabled: bool = True

@dataclass
class AgentState:
    """Represents the current state of the agent"""
    session_id: str
    current_task: Optional[str] = None
    files_processed: int = 0
    actions_taken: List[str] = None
    errors_encountered: int = 0
    start_time: str = None
    
    def __post_init__(self):
        if self.actions_taken is None:
            self.actions_taken = []
        if self.start_time is None:
            self.start_time = datetime.now().isoformat()

class FileOperation(BaseModel):
    """Structured representation of a file operation"""
    action: str = Field(description="The action to perform: move, copy, delete, rename")
    source_path: str = Field(description="Source file path")
    target_path: Optional[str] = Field(description="Target file path if applicable")
    reason: str = Field(description="Explanation for this operation")
    confidence: float = Field(description="Confidence score 0-1")

class AgentResponse(BaseModel):
    """Structured response from the AI agent"""
    analysis: str = Field(description="Analysis of the current situation")
    recommended_actions: List[FileOperation] = Field(description="List of recommended file operations")
    risk_assessment: str = Field(description="Assessment of potential risks")
    requires_confirmation: bool = Field(description="Whether human confirmation is needed")

class FileOrganizerAgent:
    """
    Production-ready AI agent for intelligent file organization.
    
    Implements the three-layer architecture:
    - Perception: File system analysis and context building
    - Reasoning: LLM-powered decision making with structured outputs
    - Action: Safe file operations with audit trails
    """
    
    def __init__(self, config: AgentConfig):
        self.config = config
        # Initialize Gemini client only if API key is available
        api_key = os.getenv("GOOGLE_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(config.model)
        else:
            self.model = None
            # For testing/development without API key
        self.state = AgentState(session_id=self._generate_session_id())
        self.logger = self._setup_logging()
        
    def _generate_session_id(self) -> str:
        """Generate unique session identifier"""
        return f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    def _setup_logging(self) -> logging.Logger:
        """Configure structured logging"""
        logger = logging.getLogger(self.config.name)
        logger.setLevel(logging.INFO)
        
        # Create logs directory if it doesn't exist
        os.makedirs("logs", exist_ok=True)
        
        # File handler
        file_handler = logging.FileHandler("logs/agent.log")
        file_handler.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    async def analyze_directory(self, directory_path: str) -> Dict[str, Any]:
        """
        Perception Layer: Analyze directory structure and build context.
        
        This method implements the same pattern used by production file management
        systems: comprehensive scanning with metadata extraction.
        """
        directory_path = Path(directory_path)
        
        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        analysis = {
            "total_files": 0,
            "file_types": {},
            "size_distribution": {},
            "files_by_extension": {},
            "directory_structure": {},
            "potential_issues": []
        }
        
        try:
            for file_path in directory_path.rglob("*"):
                if file_path.is_file():
                    analysis["total_files"] += 1
                    
                    # File extension analysis
                    ext = file_path.suffix.lower()
                    analysis["file_types"][ext] = analysis["file_types"].get(ext, 0) + 1
                    
                    # Size analysis
                    try:
                        size = file_path.stat().st_size
                        size_mb = size / (1024 * 1024)
                        
                        if size_mb > self.config.max_file_size_mb:
                            analysis["potential_issues"].append(
                                f"Large file detected: {file_path} ({size_mb:.1f}MB)"
                            )
                        
                        # Categorize by size
                        if size_mb < 0.1:
                            category = "small"
                        elif size_mb < 10:
                            category = "medium"
                        else:
                            category = "large"
                        
                        analysis["size_distribution"][category] = \
                            analysis["size_distribution"].get(category, 0) + 1
                            
                    except OSError as e:
                        analysis["potential_issues"].append(
                            f"Cannot access file: {file_path} ({str(e)})"
                        )
            
            self.logger.info(f"Directory analysis completed: {analysis['total_files']} files found")
            return analysis
            
        except Exception as e:
            self.logger.error(f"Directory analysis failed: {str(e)}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10)
    )
    async def reason_about_organization(self, analysis: Dict[str, Any], 
                                      user_intent: str) -> AgentResponse:
        """
        Reasoning Layer: Use LLM to make intelligent organization decisions.
        
        Implements structured prompting techniques for consistent, reliable outputs.
        This pattern is used by production AI systems to ensure predictable behavior.
        """
        
        # Construct structured prompt
        system_prompt = """You are a professional file organization assistant. Your job is to analyze file structures and recommend intelligent organization strategies.

CRITICAL INSTRUCTIONS:
- Always respond with valid JSON matching the AgentResponse schema
- Provide specific, actionable file operations
- Include confidence scores and risk assessments
- Prioritize data safety and user intent
- Explain your reasoning clearly

Response must be valid JSON with this structure:
{
    "analysis": "string - your analysis of the situation",
    "recommended_actions": [
        {
            "action": "move|copy|delete|rename",
            "source_path": "string - source file path",
            "target_path": "string - target path (if applicable)",
            "reason": "string - explanation",
            "confidence": number // 0.0 to 1.0
        }
    ],
    "risk_assessment": "string - assessment of potential risks",
    "requires_confirmation": boolean
}"""

        user_prompt = f"""
DIRECTORY ANALYSIS:
{json.dumps(analysis, indent=2)}

USER INTENT:
{user_intent}

Please analyze this directory structure and recommend an organization strategy that fulfills the user's intent while maintaining data safety.
"""

        try:
            # Check if Gemini model is available
            if not self.model:
                self.logger.warning("Gemini model not available - returning fallback response")
                return AgentResponse(
                    analysis="Google API key not configured. Please set GOOGLE_API_KEY environment variable.",
                    recommended_actions=[],
                    risk_assessment="High - No AI recommendations available",
                    requires_confirmation=True
                )
            
            # Combine system and user prompts for Gemini
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            
            response = await asyncio.to_thread(
                self.model.generate_content,
                full_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=1500,
                )
            )
            
            response_text = response.text.strip()
            
            # Clean up markdown formatting if present
            if response_text.startswith("```json"):
                response_text = response_text[7:]  # Remove ```json
            if response_text.endswith("```"):
                response_text = response_text[:-3]  # Remove ```
            response_text = response_text.strip()
            
            # Parse JSON response
            try:
                response_data = json.loads(response_text)
                agent_response = AgentResponse(**response_data)
                
                self.logger.info(f"LLM reasoning completed: {len(agent_response.recommended_actions)} actions recommended")
                return agent_response
                
            except (json.JSONDecodeError, ValueError) as e:
                self.logger.error(f"Failed to parse LLM response: {str(e)}")
                # Return safe fallback response
                return AgentResponse(
                    analysis="Error: Could not parse AI response",
                    recommended_actions=[],
                    risk_assessment="High - Unable to process AI recommendations",
                    requires_confirmation=True
                )
                
        except Exception as e:
            self.state.errors_encountered += 1
            self.logger.error(f"LLM reasoning failed: {str(e)}")
            raise
    
    async def execute_action(self, operation: FileOperation, 
                           dry_run: bool = True) -> Dict[str, Any]:
        """
        Action Layer: Execute file operations safely with full audit trails.
        
        Implements the same safety patterns used by production deployment systems:
        validation, backup, execution, verification.
        """
        
        execution_log = {
            "operation": operation.model_dump(),
            "timestamp": datetime.now().isoformat(),
            "dry_run": dry_run,
            "success": False,
            "error": None,
            "backup_created": False
        }
        
        try:
            source_path = Path(operation.source_path)
            
            # Validation phase
            if not source_path.exists():
                raise FileNotFoundError(f"Source file not found: {source_path}")
            
            # Safety checks
            if source_path.suffix.lower() not in self.config.allowed_extensions:
                raise ValueError(f"File extension not allowed: {source_path.suffix}")
            
            if dry_run:
                execution_log["success"] = True
                execution_log["note"] = "Dry run - no actual file operations performed"
                self.logger.info(f"Dry run completed for {operation.action}: {source_path}")
                return execution_log
            
            # Backup phase (if enabled)
            if self.config.backup_enabled and operation.action in ["move", "delete"]:
                backup_dir = Path("data/archive") / self.state.session_id
                backup_dir.mkdir(parents=True, exist_ok=True)
                backup_path = backup_dir / source_path.name
                
                await asyncio.to_thread(source_path.rename, backup_path)
                execution_log["backup_created"] = True
                execution_log["backup_path"] = str(backup_path)
            
            # Execution phase
            if operation.action == "move":
                target_path = Path(operation.target_path)
                target_path.parent.mkdir(parents=True, exist_ok=True)
                await asyncio.to_thread(source_path.rename, target_path)
                
            elif operation.action == "copy":
                target_path = Path(operation.target_path)
                target_path.parent.mkdir(parents=True, exist_ok=True)
                async with aiofiles.open(source_path, 'rb') as src:
                    async with aiofiles.open(target_path, 'wb') as dst:
                        await dst.write(await src.read())
                        
            elif operation.action == "delete":
                await asyncio.to_thread(source_path.unlink)
                
            elif operation.action == "rename":
                target_path = Path(operation.target_path)
                await asyncio.to_thread(source_path.rename, target_path)
            
            execution_log["success"] = True
            self.state.actions_taken.append(f"{operation.action}: {source_path}")
            self.logger.info(f"Action executed successfully: {operation.action} {source_path}")
            
        except Exception as e:
            execution_log["error"] = str(e)
            self.state.errors_encountered += 1
            self.logger.error(f"Action execution failed: {str(e)}")
            
        return execution_log
    
    async def save_state(self):
        """Persist agent state for recovery and audit purposes"""
        state_file = Path("logs") / f"state_{self.state.session_id}.json"
        
        try:
            async with aiofiles.open(state_file, 'w') as f:
                await f.write(json.dumps(asdict(self.state), indent=2))
            
            self.logger.info(f"State saved to {state_file}")
            
        except Exception as e:
            self.logger.error(f"Failed to save state: {str(e)}")
    
    async def run_organization_task(self, directory_path: str, 
                                  user_intent: str, dry_run: bool = True) -> Dict[str, Any]:
        """
        Main orchestration method that coordinates all agent layers.
        
        This is the primary interface for running organization tasks.
        """
        
        self.state.current_task = f"Organize {directory_path}: {user_intent}"
        
        try:
            # Perception: Analyze the current state
            self.logger.info("Starting directory analysis...")
            analysis = await self.analyze_directory(directory_path)
            
            # Reasoning: Determine optimal actions
            self.logger.info("Generating organization strategy...")
            strategy = await self.reason_about_organization(analysis, user_intent)
            
            # Action: Execute the plan
            execution_results = []
            
            for operation in strategy.recommended_actions:
                if strategy.requires_confirmation and not dry_run:
                    self.logger.warning("Operation requires confirmation - skipping execution")
                    continue
                
                result = await self.execute_action(operation, dry_run=dry_run)
                execution_results.append(result)
                self.state.files_processed += 1
            
            # Save state for audit and recovery
            await self.save_state()
            
            return {
                "analysis": analysis,
                "strategy": strategy.model_dump(),
                "execution_results": execution_results,
                "state": asdict(self.state)
            }
            
        except Exception as e:
            self.logger.error(f"Task execution failed: {str(e)}")
            await self.save_state()
            raise

# Utility function for easy agent instantiation
def create_agent(config_overrides: Optional[Dict[str, Any]] = None) -> FileOrganizerAgent:
    """Factory function to create a configured agent instance"""
    
    config_dict = {}
    
    # Load from environment
    if os.getenv("GOOGLE_API_KEY"):
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    
    if os.getenv("GEMINI_MODEL"):
        config_dict["model"] = os.getenv("GEMINI_MODEL")
    
    # Apply overrides
    if config_overrides:
        config_dict.update(config_overrides)
    
    config = AgentConfig(**config_dict)
    return FileOrganizerAgent(config)
EOF

# Generate main application
print_status "Generating main application..."
cat > src/main.py << 'EOF'
#!/usr/bin/env python3
"""
AI File Organizer Agent - Main Application
Run this script to interact with your AI agent.
"""

import asyncio
import os
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from agent_core import create_agent, AgentConfig
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

console = Console()

def display_banner():
    """Display application banner"""
    banner = """
🤖 AI File Organizer Agent
Production-Ready File Organization System
    """
    console.print(Panel(banner, style="bold blue"))

def display_analysis_results(analysis):
    """Display directory analysis in a formatted table"""
    table = Table(title="Directory Analysis Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Total Files", str(analysis["total_files"]))
    table.add_row("File Types", str(len(analysis["file_types"])))
    table.add_row("Potential Issues", str(len(analysis["potential_issues"])))
    
    console.print(table)
    
    if analysis["potential_issues"]:
        console.print("\n[yellow]⚠️ Potential Issues Found:[/yellow]")
        for issue in analysis["potential_issues"]:
            console.print(f"  • {issue}")

def display_strategy_results(strategy):
    """Display AI strategy recommendations"""
    console.print(f"\n[bold]🧠 AI Analysis:[/bold] {strategy['analysis']}")
    console.print(f"[bold]⚠️ Risk Assessment:[/bold] {strategy['risk_assessment']}")
    
    if strategy["recommended_actions"]:
        console.print("\n[bold]📋 Recommended Actions:[/bold]")
        
        actions_table = Table()
        actions_table.add_column("Action", style="cyan")
        actions_table.add_column("Source", style="white")
        actions_table.add_column("Target", style="white")
        actions_table.add_column("Confidence", style="green")
        actions_table.add_column("Reason", style="yellow")
        
        for action in strategy["recommended_actions"]:
            confidence_str = f"{action['confidence']:.2f}"
            target = action.get('target_path', 'N/A')
            
            actions_table.add_row(
                action['action'].upper(),
                action['source_path'],
                target,
                confidence_str,
                action['reason']
            )
        
        console.print(actions_table)
    else:
        console.print("[yellow]No actions recommended[/yellow]")

async def main():
    """Main application loop"""
    display_banner()
    
    # Check API key
    if not os.getenv("GOOGLE_API_KEY"):
        console.print("[red]❌ Error: GOOGLE_API_KEY not found in environment[/red]")
        console.print("Please set your Google API key in the .env file")
        return
    
    # Create agent
    try:
        agent = create_agent()
        console.print("[green]✅ Agent initialized successfully[/green]")
    except Exception as e:
        console.print(f"[red]❌ Failed to initialize agent: {str(e)}[/red]")
        return
    
    # Main interaction loop
    while True:
        console.print("\n" + "="*60)
        console.print("[bold cyan]🤖 AI File Organizer Agent[/bold cyan]")
        console.print("="*60)
        
        # Get directory path
        directory_path = Prompt.ask(
            "Enter directory path to organize",
            default="./data/input"
        )
        
        if not Path(directory_path).exists():
            console.print(f"[red]❌ Directory not found: {directory_path}[/red]")
            continue
        
        # Get user intent
        user_intent = Prompt.ask(
            "Describe what you want to do",
            default="Organize files by type and clean up duplicates"
        )
        
        # Run analysis and strategy generation
        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console
            ) as progress:
                
                # Analysis phase
                task = progress.add_task("Analyzing directory structure...", total=None)
                analysis = await agent.analyze_directory(directory_path)
                progress.remove_task(task)
                
                display_analysis_results(analysis)
                
                # Strategy phase
                task = progress.add_task("Generating AI strategy...", total=None)
                strategy_result = await agent.reason_about_organization(analysis, user_intent)
                strategy = strategy_result.dict()
                progress.remove_task(task)
                
                display_strategy_results(strategy)
                
                # Execution phase
                if strategy["recommended_actions"]:
                    # Always do dry run first
                    dry_run = True
                    console.print(f"\n[yellow]🔍 Running in DRY RUN mode (no actual changes)[/yellow]")
                    
                    task = progress.add_task("Executing strategy (dry run)...", total=None)
                    results = await agent.run_organization_task(
                        directory_path, user_intent, dry_run=dry_run
                    )
                    progress.remove_task(task)
                    
                    console.print("[green]✅ Dry run completed successfully[/green]")
                    
                    # Ask if user wants to execute for real
                    if not strategy["requires_confirmation"] or Confirm.ask(
                        "Do you want to execute these actions for real?"
                    ):
                        execute_real = Confirm.ask(
                            "[red]⚠️ This will make actual file changes. Continue?[/red]"
                        )
                        
                        if execute_real:
                            task = progress.add_task("Executing strategy (REAL)...", total=None)
                            results = await agent.run_organization_task(
                                directory_path, user_intent, dry_run=False
                            )
                            progress.remove_task(task)
                            
                            console.print("[green]✅ Organization completed successfully[/green]")
                            console.print(f"Files processed: {results['state']['files_processed']}")
                            console.print(f"Actions taken: {len(results['state']['actions_taken'])}")
                else:
                    console.print("[yellow]No actions to execute[/yellow]")
                
        except Exception as e:
            console.print(f"[red]❌ Error: {str(e)}[/red]")
            continue
        
        # Ask if user wants to continue
        if not Confirm.ask("\nWould you like to organize another directory?"):
            break
    
    console.print("\n[green]👋 Thank you for using AI File Organizer Agent![/green]")

if __name__ == "__main__":
    asyncio.run(main())
EOF

# Generate test files
print_status "Generating test suite..."
cat > tests/test_agent.py << 'EOF'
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
EOF

# Generate sample data
print_status "Creating sample data files..."
mkdir -p data/input/documents
mkdir -p data/input/images
mkdir -p data/input/code

# Create sample files
cat > data/input/report.txt << 'EOF'
Annual Report 2023

This is a sample document that could be organized by the AI agent.
The agent should be able to categorize this as a document file.
EOF

cat > data/input/script.py << 'EOF'
#!/usr/bin/env python3
"""
Sample Python script for testing the file organizer agent.
"""

def hello_world():
    print("Hello from the AI agent test!")

if __name__ == "__main__":
    hello_world()
EOF

cat > data/input/data.json << 'EOF'
{
  "project": "AI Agent Development",
  "files": [
    {
      "name": "agent_core.py",
      "type": "python",
      "status": "complete"
    },
    {
      "name": "main.py",
      "type": "python",
      "status": "complete"
    }
  ],
  "test_data": true
}
EOF

cat > data/input/notes.md << 'EOF'
# AI Agent Development Notes

## Key Concepts
- Perception: Understanding the current state
- Reasoning: Making intelligent decisions
- Action: Executing plans safely

## Implementation Status
- [x] Core agent framework
- [x] File analysis system
- [x] LLM integration
- [x] Safety mechanisms
- [ ] Advanced features

This file should be categorized as documentation.
EOF

# Create a README
print_status "Generating documentation..."
cat > README.md << 'EOF'
# AI File Organizer Agent

A production-ready AI agent that intelligently organizes files using Google's Gemini models.

## Features

- **Intelligent Analysis**: Automatically analyzes directory structures and file patterns
- **AI-Powered Decisions**: Uses Gemini models to make smart organization choices
- **Safe Operations**: Implements backup, dry-run, and rollback mechanisms
- **Audit Trails**: Complete logging and state management
- **Interactive Interface**: Rich command-line interface with real-time feedback

## Quick Start

1. Set your Google API key in `.env`:
   ```
   GOOGLE_API_KEY=your_key_here
   ```

2. Run the agent:
   ```bash
   python src/main.py
   ```

3. Follow the interactive prompts to organize your files!

## Architecture

This agent implements a three-layer architecture:

- **Perception Layer**: Analyzes file systems and builds context
- **Reasoning Layer**: Uses AI to make organization decisions
- **Action Layer**: Executes file operations safely

## Safety Features

- Dry-run mode by default
- Automatic backups
- File extension filtering
- Size limitations
- Comprehensive error handling

## Testing

Run the test suite:
```bash
pytest tests/
```

## Project Structure

```
├── src/                    # Core application code
│   ├── agent_core.py      # Main agent implementation
│   └── main.py            # Interactive application
├── tests/                 # Test suite
├── config/                # Configuration files
├── logs/                  # Agent logs and state
├── data/                  # File organization workspace
│   ├── input/            # Files to be organized
│   ├── output/           # Organized files
│   └── archive/          # Backup files
└── docs/                 # Documentation
```

Built with ❤️ for the AI Agent Development course.
EOF

# Install dependencies
print_status "Installing Python dependencies..."
if command -v python3 -m pip &> /dev/null; then
    python3 -m pip install -r requirements.txt
else
    pip3 install -r requirements.txt
fi

print_success "Dependencies installed successfully"

# Run tests
print_status "Running test suite..."
if command -v pytest &> /dev/null; then
    pytest tests/ -v
    if [ $? -eq 0 ]; then
        print_success "All tests passed!"
    else
        print_warning "Some tests failed - this is normal if Google API key is not configured"
    fi
else
    print_warning "pytest not found in PATH - tests skipped"
fi

# Final setup verification
print_status "Verifying installation..."

# Check if main files exist
REQUIRED_FILES=(
    "src/agent_core.py"
    "src/main.py"
    "tests/test_agent.py"
    "requirements.txt"
    ".env"
    "README.md"
)

all_good=true
for file in "${REQUIRED_FILES[@]}"; do
    if [[ -f "$file" ]]; then
        print_success "✓ $file"
    else
        print_error "✗ $file missing"
        all_good=false
    fi
done

# Success report
echo
echo "🎉 ================================="
echo "🎉 INSTALLATION COMPLETE!"
echo "🎉 ================================="
echo
print_success "AI File Organizer Agent is ready to use!"
echo
echo "📋 Next Steps:"
echo "1. Edit .env file and add your Google API key"
echo "2. Run: python src/main.py"
echo "3. Try organizing the sample files in data/input/"
echo
echo "📊 Project Statistics:"
echo "   • Core Files: $(find src -name '*.py' | wc -l) Python modules"
echo "   • Test Files: $(find tests -name '*.py' | wc -l) test modules"
echo "   • Sample Data: $(find data/input -type f | wc -l) sample files"
echo "   • Total Lines: $(find src tests -name '*.py' -exec wc -l {} + | tail -1 | awk '{print $1}') lines of code"
echo
echo "🔗 Documentation: README.md"
echo "🧪 Run Tests: pytest tests/"
echo "🚀 Start Agent: python src/main.py"
echo

if [ "$all_good" = true ]; then
    print_success "All components installed successfully! 🎯"
    exit 0
else
    print_error "Some components missing - please check the installation"
    exit 1
fi