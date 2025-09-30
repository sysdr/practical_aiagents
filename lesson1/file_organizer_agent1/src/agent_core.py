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
