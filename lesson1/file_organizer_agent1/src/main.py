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
