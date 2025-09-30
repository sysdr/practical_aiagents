# AI File Organizer Agent

A production-ready AI agent that intelligently organizes files using OpenAI's GPT models.

## Features

- **Intelligent Analysis**: Automatically analyzes directory structures and file patterns
- **AI-Powered Decisions**: Uses GPT models to make smart organization choices
- **Safe Operations**: Implements backup, dry-run, and rollback mechanisms
- **Audit Trails**: Complete logging and state management
- **Interactive Interface**: Rich command-line interface with real-time feedback

## Quick Start

1. Set your OpenAI API key in `.env`:
   ```
   OPENAI_API_KEY=your_key_here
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
