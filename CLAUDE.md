# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This is a Python project repository for working with RKNN and RKLLM (Rockchip) files. The repository contains:
- A CLI tool (`rknncli`) for analyzing and visualizing RKNN/RKLLM model files
- A FlatBuffers schema file (`schemas/rknn.fbs`) defining the RKNN model format
- RKNN/RKLLM model files in the `assets/` directory
- A Python virtual environment (`.venv/`)

## Project Structure

```
/Users/hebangwen/Code/rknncli/
├── .venv/              # Python virtual environment
├── assets/             # RKNN model files
├── rknncli/            # Python package
│   ├── __init__.py
│   ├── _version.py     # Auto-generated version
│   ├── cli.py          # Command-line interface
│   ├── parser.py       # Unified RKNN2/RKNN3/RKLLM/JSON parser
│   ├── rknx.py         # RKNN3 (RKNX) container reader
│   ├── rkllm.py        # RKLLM v3 (masked GGUF) directory reader
│   ├── layout.py       # Tensor layout normalization
│   ├── graph.py        # Graph representation and Graphviz visualization
│   └── metadata.py     # Operator categories and colors
├── schemas/            # FlatBuffers schema
│   └── rknn.fbs        # FlatBuffers schema for RKNN format
├── tests/              # Test suite
├── pyproject.toml      # Project configuration
├── README.md           # Documentation
└── .gitignore          # Git ignore rules
```

## Development Setup

The repository uses a Python virtual environment. To activate it:
```bash
source .venv/bin/activate
```

Install the package in development mode:
```bash
pip install -e .
```

## Common Commands

### Analyze RKNN Model
```bash
rknncli assets/model.rknn
```

### Generate Model Visualization
```bash
rknncli --draw output.svg assets/model.rknn
rknncli assets/model.rknn --graph-index 1 --draw subgraph.svg
```

### Machine-readable Output
```bash
rknncli assets/model.rknn --json
rknncli assets/model.rknn --json --graph-index 1
```

### Run Tests
```bash
pytest
```

## Key Technical Details

- **FlatBuffers Schema**: The `schemas/rknn.fbs` file defines the structure of RKNN model files using FlatBuffers serialization format
- **RKNN Files**: Neural network model files in Rockchip's format (note: these are ignored by git as per `.gitignore:218`)
- **Dependencies**: flatbuffers, graphviz
- **RKNN3 LLM config**: header table field 10 points to a config table whose
  field 11 holds the Hugging Face `config.json`; parsed values are exposed as
  `info["llm"]` and cross-checked into `info["llm_validation"]`
- **RKLLM layout**: GGUF v3 directory with a fixed 256-byte XOR mask applied
  only to the magic and all strings; numeric fields and tensor payloads are
  unmasked
- **Graph selection**: `parser.graph_count()`, `get_graph_summaries()` and
  `get_graph_detail(index)` back both `--json` and `--graph-index`
- **Draw semantics**: RKNN3 input/output tensors become explicit
  `InputOperator`/`OutputOperator` nodes; nodes whose inputs have no producer
  are drawn with a dashed border and an unresolved-input count

## Working with RKNN Files

When working with RKNN model files:
1. They should be placed in the `assets/` directory
2. They will be automatically ignored by git (see `.gitignore:218`)
3. The FlatBuffers schema in `schemas/rknn.fbs` defines their structure
4. Use `rknncli` tool to analyze or visualize the models
