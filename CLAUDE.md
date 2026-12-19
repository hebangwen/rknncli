# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This is a Python project repository for working with RKNN (Rockchip Neural Network) files. The repository contains:
- A CLI tool (`rknncli`) for analyzing and visualizing RKNN model files
- A FlatBuffers schema file (`schemas/rknn.fbs`) defining the RKNN model format
- RKNN model files in the `assets/` directory (YOLOv5 variants)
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
│   ├── parser.py       # Unified RKNN2/RKNN3/JSON parser
│   ├── rknx.py         # RKNN3 (RKNX) container reader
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
```

### Run Tests
```bash
pytest
```

## Key Technical Details

- **FlatBuffers Schema**: The `schemas/rknn.fbs` file defines the structure of RKNN model files using FlatBuffers serialization format
- **RKNN Files**: Neural network model files in Rockchip's format (note: these are ignored by git as per `.gitignore:218`)
- **Dependencies**: flatbuffers, graphviz

## Working with RKNN Files

When working with RKNN model files:
1. They should be placed in the `assets/` directory
2. They will be automatically ignored by git (see `.gitignore:218`)
3. The FlatBuffers schema in `schemas/rknn.fbs` defines their structure
4. Use `rknncli` tool to analyze or visualize the models
