# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] - 2026-12-19

### Added
- RKLLM v3 container parsing, including masked GGUF metadata, architecture
  details and tensor-directory summaries
- Synthetic RKLLM fixture and parser/CLI regression tests
- RKNN3 embedded LLM architecture, quantization and config-validation output
- RKLLM metadata and tensor-shape validation, including tokenizer vocabulary
  and embedding/output dimension checks
- Qwen3-0.6B and BGE-reranker-v2-m3 RKNN3 Transformer fixtures in CI
- `--json` machine-readable output and `--graph-index` subgraph selection

### Changed
- RKNN3 graph visualization adds input/output nodes, remaps per-core task
  tensors and filters fake multi-core synchronization tasks
- Graph nodes with unresolved inputs now render with a dashed border and an
  explicit unresolved-input count

## [0.4.0] - 2026-12-19

### Added
- RKNN3 (`RKNX`) container parsing, including header I/O and compute graphs
- Unified tensor layout normalization and layout output for RKNN2/RKNN3
- `Toolkit` information in model summaries when available
- CI fixture and regression tests for the SenseVoice-small RKNN3 Transformer
  model

### Changed
- `RKNNParser` now dispatches RKNN2, RKNN3 and JSON files through one entry point
- `_version.py` is the single version source used by packaging
- Manifest includes `schemas/` sources and test fixtures

### Fixed
- CPU/RV1106 output tensors inherit the input layout when FlatBuffers metadata
  is unavailable
- Version metadata no longer mixes static, setuptools-scm and stale egg-info
  values

## [0.3.3] - 2026-02-06

### Added
- JSON model parsing for extracted metadata files
- Graph visualization from JSON connections with shape-aware labels

### Changed
- RKNN header probing now restores stream position to avoid parse errors

## [0.3.2] - 2026-02-06

### Changed
- Added operator color metadata
- Warn when VPMN graphs have no edge connections

## [0.3.1] - 2026-02-05

### Added
- Compute graph builder with shape inference
- Shape-aware edge labels in SVG visualization

### Changed
- Parser now builds and renders graphs via `rknncli.graph.Graph`
- Removed weight/bias nodes from visualization (compute nodes only)

## [0.3.0] - 2026-02-05

### Added
- Graphviz-based SVG visualization for FlatBuffers graphs
- `--draw` flag to render graph SVG output

### Changed
- Graph visualization layout to vertical orientation
- Highlight `InputOperator` and `OutputOperator` compute nodes in SVG output

## [0.2.0] - 2024-02-03

### Added
- FlatBuffers schema support for parsing binary RKNN model data
- Merged model information display combining FlatBuffers and JSON data
- Layout information (NCHW) extracted from FlatBuffers Generator field
- Data type information from FlatBuffers quant_tab (float32/float16)
- generate_schema.sh script for regenerating Python code from rknn.fbs
- Complete documentation for schema generation in schemas/README.md

### Changed
- Default behavior now parses both FlatBuffers and JSON data
- Removed --fb and --fb-only command line options
- Optimized output format: Layout info on same line as tensor info
- Version information consolidated into compiler field display
- Updated Python compatibility to 3.8+

### Fixed
- Python 3.8 compatibility issues with type annotations
- Import path fixes for FlatBuffers generated modules

## [0.1.0] - 2024-01-XX

### Added
- Initial release with basic RKNN model parsing
- JSON model information extraction
- Input/Output tensor information display
- Command line interface with basic options
