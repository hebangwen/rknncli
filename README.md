# RKNN CLI

A command line tool for parsing and displaying RKNN and RKLLM model information.

## Features

- Parse both FlatBuffers binary data and JSON metadata from RKNN files
- Parse RKNN3 (`RKNX`) model containers
- Parse RKLLM v3 (`GGUF`-based) model directories
- Display embedded RKNN3/RKLLM LLM architecture and quantization metadata
- Validate LLM config values against model inputs, outputs and tokenizer data
- Extract detailed model information including format, compiler, runtime
- Display input/output tensor information with normalized layout and data type
- Visualize FlatBuffers graph with Graphviz (SVG output)
- Machine-readable `--json` output with selectable subgraphs
- Transformer regression coverage for Qwen3, BGE reranker and SenseVoice
- Python 3.8+ compatible

## Installation

### From PyPI (Recommended)

```bash
pip install rknncli
```

### Development Installation

```bash
git clone https://github.com/hebangwen/rknncli.git
cd rknncli
pip install -e .
```

## Usage

```bash
rknncli <path-to-rknn-model>
```

Example:

```bash
rknncli assets/yolov5s-640-640-rk3588.rknn
rknncli assets/yolov5-rknn3.rknn
rknncli assets/sensevoice-small-rknn3.rknn
rknncli assets/rkllm/Pleias-RAG-350M-w8a8.rkllm
```

Graph visualization:

```bash
rknncli assets/yolov5s-640-640-rk3588.rknn --draw yolov5s.svg
rknncli assets/qwen3-0.6b-rknn3.rknn --graph-index 1 --draw qwen3-decode.svg
rknncli assets/bge-reranker-v2-m3-rknn3.rknn --graph-index 6 --draw bge-128.svg
```

Note: Graph visualization requires Graphviz installed and `dot` available in `PATH`.
RKNN3 multi-graph models expose one graph per shape bucket; nodes with
unresolved inputs are drawn with a dashed border.

Machine-readable output:

```bash
rknncli assets/qwen3-0.6b-rknn3.rknn --json --graph-index 1
```

The JSON payload contains `info`, `inputs`, `outputs`, compact `graphs`
summaries, `selected_graph_index` and the full `selected_graph` detail.

## Output Format

The tool prints comprehensive model information including FlatBuffers metadata:

```
Model: rknn model
Target Platform: rk3588
Format: RKNPU v2
Source: ONNX
Compiler: 1.6.2-source_code(compiler version: 1.6.2b0 ...)
Runtime: rk3588
Number of graphs: 1

Input information
--------------------------------------------------------------------------------
  ValueInfo "images": type FLOAT32, shape [1, 3, 640, 640], layout NCHW,

Output information
--------------------------------------------------------------------------------
  ValueInfo "output0": type FLOAT32, shape [1, 255, 80, 80], layout NCHW,
  ValueInfo "286": type FLOAT32, shape [1, 255, 40, 40], layout NCHW,
  ValueInfo "288": type FLOAT32, shape [1, 255, 20, 20], layout NCHW,
```

RKNN3 models use the same output structure, with `Format: RKNN3`,
`Toolkit: ...`, and layouts taken from the RKNX tensor metadata.
Models with an embedded Hugging Face config also print an `LLM configuration`
section, for example:

```
Architecture: Qwen3ForCausalLM
LLM configuration
--------------------------------------------------------------------------------
  Model type: qwen3
  Layers: 28
  Hidden size: 1024
  Attention heads: 16
  KV heads: 8
  Vocab size: 151936
  Quantization: 4-bit, gptq, group 32
```

RKLLM v3 models print architecture and tensor-directory summaries instead of
input/output tensors. Graph visualization is not supported for RKLLM models.
Both parsers print `Warning:` lines when cross-field validation fails.

## Development

### Prerequisites

- Python 3.8+
- FlatBuffers compiler (for schema updates)

### Setup

```bash
# Clone the repository
git clone https://github.com/hebangwen/rknncli.git
cd rknncli

# Install in development mode
pip install -e .

# Run tests
pytest
```

### Updating FlatBuffers Schema

If you need to update the RKNN schema:

```bash
cd schemas
./generate_schema.sh
```

### Publishing to PyPI

To publish a new version:

```bash
# Build the package
python -m build

# Upload to PyPI
python -m twine upload dist/*
```

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for version history.

## License

MIT License - see LICENSE file for details.
