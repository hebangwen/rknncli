# RKNN CLI

A command line tool for parsing and displaying RKNN model information with FlatBuffers support.

## Features

- Parse both FlatBuffers binary data and JSON metadata from RKNN files
- Parse RKNN3 (`RKNX`) model containers
- Extract detailed model information including format, compiler, runtime
- Display input/output tensor information with normalized layout and data type
- Visualize FlatBuffers graph with Graphviz (SVG output)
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
```

Graph visualization:

```bash
rknncli assets/yolov5s-640-640-rk3588.rknn --draw yolov5s.svg
```

Note: Graph visualization requires Graphviz installed and `dot` available in `PATH`.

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
