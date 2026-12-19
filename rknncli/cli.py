"""RKNN CLI - Command line interface for parsing RKNN models."""

import argparse
import sys
from pathlib import Path
from typing import Dict

from graphviz.backend import ExecutableNotFound

from rknncli import __version__
from rknncli.parser import RKNNParser


def print_merged_model_info(parser: RKNNParser) -> None:
    """Print merged model information from both FlatBuffers and JSON.

    Args:
        parser: RKNNParser instance with FlatBuffers support.
    """
    # Get basic model info from JSON
    print(f"Model: {parser.get_model_name()}")
    platforms = parser.get_target_platform()
    if platforms:
        print(f"Target Platform: {', '.join(platforms)}")

    # Get FlatBuffers info
    fb_info = parser.get_flatbuffers_info()
    if fb_info:
        print(f"Format: {fb_info.get('format', 'Unknown')}")
        print(f"Source: {fb_info.get('source', 'Unknown')}")
        print(f"Compiler: {fb_info.get('compiler', 'Unknown')}")
        print(f"Runtime: {fb_info.get('runtime', 'Unknown')}")
        if fb_info.get("toolkit"):
            print(f"Toolkit: {fb_info['toolkit']}")

        if fb_info.get("num_graphs", 0) > 0:
            print(f"Number of graphs: {fb_info['num_graphs']}")

    print()


def print_io_info(parser: RKNNParser) -> None:
    """Print input/output information using merged FlatBuffers and JSON data.

    Args:
        parser: RKNNParser instance.
    """
    inputs, outputs = parser.get_merged_io_info()

    def print_rknn_tensor(tensor: Dict):
        name = tensor.get("url", f"tensor_{tensor.get('tensor_id', 0)}")
        dtype = tensor.get("dtype", "")
        if isinstance(dtype, dict):
            dtype_str = dtype.get("vx_type", "").strip() or dtype.get("qnt_type", "").strip() or "FLOAT"
        else:
            dtype_str = str(dtype) if dtype else "FLOAT16"
        dtype_str = dtype_str.upper()

        size = tensor.get("size", [])
        shape_str = "[" + ", ".join(f"'{s}'" if isinstance(s, str) else str(s) for s in size) + "]"
        layout = tensor.get("layout", "")
        layout_str = f", layout {layout}" if layout else ""

        print(
            f'  ValueInfo "{name}": type {dtype_str}, shape {shape_str}{layout_str},'
        )

    print("Input information")
    print("-" * 80)
    for tensor in inputs:
        print_rknn_tensor(tensor)

    print()

    print("Output information")
    print("-" * 80)
    for tensor in outputs:
        print_rknn_tensor(tensor)


def main() -> int:
    """Main entry point.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    parser = argparse.ArgumentParser(
        prog="rknncli",
        description="A command line tool for parsing and displaying RKNN model information.",
    )
    parser.add_argument(
        "model",
        type=str,
        help="Path to the RKNN model file",
    )
    parser.add_argument(
        "-v", "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--draw",
        dest="draw_path",
        type=str,
        default="",
        help="Output SVG path for Graphviz visualization",
    )

    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: File not found: {model_path}", file=sys.stderr)
        return 1

    if not model_path.is_file():
        print(f"Error: Not a file: {model_path}", file=sys.stderr)
        return 1

    try:
        # Always parse both FlatBuffers and JSON data
        rknn_parser = RKNNParser(model_path, parse_flatbuffers=True)

        # Print merged model information
        print_merged_model_info(rknn_parser)

        # Print IO information
        print_io_info(rknn_parser)

        # Render Graphviz visualization if requested
        if args.draw_path:
            if rknn_parser.vpmn_graph is not None:
                print(
                    "Warning: VPMN models only provide operator nodes without edge connections. "
                    "The SVG will contain nodes only.",
                    file=sys.stderr,
                )
            svg_path = rknn_parser.render_graphviz(
                args.draw_path,
            )
            print()
            print(f"Graphviz SVG written to: {svg_path}")
    except ValueError as e:
        print(f"Error: Failed to parse RKNN file: {e}", file=sys.stderr)
        return 1
    except ExecutableNotFound:
        print(
            "Error: Graphviz executable not found. "
            "Please install Graphviz and ensure 'dot' is in PATH.",
            file=sys.stderr,
        )
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
