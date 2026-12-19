"""RKNN CLI - Command line interface for parsing RKNN models."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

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
        for label, key in (
            ("Format", "format"),
            ("Source", "source"),
            ("Compiler", "compiler"),
            ("Runtime", "runtime"),
        ):
            if fb_info.get(key):
                print(f"{label}: {fb_info[key]}")
        if fb_info.get("toolkit"):
            print(f"Toolkit: {fb_info['toolkit']}")

        architecture = fb_info.get("architecture")
        llm = fb_info.get("llm") or {}
        if not architecture and llm.get("architectures"):
            architecture = ", ".join(llm["architectures"])
        if architecture:
            print(f"Architecture: {architecture}")

        if fb_info.get("tensor_count") is not None:
            print(f"Tensors: {fb_info['tensor_count']}")

        if fb_info.get("num_graphs", 0) > 0:
            print(f"Number of graphs: {fb_info['num_graphs']}")

    print()


def print_llm_info(parser: RKNNParser) -> None:
    """Print embedded RKNN3 LLM configuration details."""

    info = parser.get_flatbuffers_info()
    llm = info.get("llm")
    if not llm:
        return

    fields = (
        ("Model type", llm.get("model_type")),
        ("Layers", llm.get("num_hidden_layers")),
        ("Hidden size", llm.get("hidden_size")),
        ("Intermediate size", llm.get("intermediate_size")),
        ("Attention heads", llm.get("num_attention_heads")),
        ("KV heads", llm.get("num_key_value_heads")),
        ("Head dim", llm.get("head_dim")),
        ("Vocab size", llm.get("vocab_size")),
        ("Max positions", llm.get("max_position_embeddings")),
        ("Activation", llm.get("hidden_act")),
    )

    print("LLM configuration")
    print("-" * 80)
    for label, value in fields:
        if value is not None and value != "" and value != 0:
            print(f"  {label}: {value}")

    quantization = llm.get("quantization") or {}
    parts = []
    if quantization.get("bits"):
        parts.append(f"{quantization['bits']}-bit")
    if quantization.get("quant_method"):
        parts.append(str(quantization["quant_method"]))
    if quantization.get("group_size"):
        parts.append(f"group {quantization['group_size']}")
    if parts:
        print(f"  Quantization: {', '.join(parts)}")

    for issue in info.get("llm_validation", []):
        print(f"  Warning: {issue}")
    print()


def print_io_info(parser: RKNNParser) -> None:
    """Print input/output information using merged FlatBuffers and JSON data.

    Args:
        parser: RKNNParser instance.
    """
    if parser.rkllm is not None:
        print_rkllm_info(parser)
        return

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


def print_rkllm_info(parser: RKNNParser) -> None:
    """Print RKLLM architecture and tensor-directory information."""

    if parser.rkllm is None:
        return

    info = parser.get_flatbuffers_info()
    fields = (
        ("Layers", info.get("block_count")),
        ("Context length", info.get("context_length")),
        ("Embedding size", info.get("embedding_length")),
        ("Feed-forward size", info.get("feed_forward_length")),
        ("Attention heads", info.get("head_count")),
        ("KV heads", info.get("head_count_kv")),
        ("Key length", info.get("key_length")),
        ("Value length", info.get("value_length")),
        ("Vocab size", info.get("vocab_size")),
        ("File type", info.get("file_type")),
        ("Quantization", info.get("quantization")),
        ("Max context", info.get("max_context")),
        ("Core count", info.get("core_num")),
        ("Tokenizer", info.get("tokenizer")),
        ("Metadata entries", info.get("metadata_count")),
    )

    print("Model information")
    print("-" * 80)
    for label, value in fields:
        if value is not None and value != "":
            print(f"  {label}: {value}")

    print()
    print("Tensor summary")
    print("-" * 80)
    for type_name, count in parser.rkllm.tensor_summary():
        print(f"  {type_name}: {count}")

    for issue in info.get("llm_validation", []):
        print(f"  Warning: {issue}")


def print_graph_info(parser: RKNNParser, graph_index: int) -> None:
    """Print details for a selected graph."""

    detail = parser.get_graph_detail(graph_index)
    print(f"Graph {graph_index}")
    print("-" * 80)
    print(f"  Tensors: {detail.get('num_tensors', 0)}")
    if "num_tasks" in detail:
        print(f"  Tasks: {detail['num_tasks']}")
    if "num_nodes" in detail and "num_tasks" not in detail:
        print(f"  Nodes: {detail['num_nodes']}")

    for label, key in (("Inputs", "inputs"), ("Outputs", "outputs")):
        names = [
            tensor.get("name") or tensor.get("url") or f"tensor_{tensor.get('index', 0)}"
            for tensor in detail.get(key, [])
        ]
        print(f"  {label}: {', '.join(names) if names else '(none)'}")
    print()


def build_json_payload(
    parser: RKNNParser, graph_index: Optional[int]
) -> Dict[str, Any]:
    """Build a stable machine-readable representation of the model."""

    inputs, outputs = parser.get_merged_io_info()
    count = parser.graph_count()
    selected = graph_index if count else None
    payload: Dict[str, Any] = {
        "file": str(parser.file_path),
        "format": parser.format,
        "name": parser.get_model_name(),
        "version": parser.get_version(),
        "target_platform": parser.get_target_platform(),
        "info": parser.get_flatbuffers_info(),
        "inputs": inputs,
        "outputs": outputs,
        "graphs": parser.get_graph_summaries(),
        "selected_graph_index": selected,
        "selected_graph": (
            parser.get_graph_detail(selected) if selected is not None else None
        ),
    }
    if parser.rkllm is not None:
        payload["tensor_summary"] = parser.rkllm.tensor_type_counts()
    return payload


def resolve_graph_index(
    parser: RKNNParser, requested: Optional[int]
) -> Optional[int]:
    """Validate a requested graph index and return the effective index."""

    count = parser.graph_count()
    if requested is None:
        return 0 if count else None
    if requested < 0 or requested >= count:
        raise ValueError(
            f"Graph index out of range: {requested} (total {count})"
        )
    return requested


def main() -> int:
    """Main entry point.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    parser = argparse.ArgumentParser(
        prog="rknncli",
        description=(
            "A command line tool for parsing and displaying RKNN and RKLLM "
            "model information."
        ),
    )
    parser.add_argument(
        "model",
        type=str,
        help="Path to the RKNN or RKLLM model file",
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
    parser.add_argument(
        "--graph-index",
        type=int,
        default=None,
        help="Graph/subgraph index for --draw and --json output",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Print machine-readable JSON instead of the text summary",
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

        try:
            graph_index = resolve_graph_index(
                rknn_parser, args.graph_index
            )
        except ValueError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1

        if args.json_output:
            print(
                json.dumps(
                    build_json_payload(rknn_parser, graph_index),
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )
            )
        else:
            # Print merged model information
            print_merged_model_info(rknn_parser)
            print_llm_info(rknn_parser)

            # Print IO information
            print_io_info(rknn_parser)

            if args.graph_index is not None and graph_index is not None:
                print_graph_info(rknn_parser, graph_index)

        # Render Graphviz visualization if requested
        if args.draw_path:
            if rknn_parser.rkllm is not None:
                print(
                    "Error: Graph visualization is not supported for RKLLM models.",
                    file=sys.stderr,
                )
                return 1
            if rknn_parser.vpmn_graph is not None:
                print(
                    "Warning: VPMN models only provide operator nodes without edge connections. "
                    "The SVG will contain nodes only.",
                    file=sys.stderr,
                )
            svg_path = rknn_parser.render_graphviz(
                args.draw_path,
                graph_index=graph_index or 0,
            )
            if not args.json_output:
                print()
            print(
                f"Graphviz SVG written to: {svg_path}",
                file=sys.stderr if args.json_output else sys.stdout,
            )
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
