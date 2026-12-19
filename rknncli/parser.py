"""Unified RKNN parser for RKNN2, RKNN3 and JSON metadata files."""

import ast
import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from graphviz import Digraph

from rknncli.graph import Graph as ComputeGraph
from rknncli.layout import normalize_layout, resolve_layout
from rknncli.rkllm import RKLLMParser, is_rkllm_magic
from rknncli.rknx import RKNXParser
from rknncli.schema.rknn.Graph import Graph as FBGraph
from rknncli.schema.rknn.Model import Model


class RKNNParser:
    """Parser for RKNN model files with optional FlatBuffers support."""

    HEADER_SIZE = 64
    MAGIC_NUMBER = b"RKNN"
    RKNX_MAGIC = b"RKNX"

    def __init__(self, file_path: Union[str, Path], parse_flatbuffers: bool = True):
        """Initialize parser with RKNN file path.

        Args:
            file_path: Path to the RKNN model file.
            parse_flatbuffers: Whether to parse FlatBuffers data. Defaults to True.
        """
        self.file_path = Path(file_path)
        self.format = "unknown"
        self.header: Dict[str, Any] = {}
        self.model_info: Dict[str, Any] = {}
        self.fb_model: Optional[Model] = None
        self.vpmn_graph: Optional[ComputeGraph] = None
        self.rkllm: Optional[RKLLMParser] = None
        self.rknx: Optional[RKNXParser] = None
        self._fb_info_cache: Optional[Dict[str, Any]] = None
        self._generator_cache: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None
        self._json_layout_cache: Optional[Dict[str, str]] = None
        self._parse(parse_flatbuffers)

    def _parse(self, parse_flatbuffers: bool) -> None:
        """Detect the container format and dispatch to the matching parser."""

        with open(self.file_path, "rb") as handle:
            probe = handle.read(8)
            if probe.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"{"):
                handle.seek(0)
                try:
                    self.model_info = json.load(handle)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Failed to parse JSON model: {error}")
                self.format = "json"
                self.header = {
                    "magic": b"JSON",
                    "padding": b"",
                    "file_format": 0,
                    "file_length": 0,
                }
                return

            if probe.startswith(self.MAGIC_NUMBER):
                handle.seek(0)
                self._parse_rknn2(handle, parse_flatbuffers)
                return

            if probe.startswith(self.RKNX_MAGIC):
                self._parse_rknn3()
                return

            if is_rkllm_magic(probe[:4]):
                self._parse_rkllm()
                return

        raise ValueError(f"Invalid magic number: {probe[:4]!r}")

    def _parse_rknn2(self, handle, parse_flatbuffers: bool) -> None:
        """Parse RKNN2 (RKNN magic) files."""

        self.format = "rknn2"
        header_data = handle.read(self.HEADER_SIZE)
        if len(header_data) < self.HEADER_SIZE:
            raise ValueError(f"File too small: {self.file_path}")

        magic = header_data[0:4]
        if magic != self.MAGIC_NUMBER:
            raise ValueError(
                f"Invalid magic number: {magic!r}, expected {self.MAGIC_NUMBER!r}"
            )

        file_version = struct.unpack("<Q", header_data[8:16])[0]
        if (file_version >> 8) not in (0, 0x10):
            raise ValueError(f"unsupported rknn version {file_version}")

        file_length = struct.unpack("<Q", header_data[16:24])[0]
        self.header = {
            "magic": magic,
            "padding": header_data[4:8],
            "file_format": file_version,
            "file_length": file_length,
        }

        real_header_size = self.HEADER_SIZE
        if (file_version & 0xFF) <= 1 and file_length > 0:
            real_header_size = 24

        if parse_flatbuffers and file_length > 0:
            handle.seek(real_header_size)
            fb_data = handle.read(file_length)
            if len(fb_data) == file_length:
                if file_version == 6:
                    self.fb_model = Model.GetRootAs(fb_data, 0)
                elif fb_data[:4] == b"VPMN":
                    self.vpmn_graph = ComputeGraph.from_vpmn(fb_data)

        file_size = self.file_path.stat().st_size
        json_offset = real_header_size + file_length
        handle.seek(json_offset)
        json_size = struct.unpack("<Q", handle.read(8))[0]
        if json_size <= 0 or json_size > file_size - real_header_size - file_length - 8:
            raise ValueError(f"Invalid JSON size: {json_size}")

        json_data = handle.read(json_size)
        try:
            self.model_info = json.loads(json_data.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError(f"Failed to parse model info JSON: {error}")

    def _parse_rknn3(self) -> None:
        """Parse RKNN3 (RKNX magic) files."""

        self.rknx = RKNXParser(self.file_path)
        self.format = "rknn3"
        self.header = {
            "magic": b"RKNX",
            "padding": b"",
            "file_format": self.rknx.header.version,
            "file_length": self.file_path.stat().st_size,
        }

    def _parse_rkllm(self) -> None:
        """Parse RKLLM v3 (masked GGUF) files."""

        self.rkllm = RKLLMParser(self.file_path)
        self.format = "rkllm"
        self.header = {
            "magic": b"GGUF",
            "padding": b"",
            "file_format": self.rkllm.header.version,
            "file_length": self.file_path.stat().st_size,
        }

    def get_flatbuffers_info(self) -> Dict[str, Any]:
        """Get FlatBuffers model information."""

        if self._fb_info_cache is not None:
            return self._fb_info_cache

        if self.format == "rkllm" and self.rkllm is not None:
            self._fb_info_cache = self.rkllm.info()
            return self._fb_info_cache

        if self.format == "rknn3" and self.rknx is not None:
            info = self.rknx.info()
            info["graphs"] = [
                {
                    "num_tensors": len(graph.tensors),
                    "num_tasks": len(graph.tasks),
                    "num_inputs": len(graph.inputs),
                    "num_outputs": len(graph.outputs),
                }
                for graph in self.rknx.compute_graphs()
            ]
            self._fb_info_cache = info
            return info

        if not self.fb_model:
            self._fb_info_cache = {}
            return {}

        info: Dict[str, Any] = {}
        for key, value in (
            ("format", self.fb_model.Format()),
            ("generator", self.fb_model.Generator()),
            ("compiler", self.fb_model.Compiler()),
            ("runtime", self.fb_model.Runtime()),
            ("source", self.fb_model.Source()),
        ):
            if value:
                info[key] = value.decode("utf-8")

        info["num_graphs"] = self.fb_model.GraphsLength()
        if self.fb_model.InputJson():
            info["input_json"] = self.fb_model.InputJson().decode("utf-8")
        if self.fb_model.OutputJson():
            info["output_json"] = self.fb_model.OutputJson().decode("utf-8")

        graphs = []
        for graph_index in range(self.fb_model.GraphsLength()):
            graph = self.fb_model.Graphs(graph_index)
            if not graph:
                continue
            graph_info: Dict[str, Any] = {
                "num_tensors": graph.TensorsLength(),
                "num_nodes": graph.NodesLength(),
                "num_inputs": graph.InputsLength(),
                "num_outputs": graph.OutputsLength(),
            }
            graph_info["tensors"] = [
                {
                    "data_type": tensor.DataType(),
                    "kind": tensor.Kind(),
                    "name": tensor.Name().decode("utf-8") if tensor.Name() else "",
                    "shape": [tensor.Shape(k) for k in range(tensor.ShapeLength())],
                    "size": tensor.Size(),
                    "index": tensor.Index(),
                }
                for tensor in (
                    graph.Tensors(i) for i in range(graph.TensorsLength())
                )
                if tensor
            ]
            graph_info["nodes"] = [
                {
                    "type": node.Type().decode("utf-8") if node.Type() else "",
                    "name": node.Name().decode("utf-8") if node.Name() else "",
                    "num_inputs": node.InputsLength(),
                    "num_outputs": node.OutputsLength(),
                }
                for node in (graph.Nodes(i) for i in range(graph.NodesLength()))
                if node
            ]
            graphs.append(graph_info)
        info["graphs"] = graphs
        self._fb_info_cache = info
        return info

    def _generator_data(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Parse the generator JSON string once."""

        if self._generator_cache is not None:
            return self._generator_cache

        raw = self.get_flatbuffers_info().get("generator")
        if not raw:
            self._generator_cache = ({}, {})
            return self._generator_cache

        data: Any = None
        try:
            data = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            try:
                fixed = raw.replace("'", '"').replace("False", "false").replace(
                    "True", "true"
                )
                data = json.loads(fixed)
            except (json.JSONDecodeError, ValueError):
                data = None

        if not isinstance(data, dict):
            self._generator_cache = ({}, {})
            return self._generator_cache

        self._generator_cache = (
            data.get("attrs", {}) or {},
            data.get("quant_tab", {}) or {},
        )
        return self._generator_cache

    def _json_layouts(self) -> Dict[str, str]:
        """Collect per-tensor layouts from input_json/output_json."""

        if self._json_layout_cache is not None:
            return self._json_layout_cache

        layouts: Dict[str, str] = {}
        info = self.get_flatbuffers_info()
        for key in ("input_json", "output_json"):
            raw = info.get(key)
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(data, dict):
                continue
            for name, tensor in data.items():
                if isinstance(tensor, dict):
                    layout = normalize_layout(tensor.get("layout"))
                    if layout:
                        layouts[name] = layout

        self._json_layout_cache = layouts
        return layouts

    def get_input_info(self) -> List[Dict[str, Any]]:
        """Get model input information."""

        if self.rkllm is not None:
            return []

        if self.rknx is not None:
            return [tensor.as_io_info() for tensor in self.rknx.io_config().inputs]

        norm_tensors = {
            tensor["tensor_id"]: tensor
            for tensor in self.model_info.get("norm_tensor", [])
        }
        return [
            norm_tensors[connection["right_tensor_id"]]
            for connection in self.model_info.get("graph", [])
            if connection.get("left") == "input"
            and connection.get("right_tensor_id") in norm_tensors
        ]

    def get_output_info(self) -> List[Dict[str, Any]]:
        """Get model output information."""

        if self.rkllm is not None:
            return []

        if self.rknx is not None:
            return [tensor.as_io_info() for tensor in self.rknx.io_config().outputs]

        norm_tensors = {
            tensor["tensor_id"]: tensor
            for tensor in self.model_info.get("norm_tensor", [])
        }
        return [
            norm_tensors[connection["right_tensor_id"]]
            for connection in self.model_info.get("graph", [])
            if connection.get("left") == "output"
            and connection.get("right_tensor_id") in norm_tensors
        ]

    def get_model_name(self) -> str:
        """Get model name."""

        if self.rkllm is not None:
            return str(
                self.rkllm.metadata.get("general.name") or self.file_path.stem
            )
        if self.rknx is not None:
            return self.rknx.header.description or self.file_path.stem
        return self.model_info.get("name", "Unknown")

    def get_version(self) -> str:
        """Get model version."""

        if self.rkllm is not None:
            return str(self.rkllm.header.version)
        if self.rknx is not None:
            return str(self.rknx.header.version)
        return self.model_info.get("version", "Unknown")

    def get_target_platform(self) -> List[str]:
        """Get target platform."""

        if self.rkllm is not None:
            return []

        if self.rknx is not None:
            return [self.rknx.header.target_platform] if self.rknx.header.target_platform else []

        platforms = self.model_info.get("target_platform", [])
        if isinstance(platforms, str):
            return [platforms]
        return platforms

    def get_generator_info(self) -> Optional[Dict[str, Any]]:
        """Get the parsed generator dictionary, if present."""

        if not self.fb_model:
            return None
        raw = self.get_flatbuffers_info().get("generator")
        if not raw:
            return None
        try:
            data = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return None
        return data if isinstance(data, dict) else None

    def _merge_tensor(
        self,
        tensor: Dict[str, Any],
        attrs: Dict[str, Any],
        quant_tab: Dict[str, Any],
        layouts: Dict[str, str],
    ) -> Dict[str, Any]:
        """Merge FlatBuffers layout/quant data into one JSON tensor."""

        merged = dict(tensor)
        name = merged.get("url", "")
        attr = attrs.get(name, {}) if isinstance(attrs.get(name, {}), dict) else {}
        quant = quant_tab.get(name, {}) if isinstance(quant_tab.get(name, {}), dict) else {}

        merged["layout"] = resolve_layout(
            attr.get("layout") or layouts.get(name),
            merged.get("size", []),
        )
        merged["layout_ori"] = normalize_layout(attr.get("layout_ori"))

        if quant:
            merged["dtype"] = quant.get("dtype", merged.get("dtype", {}))
            merged["quant_info"] = {
                "qmethod": quant.get("qmethod", ""),
                "qtype": quant.get("qtype", ""),
                "scale": quant.get("scale", []),
                "zero_point": quant.get("zero_point", []),
            }
        return merged

    def get_merged_io_info(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Get merged input/output information from all available sources."""

        if self.rkllm is not None:
            return [], []

        if self.rknx is not None:
            return self.get_input_info(), self.get_output_info()

        inputs = self.get_input_info()
        outputs = self.get_output_info()

        attrs, quant_tab = self._generator_data()
        layouts = self._json_layouts()
        merged_inputs = [
            self._merge_tensor(tensor, attrs, quant_tab, layouts)
            for tensor in inputs
        ]
        merged_outputs = [
            self._merge_tensor(tensor, attrs, quant_tab, layouts)
            for tensor in outputs
        ]
        model_layout = next(
            (tensor["layout"] for tensor in merged_inputs if tensor.get("layout")),
            "",
        )
        if model_layout:
            for tensor in merged_outputs:
                if not tensor.get("layout") and len(tensor.get("size", [])) == 4:
                    tensor["layout"] = model_layout
        return merged_inputs, merged_outputs

    def _get_graph(self, graph_index: int = 0) -> FBGraph:
        """Get graph by index from FlatBuffers model."""

        if not self.fb_model:
            raise ValueError("FlatBuffers model data not available")
        if graph_index < 0 or graph_index >= self.fb_model.GraphsLength():
            raise ValueError(
                f"Graph index out of range: {graph_index} "
                f"(total {self.fb_model.GraphsLength()})"
            )
        graph = self.fb_model.Graphs(graph_index)
        if not graph:
            raise ValueError(f"Graph not found at index {graph_index}")
        return graph

    def graph_count(self) -> int:
        """Return the number of selectable graphs."""

        if self.rkllm is not None:
            return 0
        if self.rknx is not None:
            return len(self.rknx.compute_graphs())
        if self.fb_model is not None:
            return self.fb_model.GraphsLength()
        if self.vpmn_graph is not None:
            return 1
        if self.model_info and "nodes" in self.model_info and "connection" in self.model_info:
            return 1
        return 0

    @staticmethod
    def _rknx_tensor_json(tensor: Any) -> Dict[str, Any]:
        return {
            "index": tensor.index,
            "name": tensor.name,
            "shape": list(tensor.shape),
            "orig_shape": list(tensor.orig_shape),
            "type": tensor.type_name,
            "layout": tensor.layout_name,
            "category": tensor.category_name,
        }

    def _rknx_graph_summary(self, index: int) -> Dict[str, Any]:
        if self.rknx is None:
            return {}
        graph = self.rknx.compute_graphs()[index]
        return {
            "index": index,
            "num_tensors": len(graph.tensors),
            "num_tasks": len(graph.tasks),
            "num_nodes": len(graph.tasks),
            "num_inputs": len(graph.inputs),
            "num_outputs": len(graph.outputs),
            "inputs": [
                self._rknx_tensor_json(graph.tensors[tensor_index])
                for tensor_index in graph.inputs
                if 0 <= tensor_index < len(graph.tensors)
            ],
            "outputs": [
                self._rknx_tensor_json(graph.tensors[tensor_index])
                for tensor_index in graph.outputs
                if 0 <= tensor_index < len(graph.tensors)
            ],
        }

    def _rknx_graph_detail(self, index: int) -> Dict[str, Any]:
        if self.rknx is None:
            return {}
        graph = self.rknx.compute_graphs()[index]
        detail = self._rknx_graph_summary(index)
        detail["mode"] = graph.mode
        detail["tensors"] = [
            self._rknx_tensor_json(tensor) for tensor in graph.tensors
        ]
        detail["tasks"] = [
            {
                "index": task.index,
                "name": task.name,
                "type": task.type_name,
                "core": task.plan_core_id,
                "inputs": list(task.inputs),
                "outputs": list(task.outputs),
            }
            for task in graph.tasks
        ]
        return detail

    def _fb_graph_detail(self, index: int) -> Dict[str, Any]:
        graph = self._get_graph(index)
        info = self.get_flatbuffers_info().get("graphs", [])
        graph_info = dict(info[index]) if index < len(info) else {}
        tensor_map = {
            tensor["index"]: tensor
            for tensor in graph_info.get("tensors", [])
        }
        graph_info.update(
            {
                "index": index,
                "inputs": [
                    tensor_map.get(
                        graph.Inputs(input_index),
                        {"index": graph.Inputs(input_index)},
                    )
                    for input_index in range(graph.InputsLength())
                ],
                "outputs": [
                    tensor_map.get(
                        graph.Outputs(output_index),
                        {"index": graph.Outputs(output_index)},
                    )
                    for output_index in range(graph.OutputsLength())
                ],
            }
        )
        return graph_info

    def get_graph_summaries(self) -> List[Dict[str, Any]]:
        """Return compact summaries for every selectable graph."""

        if self.rknx is not None:
            return [
                self._rknx_graph_summary(index)
                for index in range(len(self.rknx.compute_graphs()))
            ]

        info = self.get_flatbuffers_info()
        summaries = []
        for index, graph in enumerate(info.get("graphs", [])):
            summaries.append(
                {
                    "index": index,
                    "num_tensors": graph.get("num_tensors", 0),
                    "num_nodes": graph.get("num_nodes", 0),
                    "num_inputs": graph.get("num_inputs", 0),
                    "num_outputs": graph.get("num_outputs", 0),
                }
            )
        if not summaries and self.graph_count():
            graph = self.build_graph(0)
            summaries.append(
                {
                    "index": 0,
                    "num_tensors": len(graph.tensors),
                    "num_nodes": len(graph.nodes),
                    "num_inputs": 0,
                    "num_outputs": 0,
                }
            )
        return summaries

    def get_graph_detail(self, graph_index: int = 0) -> Dict[str, Any]:
        """Return detailed information for one selected graph."""

        count = self.graph_count()
        if graph_index < 0 or graph_index >= count:
            raise ValueError(
                f"Graph index out of range: {graph_index} (total {count})"
            )
        if self.rknx is not None:
            return self._rknx_graph_detail(graph_index)
        if self.fb_model is not None:
            return self._fb_graph_detail(graph_index)

        graph = self.build_graph(graph_index)
        return {
            "index": graph_index,
            "num_tensors": len(graph.tensors),
            "num_nodes": len(graph.nodes),
            "tensors": [
                {
                    "index": tensor.index,
                    "name": tensor.name,
                    "shape": list(tensor.shape),
                }
                for tensor in graph.tensors.values()
            ],
            "nodes": [
                {
                    "index": node.index,
                    "name": node.name,
                    "type": node.op_type,
                    "inputs": list(node.inputs),
                    "outputs": list(node.outputs),
                }
                for node in graph.nodes
            ],
        }

    def build_graph(self, graph_index: int = 0) -> ComputeGraph:
        """Build a compute graph for the requested graph index."""

        if self.rkllm is not None:
            raise ValueError("Graph visualization is not supported for RKLLM models")
        if self.rknx is not None:
            return self.rknx.build_graph(graph_index)
        if self.fb_model:
            return ComputeGraph.from_flatbuffers(self._get_graph(graph_index))
        if self.vpmn_graph:
            return self.vpmn_graph
        if self.model_info and "nodes" in self.model_info and "connection" in self.model_info:
            return ComputeGraph.from_json(self.model_info)
        raise ValueError("No graph data available for visualization")

    def build_graphviz_graph(self, graph_index: int = 0) -> Digraph:
        """Build a Graphviz graph for the requested graph index."""

        graph = self.build_graph(graph_index)
        graph.infer_shapes()
        return graph.to_graphviz(use_shape_labels=True)

    def render_graphviz(
        self, output_path: Union[str, Path], graph_index: int = 0
    ) -> Path:
        """Render Graphviz SVG for the requested graph index."""

        output_path = Path(output_path)
        if output_path.suffix.lower() != ".svg":
            output_path = output_path.with_suffix(".svg")

        if not output_path.parent.exists():
            output_path.parent.mkdir(parents=True, exist_ok=True)

        graph = self.build_graph(graph_index)
        graph.infer_shapes()
        output_base = output_path.with_suffix("")
        rendered_path = graph.render_svg(str(output_base))
        return Path(rendered_path)
