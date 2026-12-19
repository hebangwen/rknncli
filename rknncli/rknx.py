"""RKNN3 (RKNX) container parsing.

RKNN3 models use a different container from RKNN2:

    [RKNX magic][header flatbuffer at 0x50]
    [RKNX_SUB magic][sub-model flatbuffer at +0x58]

The flatbuffer layouts below are intentionally small readers for the fields
used by rknncli.  They are kept in this module so the main parser can treat
RKNN2 and RKNN3 models through the same interface.
"""

import json
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from flatbuffers import number_types
from flatbuffers.table import Table

RKNX_MAGIC = b"RKNX\x00\x00\x00\x00"
RKNX_SUB_MAGIC = b"RKNX_SUB"
HEADER_OFFSET = 0x50
SUBMODEL_OFFSET = 0x58

TENSOR_TYPES = {
    0: "undefined",
    1: "float32",
    2: "uint8",
    3: "int8",
    6: "int32",
    7: "int64",
    10: "float16",
    12: "uint32",
}

TENSOR_LAYOUTS = {
    0: "",
    1: "NHWC",
    2: "NCHW",
    3: "CHWN",
    4: "HWIO",
    5: "OIHW",
}

TENSOR_CATEGORIES = {
    0: "unknown",
    1: "input",
    2: "output",
    3: "internal",
    4: "weight",
    5: "regcmd",
    6: "misc",
    7: "task_internal",
    8: "kv_cache",
    9: "const_input",
}

INFERENCE_MODES = {
    0: "static",
    1: "dynamic_bucket",
    2: "dynamic_native",
}

TASK_TYPES = {
    0: "single",
    1: "mpi",
    2: "parallel",
    3: "cpu",
    4: "signal",
}

OPERATOR_TARGETS = {
    0: "cpu",
    1: "npu",
}


class _Table:
    """Minimal field reader for generated FlatBuffers tables."""

    def __init__(self, buf: bytes, pos: int):
        self.buf = buf
        self.table = Table(buf, pos)

    @classmethod
    def root(cls, buf: bytes, start: int) -> "_Table":
        if start + 4 > len(buf):
            raise ValueError("FlatBuffers root offset is outside the file")
        root = struct.unpack_from("<I", buf, start)[0]
        if root == 0 or start + root >= len(buf):
            raise ValueError("Invalid FlatBuffers root offset")
        return cls(buf, start + root)

    def _offset(self, index: int) -> int:
        return self.table.Offset(4 + 2 * index)

    def _get(self, index: int, flags: Any, default: Any = 0) -> Any:
        offset = self._offset(index)
        if offset == 0:
            return default
        return self.table.Get(flags, offset + self.table.Pos)

    def u8(self, index: int, default: int = 0) -> int:
        return int(self._get(index, number_types.Uint8Flags, default))

    def i8(self, index: int, default: int = 0) -> int:
        return int(self._get(index, number_types.Int8Flags, default))

    def i32(self, index: int, default: int = 0) -> int:
        return int(self._get(index, number_types.Int32Flags, default))

    def u32(self, index: int, default: int = 0) -> int:
        return int(self._get(index, number_types.Uint32Flags, default))

    def u64(self, index: int, default: int = 0) -> int:
        return int(self._get(index, number_types.Uint64Flags, default))

    def boolean(self, index: int, default: bool = False) -> bool:
        return bool(self._get(index, number_types.BoolFlags, default))

    def string(self, index: int) -> str:
        offset = self._offset(index)
        if offset == 0:
            return ""
        value = self.table.String(offset + self.table.Pos)
        if not value:
            return ""
        return value.decode("utf-8", errors="replace")

    def table_field(self, index: int) -> Optional["_Table"]:
        offset = self._offset(index)
        if offset == 0:
            return None
        pos = self.table.Indirect(offset + self.table.Pos)
        return _Table(self.buf, pos)

    def tables(self, index: int) -> List["_Table"]:
        offset = self._offset(index)
        if offset == 0:
            return []
        start = self.table.Vector(offset)
        count = self.table.VectorLen(offset)
        return [
            _Table(self.buf, self.table.Indirect(start + i * 4))
            for i in range(count)
        ]

    def _scalars(self, index: int, flags: Any, size: int) -> List[Any]:
        offset = self._offset(index)
        if offset == 0:
            return []
        start = self.table.Vector(offset)
        count = self.table.VectorLen(offset)
        return [self.table.Get(flags, start + i * size) for i in range(count)]

    def i32s(self, index: int) -> List[int]:
        return [
            int(value)
            for value in self._scalars(index, number_types.Int32Flags, 4)
        ]

    def i64s(self, index: int) -> List[int]:
        return [
            int(value)
            for value in self._scalars(index, number_types.Int64Flags, 8)
        ]

    def u32s(self, index: int) -> List[int]:
        return [
            int(value)
            for value in self._scalars(index, number_types.Uint32Flags, 4)
        ]

    def f32s(self, index: int) -> List[float]:
        return [
            float(value)
            for value in self._scalars(index, number_types.Float32Flags, 4)
        ]


@dataclass
class RKNXTensor:
    """One tensor from a RKNN3 I/O config or compute graph."""

    index: int
    name: str
    type_id: int
    layout_id: int
    category_id: int
    shape: List[int] = field(default_factory=list)
    orig_shape: List[int] = field(default_factory=list)
    stride: List[int] = field(default_factory=list)
    plan_size: int = 0
    plan_offset: int = 0
    plan_core_id: int = 0
    qmethod: str = ""
    qtype: str = ""
    scale: List[float] = field(default_factory=list)
    zero_point: List[int] = field(default_factory=list)
    min_values: List[float] = field(default_factory=list)
    max_values: List[float] = field(default_factory=list)

    @property
    def type_name(self) -> str:
        return TENSOR_TYPES.get(self.type_id, f"type_{self.type_id}")

    @property
    def layout_name(self) -> str:
        return TENSOR_LAYOUTS.get(self.layout_id, "")

    @property
    def category_name(self) -> str:
        return TENSOR_CATEGORIES.get(self.category_id, f"category_{self.category_id}")

    def as_io_info(self) -> Dict[str, Any]:
        return {
            "tensor_id": self.index,
            "url": self.name,
            "dtype": self.type_name,
            "size": list(self.shape or self.orig_shape),
            "layout": self.layout_name,
            "quant_info": {
                "qmethod": self.qmethod,
                "qtype": self.qtype,
                "scale": list(self.scale),
                "zero_point": list(self.zero_point),
            },
        }


@dataclass
class RKNXOperator:
    index: int
    name: str
    op_type: str
    target_id: int
    inputs: List[int] = field(default_factory=list)
    outputs: List[int] = field(default_factory=list)


@dataclass
class RKNXTask:
    index: int
    name: str
    type_id: int
    plan_core_id: int
    inputs: List[int] = field(default_factory=list)
    outputs: List[int] = field(default_factory=list)
    operators: List[RKNXOperator] = field(default_factory=list)

    @property
    def type_name(self) -> str:
        return TASK_TYPES.get(self.type_id, f"task_{self.type_id}")


@dataclass
class RKNXComputeGraph:
    index: int
    mode: int
    tensors: List[RKNXTensor] = field(default_factory=list)
    tasks: List[RKNXTask] = field(default_factory=list)
    inputs: List[int] = field(default_factory=list)
    outputs: List[int] = field(default_factory=list)


@dataclass
class RKNXSubModel:
    index: int
    vrv_id: int
    npu_number_per_vrv: int
    inference_mode: int
    command_size: int
    weight_size: int
    internal_size: int
    kvcache_size: int
    compute_graphs: List[RKNXComputeGraph] = field(default_factory=list)


@dataclass
class RKNXIOConfig:
    shape_id: int
    inputs: List[RKNXTensor] = field(default_factory=list)
    outputs: List[RKNXTensor] = field(default_factory=list)


@dataclass
class RKNXLlmConfig:
    config_json: str
    config: Dict[str, Any]
    architectures: List[str] = field(default_factory=list)
    model_type: str = ""
    hidden_size: int = 0
    intermediate_size: int = 0
    num_hidden_layers: int = 0
    num_attention_heads: int = 0
    num_key_value_heads: int = 0
    head_dim: int = 0
    vocab_size: int = 0
    max_position_embeddings: int = 0
    hidden_act: str = ""
    quantization: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "architectures": list(self.architectures),
            "model_type": self.model_type,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "hidden_act": self.hidden_act,
            "quantization": self.quantization,
            "config": self.config,
        }


@dataclass
class RKNXHeader:
    version: int
    description: str
    compiler_version: str
    toolkit_version: str
    framework_layout: int
    target_platform: str
    vrv_number: int
    npu_core_number: int
    submodel_number: int
    inference_mode: int
    default_shape_id: int
    custom_string: str = ""
    io_configs: List[RKNXIOConfig] = field(default_factory=list)
    llm_config: Optional[RKNXLlmConfig] = None


class RKNXParser:
    """Parse a RKNN3 (RKNX) model file."""

    def __init__(self, file_path: str):
        self.file_path = file_path
        with open(file_path, "rb") as handle:
            self._buffer = handle.read()
        if not self._buffer.startswith(RKNX_MAGIC[:4]):
            raise ValueError("Invalid RKNN3 magic number")
        self.header = self._parse_header()
        self.submodels = self._parse_submodels()

    def _parse_header(self) -> RKNXHeader:
        table = _Table.root(self._buffer, HEADER_OFFSET)
        hardware = table.table_field(5)
        llm_table = table.table_field(10)
        return RKNXHeader(
            version=table.u32(0),
            description=table.string(1),
            compiler_version=table.string(2),
            toolkit_version=table.string(3),
            framework_layout=table.i8(4),
            target_platform=hardware.string(0) if hardware else "",
            vrv_number=hardware.u32(1) if hardware else 0,
            npu_core_number=hardware.u32(2) if hardware else 0,
            submodel_number=table.i32(6),
            inference_mode=table.i8(7),
            default_shape_id=table.i32(8),
            custom_string=table.string(11),
            io_configs=[self._parse_io_config(item) for item in table.tables(9)],
            llm_config=self._parse_llm_config(llm_table) if llm_table else None,
        )

    def _parse_llm_config(self, table: _Table) -> Optional[RKNXLlmConfig]:
        config_json = table.string(11)
        if not config_json:
            return None
        try:
            config = json.loads(config_json)
        except json.JSONDecodeError:
            return None
        if not isinstance(config, dict):
            return None

        architectures = config.get("architectures") or []
        if not isinstance(architectures, list):
            architectures = []
        quantization = config.get("quantization_config") or {}
        if not isinstance(quantization, dict):
            quantization = {}

        hidden_size = self._config_int(config, "hidden_size")
        num_heads = self._config_int(config, "num_attention_heads")
        head_dim = self._config_int(config, "head_dim")
        if not head_dim and num_heads and hidden_size % num_heads == 0:
            head_dim = hidden_size // num_heads

        return RKNXLlmConfig(
            config_json=config_json,
            config=config,
            architectures=[str(item) for item in architectures],
            model_type=str(config.get("model_type", "")),
            hidden_size=hidden_size,
            intermediate_size=self._config_int(config, "intermediate_size"),
            num_hidden_layers=self._config_int(config, "num_hidden_layers"),
            num_attention_heads=num_heads,
            num_key_value_heads=self._config_int(
                config, "num_key_value_heads"
            ),
            head_dim=head_dim,
            vocab_size=self._config_int(config, "vocab_size"),
            max_position_embeddings=self._config_int(
                config, "max_position_embeddings"
            ),
            hidden_act=str(config.get("hidden_act", "")),
            quantization=quantization,
        )

    @staticmethod
    def _config_int(config: Dict[str, Any], key: str) -> int:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0
        return int(value)

    def _parse_io_config(self, table: _Table) -> RKNXIOConfig:
        return RKNXIOConfig(
            shape_id=table.u32(0),
            inputs=[
                self._parse_tensor(item, index)
                for index, item in enumerate(table.tables(1))
            ],
            outputs=[
                self._parse_tensor(item, index)
                for index, item in enumerate(table.tables(2))
            ],
        )

    def _parse_tensor(self, table: _Table, index: int) -> RKNXTensor:
        return RKNXTensor(
            index=index,
            name=table.string(6),
            type_id=table.i8(0),
            layout_id=table.i8(1),
            category_id=table.i8(2),
            shape=table.i32s(4),
            orig_shape=table.i32s(5),
            stride=table.i64s(15),
            plan_size=table.u64(13),
            plan_offset=table.u64(14),
            plan_core_id=table.i32(18),
            qmethod=table.string(7),
            qtype=table.string(8),
            min_values=table.f32s(9),
            max_values=table.f32s(10),
            scale=table.f32s(11),
            zero_point=table.i32s(12),
        )

    def _parse_submodels(self) -> List[RKNXSubModel]:
        submodels: List[RKNXSubModel] = []
        search_from = HEADER_OFFSET
        while True:
            marker = self._buffer.find(RKNX_SUB_MAGIC, search_from)
            if marker < 0:
                break
            search_from = marker + len(RKNX_SUB_MAGIC)
            fbs_start = marker + SUBMODEL_OFFSET
            if fbs_start + 4 > len(self._buffer):
                continue
            try:
                table = _Table.root(self._buffer, fbs_start)
                submodels.append(self._parse_submodel(table, len(submodels)))
            except (ValueError, struct.error, IndexError):
                continue
        return submodels

    def _parse_submodel(self, table: _Table, index: int) -> RKNXSubModel:
        return RKNXSubModel(
            index=index,
            vrv_id=table.i32(0),
            npu_number_per_vrv=table.i32(1),
            inference_mode=table.i8(3),
            command_size=table.u64(5),
            weight_size=table.u64(6),
            internal_size=table.u64(7),
            kvcache_size=table.u64(8),
            compute_graphs=[
                self._parse_compute_graph(item, graph_index)
                for graph_index, item in enumerate(table.tables(2))
            ],
        )

    def _parse_compute_graph(self, table: _Table, index: int) -> RKNXComputeGraph:
        return RKNXComputeGraph(
            index=index,
            mode=table.i8(0),
            tasks=[
                self._parse_task(item, task_index)
                for task_index, item in enumerate(table.tables(1))
            ],
            tensors=[
                self._parse_tensor(item, tensor_index)
                for tensor_index, item in enumerate(table.tables(2))
            ],
            inputs=table.i32s(3),
            outputs=table.i32s(4),
        )

    def _parse_task(self, table: _Table, index: int) -> RKNXTask:
        return RKNXTask(
            index=index,
            name=table.string(1),
            type_id=table.i8(3),
            plan_core_id=table.i32(2),
            inputs=table.i32s(4),
            outputs=table.i32s(5),
            operators=[
                self._parse_operator(item, op_index)
                for op_index, item in enumerate(table.tables(10))
            ],
        )

    def _parse_operator(self, table: _Table, index: int) -> RKNXOperator:
        return RKNXOperator(
            index=index,
            name=table.string(2),
            op_type=table.string(1),
            target_id=table.i8(3),
            inputs=table.i32s(4),
            outputs=table.i32s(5),
        )

    def io_config(self) -> RKNXIOConfig:
        """Return the default I/O configuration."""

        for config in self.header.io_configs:
            if config.shape_id == self.header.default_shape_id:
                return config
        if self.header.io_configs:
            return self.header.io_configs[0]
        return RKNXIOConfig(shape_id=0)

    def compute_graphs(self) -> List[RKNXComputeGraph]:
        return [
            graph
            for submodel in self.submodels
            for graph in submodel.compute_graphs
        ]

    def build_graph(self, graph_index: int = 0):
        """Build a Graph from a RKNN3 compute graph."""

        from rknncli.graph import Graph, NodeInfo, TensorInfo

        graphs = self.compute_graphs()
        if not graphs:
            raise ValueError("No compute graph data available for visualization")
        if graph_index < 0 or graph_index >= len(graphs):
            raise ValueError(
                f"Graph index out of range: {graph_index} (total {len(graphs)})"
            )

        compute_graph = graphs[graph_index]
        tensors = {
            tensor.index: TensorInfo(
                index=tensor.index,
                name=tensor.name or f"tensor_{tensor.index}",
                shape=tuple(tensor.orig_shape or tensor.shape),
            )
            for tensor in compute_graph.tensors
        }

        core_bases: Dict[int, int] = {}
        for tensor in compute_graph.tensors:
            if tensor.name.startswith("core") and tensor.name.endswith("_fake_in"):
                core_text = tensor.name[len("core"):-len("_fake_in")]
                if core_text.isdigit():
                    core_bases[int(core_text)] = tensor.index

        def is_fake_sync(inputs: List[int], outputs: List[int]) -> bool:
            input_names = [
                tensors[index].name.lower()
                for index in inputs
                if index in tensors
            ]
            output_names = [
                tensors[index].name.lower()
                for index in outputs
                if index in tensors
            ]
            return (
                bool(input_names)
                and bool(output_names)
                and all("fake_in" in name for name in input_names)
                and all("fake_out" in name for name in output_names)
            )

        nodes: List[NodeInfo] = []

        def add_node(
            name: str,
            op_type: str,
            inputs: List[int],
            outputs: List[int],
        ) -> None:
            nodes.append(
                NodeInfo(
                    index=len(nodes),
                    name=name,
                    op_type=op_type,
                    inputs=inputs,
                    outputs=outputs,
                )
            )

        for tensor_index in compute_graph.inputs:
            tensor = tensors.get(tensor_index)
            add_node(
                tensor.name if tensor else f"input_{tensor_index}",
                "InputOperator",
                [],
                [tensor_index],
            )

        for task in compute_graph.tasks:
            op_type = task.type_name
            if task.operators:
                op_types = []
                for operator in task.operators:
                    name = operator.op_type or operator.name or "operator"
                    if name not in op_types:
                        op_types.append(name)
                if op_types:
                    op_type = "\n".join(op_types)

            task_inputs = list(task.inputs)
            task_outputs = list(task.outputs)
            core_base = core_bases.get(task.plan_core_id)
            if task.plan_core_id and core_base is not None:
                task_inputs = [core_base + index for index in task_inputs]
                task_outputs = [core_base + index for index in task_outputs]

            if task.plan_core_id and is_fake_sync(task_inputs, task_outputs):
                continue

            add_node(task.name, op_type, task_inputs, task_outputs)

        for tensor_index in compute_graph.outputs:
            tensor = tensors.get(tensor_index)
            add_node(
                tensor.name if tensor else f"output_{tensor_index}",
                "OutputOperator",
                [tensor_index],
                [],
            )

        return Graph(nodes=nodes, tensors=tensors)

    def validate_llm_config(self) -> List[str]:
        """Check embedded LLM config values against the model I/O."""

        config = self.header.llm_config
        if config is None:
            return []

        issues: List[str] = []
        io_config = self.io_config()

        for field_name, value in (
            ("num_hidden_layers", config.num_hidden_layers),
            ("num_attention_heads", config.num_attention_heads),
            ("hidden_size", config.hidden_size),
            ("intermediate_size", config.intermediate_size),
            ("vocab_size", config.vocab_size),
            ("max_position_embeddings", config.max_position_embeddings),
        ):
            if value <= 0:
                issues.append(f"{field_name} is missing or invalid")

        if (
            config.num_attention_heads
            and config.num_key_value_heads
            and config.num_key_value_heads > config.num_attention_heads
        ):
            issues.append(
                "num_key_value_heads is greater than num_attention_heads"
            )
        if (
            config.num_attention_heads
            and config.num_key_value_heads
            and config.num_attention_heads % config.num_key_value_heads
        ):
            issues.append("num_attention_heads is not divisible by num_key_value_heads")
        if (
            config.hidden_size
            and config.num_attention_heads
            and not config.head_dim
        ):
            issues.append(
                "hidden_size is not divisible by num_attention_heads"
            )

        group_size = config.quantization.get("group_size")
        if isinstance(group_size, float) and group_size.is_integer():
            group_size = int(group_size)
        if (
            isinstance(group_size, int)
            and not isinstance(group_size, bool)
            and group_size > 0
        ):
            for field_name, value in (
                ("hidden_size", config.hidden_size),
                ("intermediate_size", config.intermediate_size),
            ):
                if value and value % group_size:
                    issues.append(
                        f"{field_name} {value} is not divisible by "
                        f"quantization group_size {group_size}"
                    )

        for token_name in ("bos_token_id", "eos_token_id", "pad_token_id"):
            token_id = config.config.get(token_name)
            if (
                isinstance(token_id, int)
                and not isinstance(token_id, bool)
                and config.vocab_size
                and not 0 <= token_id < config.vocab_size
            ):
                issues.append(
                    f"{token_name} {token_id} is outside vocab_size "
                    f"{config.vocab_size}"
                )

        embedding = next(
            (
                tensor
                for tensor in io_config.inputs
                if "embed" in tensor.name.lower()
            ),
            None,
        )
        if (
            embedding is not None
            and config.hidden_size
            and embedding.shape
            and embedding.shape[-1] != config.hidden_size
        ):
            issues.append(
                f"input embedding size {embedding.shape[-1]} does not match "
                f"hidden_size {config.hidden_size}"
            )
        if (
            embedding is not None
            and config.max_position_embeddings
            and len(embedding.shape) >= 3
            and embedding.shape[-2] > config.max_position_embeddings
        ):
            issues.append(
                f"input sequence length {embedding.shape[-2]} exceeds "
                f"max_position_embeddings {config.max_position_embeddings}"
            )

        output = io_config.outputs[0] if io_config.outputs else None
        if (
            output is not None
            and config.vocab_size
            and output.shape
            and output.shape[-1] != config.vocab_size
        ):
            issues.append(
                f"output size {output.shape[-1]} does not match "
                f"vocab_size {config.vocab_size}"
            )
        return issues

    def info(self) -> Dict[str, Any]:
        """Return a summary dictionary used by the unified parser."""

        info: Dict[str, Any] = {
            "format": "RKNN3",
            "source": "undefined" if self.header.framework_layout == 0 else str(
                self.header.framework_layout
            ),
            "compiler": self.header.compiler_version,
            "runtime": self.header.target_platform,
            "toolkit": self.header.toolkit_version,
            "num_graphs": len(self.compute_graphs()),
            "description": self.header.description,
            "version": self.header.version,
            "target_platform": self.header.target_platform,
            "vrv_number": self.header.vrv_number,
            "npu_core_number": self.header.npu_core_number,
            "inference_mode": INFERENCE_MODES.get(
                self.header.inference_mode, "unknown"
            ),
            "default_shape_id": self.header.default_shape_id,
            "submodel_number": self.header.submodel_number,
        }
        if self.header.llm_config is not None:
            llm_info = self.header.llm_config.as_dict()
            info["llm"] = llm_info
            info["llm_validation"] = self.validate_llm_config()
            if llm_info["architectures"]:
                info["architecture"] = ", ".join(llm_info["architectures"])
        return info
