"""RKLLM v3 container parsing.

RKLLM files use a GGUF v3 directory whose magic and strings are XOR-masked
with a fixed 256-byte pattern. Numeric fields and tensor payloads are not
masked. Only the directory is read here; matrix payloads use RKLLM's own
packed layout.
"""

import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Tuple, Union

MAGIC = b"GGUF"
SUPPORTED_VERSION = 3
MAX_ITEMS = 2_000_000
MAX_STRING = 64 * 1024 * 1024
TYPE_STRING = 8
TYPE_ARRAY = 9

STRING_MASK = bytes.fromhex(
    "9da9e670cce76f6662774b69b88b45a1a6fb80a77a92d6f3e80044f8da42e34e"
    "71ff7dcd82069a6495838fa465eadead6d1cf661be8502fc496cf554b43b5dc3"
    "32071db1881910750b76373fb54c91c80a72d21ebf99ecae21af2da809d41fb0"
    "8d3d9f2815d7e1c76a6bd9bc1bc41217a54d13358eee258184205c98367fcf7"
    "35147118987fe7b182f6efdd193cb03f122f0f23c5958c1904aed8660b2232e5"
    "6a314bb5bd89b16ba745fdff47e30c9ac9401e968509e318cfa97b6550fa0e2a"
    "2b35ee057ce29d0050d7c3a2cca34e40ceb04d55239c04633789626db38272b63"
    "f9efd3b924e59c48434f8a0ebdf75a67aa7941c2ab533eb72adcc51a0840ddc6"
)

SCALAR_TYPES = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}

TENSOR_TYPES = {
    0: "f32",
    1: "f16",
    102: "w8a8",
}

FILE_TYPE_NAMES = {
    0: "f32",
    1: "f16",
    102: "w8a8",
}


def mask_bytes(data: bytes) -> bytes:
    """Apply the RKLLM string mask."""

    return bytes(
        value ^ STRING_MASK[index % len(STRING_MASK)]
        for index, value in enumerate(data)
    )


def is_rkllm_magic(probe: bytes) -> bool:
    """Return True when the first four bytes decode to the RKLLM magic."""

    return len(probe) >= 4 and mask_bytes(probe[:4]) == MAGIC


def align(value: int, alignment: int) -> int:
    """Round value up to the requested power-of-two alignment."""

    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError(f"Invalid RKLLM alignment: {alignment}")
    return (value + alignment - 1) & -alignment


@dataclass
class RKLLMTensor:
    """One entry from the RKLLM tensor directory."""

    index: int
    name: str
    shape: List[int] = field(default_factory=list)
    type_id: int = 0
    offset: int = 0

    @property
    def type_name(self) -> str:
        return TENSOR_TYPES.get(self.type_id, f"rkllm_{self.type_id}")


@dataclass
class RKLLMHeader:
    """Outer container header for an RKLLM v3 file."""

    version: int
    tensor_count: int
    metadata_count: int
    alignment: int
    data_offset: int


class RKLLMParser:
    """Read the directory of an RKLLM v3 model file."""

    def __init__(self, file_path: Union[str, Path]):
        self.file_path = Path(file_path)
        self.metadata: Dict[str, Any] = {}
        self.tensors: List[RKLLMTensor] = []
        self.header = RKLLMHeader(0, 0, 0, 32, 0)
        with open(self.file_path, "rb") as handle:
            self._parse(handle)

    def _parse(self, handle: BinaryIO) -> None:
        probe = handle.read(4)
        if not is_rkllm_magic(probe):
            raise ValueError("Invalid RKLLM magic number")

        version = self._unpack(handle, "I")
        if version != SUPPORTED_VERSION:
            raise ValueError(f"Unsupported RKLLM container version: {version}")

        tensor_count = self._count(handle)
        metadata_count = self._count(handle)
        self.metadata = self._parse_metadata(handle, metadata_count)
        self.tensors = self._parse_tensors(handle, tensor_count)

        alignment = self.metadata.get("general.alignment", 32)
        if not isinstance(alignment, int):
            raise ValueError("Invalid RKLLM alignment metadata")
        data_offset = align(handle.tell(), alignment)
        if data_offset > self.file_path.stat().st_size:
            raise ValueError("RKLLM tensor directory extends beyond the file")
        self.header = RKLLMHeader(
            version=version,
            tensor_count=tensor_count,
            metadata_count=metadata_count,
            alignment=alignment,
            data_offset=data_offset,
        )

    def _parse_metadata(
        self, handle: BinaryIO, count: int
    ) -> Dict[str, Any]:
        metadata: Dict[str, Any] = {}
        for _ in range(count):
            key = self._string(handle).decode("utf-8")
            kind = self._unpack(handle, "I")
            if kind == TYPE_ARRAY:
                element_kind = self._unpack(handle, "I")
                if element_kind == TYPE_ARRAY:
                    raise ValueError("Nested RKLLM metadata arrays are unsupported")
                length = self._count(handle)
                value = [
                    self._value(handle, element_kind) for _ in range(length)
                ]
            else:
                value = self._value(handle, kind)
            metadata[key] = value
        return metadata

    def _parse_tensors(
        self, handle: BinaryIO, count: int
    ) -> List[RKLLMTensor]:
        tensors: List[RKLLMTensor] = []
        for index in range(count):
            name = self._string(handle).decode("utf-8")
            rank = self._unpack(handle, "I")
            if not 1 <= rank <= 4:
                raise ValueError(f"Unsupported RKLLM tensor rank: {rank}")
            shape = [self._unpack(handle, "Q") for _ in range(rank)][::-1]
            type_id = self._unpack(handle, "I")
            offset = self._unpack(handle, "Q")
            tensors.append(
                RKLLMTensor(
                    index=index,
                    name=name,
                    shape=shape,
                    type_id=type_id,
                    offset=offset,
                )
            )
        return tensors

    def _value(self, handle: BinaryIO, kind: int) -> Any:
        if kind == TYPE_STRING:
            return self._string(handle).decode("utf-8")
        if kind not in SCALAR_TYPES:
            raise ValueError(f"Unsupported RKLLM metadata type: {kind}")
        return self._unpack(handle, SCALAR_TYPES[kind])

    def _count(self, handle: BinaryIO) -> int:
        value = self._unpack(handle, "Q")
        if value > MAX_ITEMS:
            raise ValueError(f"Unreasonable RKLLM entry count: {value}")
        return value

    def _string(self, handle: BinaryIO) -> bytes:
        length = self._unpack(handle, "Q")
        if length > MAX_STRING:
            raise ValueError(f"Unreasonable RKLLM string length: {length}")
        data = handle.read(length)
        if len(data) != length:
            raise ValueError("Truncated RKLLM string")
        return mask_bytes(data)

    @staticmethod
    def _unpack(handle: BinaryIO, fmt: str) -> Any:
        size = struct.calcsize("<" + fmt)
        data = handle.read(size)
        if len(data) != size:
            raise ValueError("Truncated RKLLM directory")
        return struct.unpack("<" + fmt, data)[0]

    def tensor_type_counts(self) -> Dict[str, int]:
        """Return tensor counts keyed by type name."""

        counts = Counter(tensor.type_name for tensor in self.tensors)
        return dict(sorted(counts.items()))

    def _metadata_int(self, key: str) -> int:
        value = self.metadata.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0
        return int(value)

    def validate(self) -> List[str]:
        """Check RKLLM metadata and tensor shapes for consistency."""

        issues: List[str] = []
        architecture = str(self.metadata.get("general.architecture", ""))
        block_count = self._metadata_int("llama.block_count")
        context_length = self._metadata_int("llama.context_length")
        embedding_length = self._metadata_int("llama.embedding_length")
        vocab_size = self._metadata_int("llama.vocab_size")
        head_count = self._metadata_int("llama.attention.head_count")
        head_count_kv = self._metadata_int("llama.attention.head_count_kv")
        key_length = self._metadata_int("llama.attention.key_length")
        value_length = self._metadata_int("llama.attention.value_length")
        max_context = self._metadata_int("rkllm.max_context")

        for field_name, value in (
            ("block_count", block_count),
            ("context_length", context_length),
            ("embedding_length", embedding_length),
            ("vocab_size", vocab_size),
            ("head_count", head_count),
        ):
            if value <= 0:
                issues.append(f"{field_name} is missing or invalid")

        if head_count and head_count_kv:
            if head_count_kv > head_count:
                issues.append(
                    "head_count_kv is greater than head_count"
                )
            elif head_count % head_count_kv:
                issues.append(
                    "head_count is not divisible by head_count_kv"
                )

        if (
            architecture == "llama"
            and embedding_length
            and head_count
            and key_length
            and head_count * key_length != embedding_length
        ):
            issues.append(
                f"head_count * key_length ({head_count * key_length}) does "
                f"not match embedding_length {embedding_length}"
            )
        if (
            architecture == "llama"
            and embedding_length
            and head_count
            and value_length
            and head_count * value_length != embedding_length
        ):
            issues.append(
                f"head_count * value_length ({head_count * value_length}) does "
                f"not match embedding_length {embedding_length}"
            )

        if max_context and context_length > max_context:
            issues.append(
                f"context_length {context_length} exceeds "
                f"rkllm.max_context {max_context}"
            )

        tokens = self.metadata.get("tokenizer.ggml.tokens")
        if (
            isinstance(tokens, list)
            and vocab_size
            and len(tokens) != vocab_size
        ):
            issues.append(
                f"tokenizer vocabulary size {len(tokens)} does not match "
                f"vocab_size {vocab_size}"
            )

        if not self.tensors:
            issues.append("tensor directory is empty")

        name_counts = Counter(tensor.name for tensor in self.tensors)
        duplicates = sorted(
            name for name, count in name_counts.items() if count > 1
        )
        if duplicates:
            issues.append("duplicate tensor names: " + ", ".join(duplicates))

        embedding = next(
            (tensor for tensor in self.tensors if "token_embd" in tensor.name),
            None,
        )
        if (
            embedding is not None
            and embedding.shape
            and embedding_length
            and embedding.shape[-1] != embedding_length
        ):
            issues.append(
                f"token embedding size {embedding.shape[-1]} does not match "
                f"embedding_length {embedding_length}"
            )

        output = next(
            (tensor for tensor in self.tensors if tensor.name == "output.weight"),
            None,
        )
        if output is not None and output.shape:
            if vocab_size and output.shape[0] != vocab_size:
                issues.append(
                    f"output vocabulary size {output.shape[0]} does not match "
                    f"vocab_size {vocab_size}"
                )
            if embedding_length and output.shape[-1] != embedding_length:
                issues.append(
                    f"output embedding size {output.shape[-1]} does not match "
                    f"embedding_length {embedding_length}"
                )
        return issues

    def info(self) -> Dict[str, Any]:
        """Return a summary dictionary used by the unified parser."""

        metadata = self.metadata
        toolkit_version = str(metadata.get("rkllm.version", ""))
        info: Dict[str, Any] = {
            "format": "RKLLM",
            "source": f"GGUF v{self.header.version}",
            "compiler": "",
            "runtime": "",
            "toolkit": (
                f"rkllm-toolkit {toolkit_version}" if toolkit_version else ""
            ),
            "num_graphs": 0,
            "architecture": str(metadata.get("general.architecture", "")),
            "name": str(metadata.get("general.name", "")),
            "tensor_count": len(self.tensors),
            "metadata_count": len(self.metadata),
            "data_offset": self.header.data_offset,
        }

        for key, metadata_key in (
            ("block_count", "llama.block_count"),
            ("context_length", "llama.context_length"),
            ("embedding_length", "llama.embedding_length"),
            ("feed_forward_length", "llama.feed_forward_length"),
            ("vocab_size", "llama.vocab_size"),
            ("head_count", "llama.attention.head_count"),
            ("head_count_kv", "llama.attention.head_count_kv"),
            ("key_length", "llama.attention.key_length"),
            ("value_length", "llama.attention.value_length"),
            ("file_type", "general.file_type"),
            ("platform", "rkllm.platform"),
            ("core_num", "rkllm.core_num"),
            ("max_context", "rkllm.max_context"),
            ("tokenizer", "tokenizer.ggml.model"),
        ):
            if metadata_key in metadata:
                info[key] = metadata[metadata_key]
        if "file_type" in info:
            info["quantization"] = FILE_TYPE_NAMES.get(
                info["file_type"], f"type_{info['file_type']}"
            )
        info["llm_validation"] = self.validate()
        return info

    def tensor_summary(self) -> List[Tuple[str, int]]:
        """Return (type name, count) pairs for tensor summaries."""

        return list(self.tensor_type_counts().items())
