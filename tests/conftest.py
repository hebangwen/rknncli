"""Shared pytest fixtures."""

import struct
from pathlib import Path

import pytest

from rknncli.rkllm import SCALAR_TYPES, mask_bytes

ROOT = Path(__file__).parent.parent
ASSETS = ROOT / "assets"
FIXTURES = Path(__file__).parent / "fixtures"


def _write_rkllm(path):
    metadata = [
        ("general.architecture", 8, "llama"),
        ("general.name", 8, "tiny-rkllm"),
        ("llama.block_count", 4, 1),
        ("llama.context_length", 4, 128),
        ("llama.embedding_length", 4, 16),
        ("llama.feed_forward_length", 4, 32),
        ("llama.vocab_size", 4, 32),
        ("llama.attention.head_count", 4, 2),
        ("llama.attention.head_count_kv", 4, 1),
        ("llama.attention.key_length", 4, 8),
        ("llama.attention.value_length", 4, 8),
        ("general.file_type", 4, 102),
        ("rkllm.version", 8, "1.2.1b1"),
        ("rkllm.core_num", 4, 1),
        ("rkllm.max_context", 4, 128),
        ("tokenizer.ggml.model", 8, "gpt2"),
        (
            "tokenizer.ggml.tokens",
            9,
            (8, ["a", "b", "c"] + [f"t{index}" for index in range(29)]),
        ),
    ]
    tensors = [
        ("token_embd.weight", (32, 16), 1, 0),
        ("blk.0.attn_q.weight", (16, 16), 102, 512),
        ("blk.0.attn_norm.weight", (16,), 0, 1024),
        ("output.weight", (32, 16), 102, 1088),
    ]

    def write_string(handle, value):
        data = value.encode("utf-8")
        handle.write(struct.pack("<Q", len(data)))
        handle.write(mask_bytes(data))

    with open(path, "wb") as handle:
        handle.write(mask_bytes(b"GGUF"))
        handle.write(struct.pack("<IQQ", 3, len(tensors), len(metadata)))

        for key, kind, value in metadata:
            write_string(handle, key)
            handle.write(struct.pack("<I", kind))
            if kind == 9:
                element_kind, items = value
                handle.write(struct.pack("<I", element_kind))
                handle.write(struct.pack("<Q", len(items)))
                for item in items:
                    if element_kind == 8:
                        write_string(handle, item)
                    else:
                        handle.write(
                            struct.pack("<" + SCALAR_TYPES[element_kind], item)
                        )
            elif kind == 8:
                write_string(handle, value)
            else:
                handle.write(struct.pack("<" + SCALAR_TYPES[kind], value))

        for name, shape, type_id, offset in tensors:
            write_string(handle, name)
            handle.write(struct.pack("<I", len(shape)))
            for dimension in reversed(shape):
                handle.write(struct.pack("<Q", dimension))
            handle.write(struct.pack("<IQ", type_id, offset))

        handle.write(b"\0" * ((-handle.tell()) % 32))


@pytest.fixture(scope="session")
def assets_dir():
    return ASSETS


@pytest.fixture(scope="session")
def rknn_files():
    return sorted(ASSETS.glob("*.rknn"))


@pytest.fixture(scope="session")
def rknn2_model(rknn_files):
    preferred = ASSETS / "yolov5s-640-640-rk3588.rknn"
    if preferred.exists():
        return preferred
    for path in rknn_files:
        if path.name != "yolov5-rknn3.rknn":
            return path
    pytest.skip("No RKNN2 model found in assets directory")


@pytest.fixture(scope="session")
def rknn3_model(rknn_files):
    path = ASSETS / "yolov5-rknn3.rknn"
    if not path.exists():
        pytest.skip("RKNN3 model not found; download assets/yolov5-rknn3.rknn")
    return path


@pytest.fixture(scope="session")
def sensevoice_model(rknn_files):
    path = ASSETS / "sensevoice-small-rknn3.rknn"
    if not path.exists():
        pytest.skip(
            "SenseVoice RKNN3 model not found; "
            "download assets/sensevoice-small-rknn3.rknn"
        )
    return path


@pytest.fixture(scope="session")
def qwen3_model(rknn_files):
    path = ASSETS / "qwen3-0.6b-rknn3.rknn"
    if not path.exists():
        pytest.skip(
            "Qwen3 RKNN3 model not found; "
            "download assets/qwen3-0.6b-rknn3.rknn"
        )
    return path


@pytest.fixture(scope="session")
def bge_reranker_model(rknn_files):
    for path in (
        ASSETS / "bge-reranker-v2-m3-rknn3.rknn",
        ASSETS / "transformers" / "bge-reranker-v2-m3-rknn3.rknn",
    ):
        if path.exists():
            return path
    pytest.skip(
        "BGE reranker RKNN3 model not found; "
        "download assets/bge-reranker-v2-m3-rknn3.rknn"
    )


@pytest.fixture(scope="session")
def rkllm_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("rkllm") / "tiny-rkllm.rkllm"
    _write_rkllm(path)
    return path


@pytest.fixture(scope="session")
def json_model():
    path = FIXTURES / "minimal_model.json"
    if not path.exists():
        pytest.skip("JSON fixture not found")
    return path
