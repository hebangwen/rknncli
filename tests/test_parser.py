"""Unit tests for the unified RKNN parser."""

import struct
from pathlib import Path

import pytest

from rknncli.graph import Graph as ComputeGraph
from rknncli.layout import infer_layout, normalize_layout
from rknncli.parser import RKNNParser


class TestRKNNParser:
    """Test cases for RKNNParser class."""

    def test_parser_initialization(self, rknn_files):
        if not rknn_files:
            pytest.skip("No .rknn files found in assets directory")

        for model_path in rknn_files:
            parser = RKNNParser(model_path, parse_flatbuffers=True)
            assert parser.file_path == model_path
            assert parser.header is not None
            assert parser.model_info is not None
            assert parser.format in {"rknn2", "rknn3"}

    def test_parser_invalid_file(self):
        with pytest.raises(ValueError, match="Invalid magic number"):
            RKNNParser(__file__)

    def test_parser_nonexistent_file(self):
        with pytest.raises(FileNotFoundError):
            RKNNParser("nonexistent.rknn")

    def test_model_metadata(self, rknn_files):
        if not rknn_files:
            pytest.skip("No .rknn files found in assets directory")

        for model_path in rknn_files:
            parser = RKNNParser(model_path)
            assert parser.get_model_name()
            assert parser.get_version()
            platforms = parser.get_target_platform()
            assert isinstance(platforms, list)
            assert platforms

    def test_flatbuffers_info(self, rknn_files):
        if not rknn_files:
            pytest.skip("No .rknn files found in assets directory")

        for model_path in rknn_files:
            parser = RKNNParser(model_path, parse_flatbuffers=True)
            info = parser.get_flatbuffers_info()
            if not info:
                continue
            assert isinstance(info, dict)
            assert isinstance(info.get("num_graphs"), int)
            assert info.get("format")

    def test_generator_info(self, rknn2_model):
        parser = RKNNParser(rknn2_model, parse_flatbuffers=True)
        generator = parser.get_generator_info()
        assert generator is None or isinstance(generator, dict)

    def test_io_info(self, rknn_files):
        if not rknn_files:
            pytest.skip("No .rknn files found in assets directory")

        for model_path in rknn_files:
            parser = RKNNParser(model_path)
            inputs, outputs = parser.get_merged_io_info()
            assert isinstance(inputs, list)
            assert isinstance(outputs, list)
            assert inputs
            assert outputs
            for tensor in inputs + outputs:
                assert tensor["tensor_id"] >= 0
                assert isinstance(tensor["size"], list)
                assert tensor["dtype"] is not None
                assert "layout" in tensor

    def test_layout_values(self, rknn2_model, rknn3_model, assets_dir):
        rk3588 = RKNNParser(rknn2_model)
        inputs, outputs = rk3588.get_merged_io_info()
        assert inputs[0]["layout"] == "NCHW"
        assert outputs[0]["layout"] == "NCHW"

        rv1106_path = assets_dir / "yolov5s-640-640-rv1106.rknn"
        if rv1106_path.exists():
            inputs, outputs = RKNNParser(rv1106_path).get_merged_io_info()
            assert inputs[0]["layout"] == "NCHW"
            assert outputs[0]["layout"] == "NCHW"

        rv1109_path = assets_dir / "yolov5s_relu_rv1109_rv1126_out_opt.rknn"
        if rv1109_path.exists():
            inputs, outputs = RKNNParser(rv1109_path).get_merged_io_info()
            assert inputs[0]["layout"] == "NHWC"
            assert outputs[0]["layout"] == "NHWC"

        inputs, _ = RKNNParser(rknn3_model).get_merged_io_info()
        assert inputs[0]["layout"] == "NHWC"

    def test_rknx_header(self, rknn3_model):
        parser = RKNNParser(rknn3_model)
        assert parser.format == "rknn3"
        assert parser.get_target_platform() == ["p1"]
        assert parser.get_version() == "2"
        info = parser.get_flatbuffers_info()
        assert info["format"] == "RKNN3"
        assert info["num_graphs"] == 1
        assert "toolkit" in info

    def test_rknx_io(self, rknn3_model):
        inputs, outputs = RKNNParser(rknn3_model).get_merged_io_info()
        assert inputs[0]["url"] == "images"
        assert inputs[0]["dtype"] == "uint8"
        assert inputs[0]["layout"] == "NHWC"
        assert outputs[0]["url"] == "output0"
        assert outputs[0]["dtype"] == "float16"

    def test_parser_without_flatbuffers(self, rknn2_model):
        parser = RKNNParser(rknn2_model, parse_flatbuffers=False)
        assert isinstance(parser.get_model_name(), str)
        assert parser.get_flatbuffers_info() == {}

    def test_parser_flatbuffers_option(self, rknn_files):
        if not rknn_files:
            pytest.skip("No .rknn files found in assets directory")

        for model_path in rknn_files:
            for parse_fb in (True, False):
                parser = RKNNParser(model_path, parse_flatbuffers=parse_fb)
                assert isinstance(parser.get_model_name(), str)
                assert isinstance(parser.get_version(), str)
                assert isinstance(parser.get_target_platform(), list)

    def test_render_graphviz_svg(self, rknn2_model, tmp_path, monkeypatch):
        parser = RKNNParser(rknn2_model, parse_flatbuffers=True)

        def fake_render_svg(self, output_path):
            output = Path(output_path).with_suffix(".svg")
            output.write_text("<svg></svg>", encoding="utf-8")
            return str(output)

        monkeypatch.setattr(ComputeGraph, "render_svg", fake_render_svg)
        rendered = parser.render_graphviz(tmp_path / "graph.svg")
        assert rendered.exists()
        assert rendered.suffix == ".svg"

    def test_build_compute_graph(self, rknn2_model):
        parser = RKNNParser(rknn2_model, parse_flatbuffers=True)
        graph = parser.build_graph()
        assert isinstance(graph, ComputeGraph)
        assert graph.nodes
        assert graph.tensors

    def test_build_rknx_graph(self, rknn3_model):
        parser = RKNNParser(rknn3_model)
        graph = parser.build_graph()
        assert isinstance(graph, ComputeGraph)
        assert len(graph.nodes) == 5
        assert len(graph.tensors) == 8
        dot = parser.build_graphviz_graph()
        assert "task_sub_0_segment_0" in dot.source
        assert "InputOperator" in dot.source
        assert "OutputOperator" in dot.source
        assert "3 unresolved input(s)" in dot.source

    def test_rknx_transformer_model(self, sensevoice_model):
        parser = RKNNParser(sensevoice_model)
        assert parser.format == "rknn3"

        info = parser.get_flatbuffers_info()
        assert info["format"] == "RKNN3"
        assert info["num_graphs"] == 1

        inputs, outputs = parser.get_merged_io_info()
        assert [tensor["url"] for tensor in inputs] == ["x", "x_masks"]
        assert inputs[0]["dtype"] == "float16"
        assert inputs[0]["size"] == [1, 170, 560]
        assert inputs[1]["dtype"] == "int8"
        assert inputs[1]["size"] == [1, 170]
        assert [tensor["url"] for tensor in outputs] == ["logits"]
        assert outputs[0]["dtype"] == "float16"
        assert outputs[0]["size"] == [1, 170, 25055]

        graph = parser.build_graph()
        assert isinstance(graph, ComputeGraph)
        assert len(graph.nodes) == 4
        assert len(graph.tensors) == 6
        assert "task_sub_0_segment_0" in parser.build_graphviz_graph().source

    def test_rknx_llm_config(self, qwen3_model):
        parser = RKNNParser(qwen3_model)
        assert parser.format == "rknn3"
        assert parser.graph_count() == 2

        info = parser.get_flatbuffers_info()
        llm = info["llm"]
        assert info["architecture"] == "Qwen3ForCausalLM"
        assert llm["architectures"] == ["Qwen3ForCausalLM"]
        assert llm["model_type"] == "qwen3"
        assert llm["num_hidden_layers"] == 28
        assert llm["hidden_size"] == 1024
        assert llm["intermediate_size"] == 3072
        assert llm["num_attention_heads"] == 16
        assert llm["num_key_value_heads"] == 8
        assert llm["head_dim"] == 128
        assert llm["vocab_size"] == 151936
        assert llm["max_position_embeddings"] == 40960
        assert llm["quantization"]["bits"] == 4
        assert llm["quantization"]["group_size"] == 32
        assert llm["quantization"]["quant_method"] == "gptq"
        assert info["llm_validation"] == []

        inputs, outputs = parser.get_merged_io_info()
        assert inputs[0]["url"] == "input_embeds"
        assert inputs[0]["size"] == [1, 128, 1024]
        assert outputs[0]["url"] == "output"
        assert outputs[0]["size"] == [1, 1, 151936]

        summaries = parser.get_graph_summaries()
        assert [summary["num_tensors"] for summary in summaries] == [33, 32]
        assert [summary["num_tasks"] for summary in summaries] == [8, 8]

        prefill = parser.build_graph(0)
        decode = parser.build_graph(1)
        assert len(prefill.nodes) == 11
        assert len(decode.nodes) == 11
        assert decode.tensors[0].shape == (1, 1, 1024)

        detail = parser.get_graph_detail(1)
        assert detail["num_tasks"] == 8
        assert detail["inputs"][0]["name"] == "input_embeds"

        with pytest.raises(ValueError, match="out of range"):
            parser.build_graph(2)

    def test_rknx_llm_validation_detects_mismatch(self, qwen3_model):
        parser = RKNNParser(qwen3_model)
        config = parser.rknx.header.llm_config
        assert config is not None
        config.hidden_size = 512
        config.vocab_size = 1000
        config.num_attention_heads = 10
        config.num_key_value_heads = 3
        config.head_dim = 0
        config.quantization["group_size"] = 33
        config.config["bos_token_id"] = 2000

        issues = parser.rknx.validate_llm_config()
        assert any("hidden_size" in issue for issue in issues)
        assert any("vocab_size" in issue for issue in issues)
        assert any("divisible" in issue for issue in issues)
        assert any("group_size" in issue for issue in issues)
        assert any("bos_token_id" in issue for issue in issues)

    def test_rknx_bge_reranker_graphs(self, bge_reranker_model):
        parser = RKNNParser(bge_reranker_model)
        info = parser.get_flatbuffers_info()
        assert parser.format == "rknn3"
        assert "llm" not in info
        assert parser.graph_count() == 7

        summaries = parser.get_graph_summaries()
        assert len(summaries) == 7
        assert all(summary["num_tensors"] == 29 for summary in summaries)
        assert all(summary["num_tasks"] == 8 for summary in summaries)
        assert [tensor["name"] for tensor in summaries[0]["inputs"]] == [
            "input_ids",
            "attention_mask",
            "position_ids",
        ]
        assert summaries[0]["inputs"][0]["shape"] == [1, 5632]
        assert summaries[6]["inputs"][0]["shape"] == [1, 128]
        assert summaries[0]["outputs"][0]["name"] == "logits"

        graph = parser.build_graph(6)
        assert len(graph.nodes) == 5
        detail = parser.get_graph_detail(6)
        assert detail["index"] == 6
        assert detail["num_inputs"] == 3

    def test_rknx_llm_config_absent(self, sensevoice_model):
        info = RKNNParser(sensevoice_model).get_flatbuffers_info()
        assert "llm" not in info
        assert "llm_validation" not in info

    def test_rkllm_model(self, rkllm_model):
        parser = RKNNParser(rkllm_model)
        assert parser.format == "rkllm"
        assert parser.get_model_name() == "tiny-rkllm"
        assert parser.get_version() == "3"

        info = parser.get_flatbuffers_info()
        assert info["format"] == "RKLLM"
        assert info["source"] == "GGUF v3"
        assert info["toolkit"] == "rkllm-toolkit 1.2.1b1"
        assert info["architecture"] == "llama"
        assert info["block_count"] == 1
        assert info["context_length"] == 128
        assert info["tensor_count"] == 4
        assert info["metadata_count"] == 17

        assert parser.rkllm.metadata["tokenizer.ggml.tokens"][:3] == [
            "a",
            "b",
            "c",
        ]
        assert len(parser.rkllm.metadata["tokenizer.ggml.tokens"]) == 32
        assert [tensor.name for tensor in parser.rkllm.tensors] == [
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_norm.weight",
            "output.weight",
        ]
        assert parser.rkllm.tensors[0].shape == [32, 16]
        assert parser.rkllm.tensors[0].type_name == "f16"
        assert parser.rkllm.tensors[1].type_name == "w8a8"
        assert parser.rkllm.tensor_summary() == [
            ("f16", 1),
            ("f32", 1),
            ("w8a8", 2),
        ]
        assert info["quantization"] == "w8a8"
        assert info["llm_validation"] == []
        assert parser.get_merged_io_info() == ([], [])

        with pytest.raises(ValueError, match="not supported"):
            parser.build_graph()

    def test_rkllm_validation_detects_mismatch(self, rkllm_model):
        parser = RKNNParser(rkllm_model)
        metadata = parser.rkllm.metadata
        metadata["llama.block_count"] = 0
        metadata["llama.attention.head_count"] = 6
        metadata["llama.attention.head_count_kv"] = 4
        metadata["llama.vocab_size"] = 99
        metadata["llama.attention.key_length"] = 4
        metadata["rkllm.max_context"] = 64
        metadata["tokenizer.ggml.tokens"] = ["a"]

        issues = parser.rkllm.validate()
        assert any("block_count" in issue for issue in issues)
        assert any("divisible" in issue for issue in issues)
        assert any("key_length" in issue for issue in issues)
        assert any("rkllm.max_context" in issue for issue in issues)
        assert any("tokenizer vocabulary size" in issue for issue in issues)
        assert any("vocab_size" in issue for issue in issues)

    def test_rkllm_truncated(self, tmp_path):
        from rknncli.rkllm import mask_bytes

        path = tmp_path / "truncated.rkllm"
        path.write_bytes(
            mask_bytes(b"GGUF") + struct.pack("<IQQ", 3, 1, 0)
        )
        with pytest.raises(ValueError, match="Truncated RKLLM directory"):
            RKNNParser(path)

    def test_build_vpmn_graph(self, assets_dir):
        model_path = assets_dir / "yolov5s_relu_rv1109_rv1126_out_opt.rknn"
        if not model_path.exists():
            pytest.skip(f"Model file {model_path} not found")

        graph = RKNNParser(model_path, parse_flatbuffers=True).build_graph()
        assert isinstance(graph, ComputeGraph)
        assert graph.nodes

    def test_build_json_graph(self, json_model):
        parser = RKNNParser(json_model, parse_flatbuffers=False)
        assert parser.format == "json"
        assert parser.get_model_name() == "minimal-json-model"
        inputs, outputs = parser.get_merged_io_info()
        assert inputs[0]["url"] == "input"
        assert outputs[0]["url"] == "output"
        graph = parser.build_graph()
        assert isinstance(graph, ComputeGraph)
        assert len(graph.nodes) == 3
        assert len(graph.tensors) == 2


class TestLayout:
    """Layout normalization tests."""

    def test_normalize_layout(self):
        assert normalize_layout("nchw") == "NCHW"
        assert normalize_layout(" NHWC ") == "NHWC"
        assert normalize_layout(1) == "NHWC"
        assert normalize_layout(2) == "NCHW"
        assert normalize_layout("undefined") == ""

    def test_infer_layout(self):
        assert infer_layout([1, 3, 640, 640]) == "NCHW"
        assert infer_layout([1, 640, 640, 3]) == "NHWC"
        assert infer_layout([1, 255, 80, 80]) == ""
