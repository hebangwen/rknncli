"""Unit tests for the unified RKNN parser."""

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
        assert len(graph.nodes) == 3
        assert len(graph.tensors) == 8
        dot = parser.build_graphviz_graph()
        assert "task_sub_0_segment_0" in dot.source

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
        assert len(graph.nodes) == 1
        assert len(graph.tensors) == 6
        assert "task_sub_0_segment_0" in parser.build_graphviz_graph().source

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
