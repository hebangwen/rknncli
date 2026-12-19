"""Tests for the rknncli command-line interface."""

import json
import shutil
import subprocess
import sys

import pytest


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "rknncli.cli", *map(str, args)],
        capture_output=True,
        text=True,
    )


class TestRKNNCLI:
    """Test cases for rknncli command-line interface."""

    def test_cli_help(self):
        result = run_cli("--help")
        assert result.returncode == 0
        assert "parsing and displaying RKNN and RKLLM" in result.stdout
        assert "--draw" in result.stdout
        assert "--json" in result.stdout
        assert "--graph-index" in result.stdout
        assert "--graphviz" not in result.stdout

    def test_cli_version(self):
        result = run_cli("--version")
        assert result.returncode == 0
        assert "rknncli" in result.stdout
        assert "0.5.0" in result.stdout

    def test_cli_nonexistent_file(self):
        result = run_cli("nonexistent.rknn")
        assert result.returncode == 1
        assert "Error: File not found" in result.stderr

    def test_cli_analyze_single_model(self, rknn2_model):
        result = run_cli(rknn2_model)
        assert result.returncode == 0
        assert "Model:" in result.stdout
        assert "Input information" in result.stdout
        assert "Output information" in result.stdout
        assert "layout NCHW" in result.stdout

    def test_cli_analyze_all_models(self, rknn_files):
        if not rknn_files:
            pytest.skip("No .rknn files found in assets directory")

        for model_path in rknn_files:
            result = run_cli(model_path)
            assert result.returncode == 0, (
                f"Failed to analyze {model_path.name}: {result.stderr}"
            )
            assert "Model:" in result.stdout
            assert "Input information" in result.stdout
            assert "Output information" in result.stdout

    def test_cli_rknn3_model(self, rknn3_model):
        result = run_cli(rknn3_model)
        assert result.returncode == 0
        assert "Format: RKNN3" in result.stdout
        assert "Toolkit:" in result.stdout
        assert 'ValueInfo "images": type UINT8' in result.stdout
        assert "layout NHWC" in result.stdout

    def test_cli_rknx_transformer_model(self, sensevoice_model):
        result = run_cli(sensevoice_model)
        assert result.returncode == 0
        assert "Format: RKNN3" in result.stdout
        assert 'ValueInfo "x": type FLOAT16, shape [1, 170, 560]' in result.stdout
        assert 'ValueInfo "x_masks": type INT8, shape [1, 170]' in result.stdout
        assert (
            'ValueInfo "logits": type FLOAT16, shape [1, 170, 25055]'
            in result.stdout
        )

    def test_cli_rknx_llm_config(self, qwen3_model):
        result = run_cli(qwen3_model)
        assert result.returncode == 0
        assert "Architecture: Qwen3ForCausalLM" in result.stdout
        assert "Layers: 28" in result.stdout
        assert "Hidden size: 1024" in result.stdout
        assert "Quantization: 4-bit, gptq, group 32" in result.stdout

    def test_cli_json_graph_selection(self, qwen3_model):
        result = run_cli(qwen3_model, "--json", "--graph-index", "1")
        assert result.returncode == 0
        payload = json.loads(result.stdout)
        assert payload["format"] == "rknn3"
        assert payload["info"]["architecture"] == "Qwen3ForCausalLM"
        assert payload["info"]["llm"]["architectures"] == [
            "Qwen3ForCausalLM"
        ]
        assert payload["selected_graph_index"] == 1
        assert payload["selected_graph"]["num_tensors"] == 32
        assert payload["selected_graph"]["inputs"][0]["name"] == "input_embeds"

    def test_cli_graph_index_out_of_range(self, qwen3_model):
        result = run_cli(qwen3_model, "--graph-index", "9")
        assert result.returncode == 1
        assert "Graph index out of range" in result.stderr

    def test_cli_bge_graph_selection(self, bge_reranker_model):
        result = run_cli(
            bge_reranker_model, "--json", "--graph-index", "6"
        )
        assert result.returncode == 0
        payload = json.loads(result.stdout)
        assert payload["format"] == "rknn3"
        assert len(payload["graphs"]) == 7
        assert payload["selected_graph_index"] == 6
        assert payload["selected_graph"]["num_inputs"] == 3
        assert payload["selected_graph"]["inputs"][0]["name"] == "input_ids"
        assert payload["selected_graph"]["inputs"][0]["shape"] == [1, 128]

    def test_cli_json_rknn2(self, rknn2_model):
        result = run_cli(rknn2_model, "--json")
        assert result.returncode == 0
        payload = json.loads(result.stdout)
        assert payload["format"] == "rknn2"
        assert payload["graphs"]
        assert payload["selected_graph_index"] == 0
        assert payload["selected_graph"]["tensors"]
        assert payload["inputs"]
        assert payload["outputs"]

    @pytest.mark.skipif(
        shutil.which("dot") is None, reason="Graphviz is not installed"
    )
    def test_cli_json_with_draw(self, rknn3_model, tmp_path):
        svg_path = tmp_path / "graph.svg"
        result = run_cli(rknn3_model, "--json", "--draw", svg_path)
        assert result.returncode == 0
        json.loads(result.stdout)
        assert "Graphviz SVG written" in result.stderr
        assert svg_path.exists()

    def test_cli_rkllm_model(self, rkllm_model):
        result = run_cli(rkllm_model)
        assert result.returncode == 0
        assert "Format: RKLLM" in result.stdout
        assert "Toolkit: rkllm-toolkit 1.2.1b1" in result.stdout
        assert "Architecture: llama" in result.stdout
        assert "Tensors: 4" in result.stdout
        assert "Layers: 1" in result.stdout
        assert "Context length: 128" in result.stdout
        assert "Quantization: w8a8" in result.stdout
        assert "Tensor summary" in result.stdout
        assert "w8a8: 2" in result.stdout

    def test_cli_rkllm_json(self, rkllm_model):
        result = run_cli(rkllm_model, "--json")
        assert result.returncode == 0
        payload = json.loads(result.stdout)
        assert payload["format"] == "rkllm"
        assert payload["info"]["architecture"] == "llama"
        assert payload["info"]["quantization"] == "w8a8"
        assert payload["info"]["llm_validation"] == []
        assert payload["tensor_summary"] == {"f16": 1, "f32": 1, "w8a8": 2}
        assert payload["graphs"] == []
        assert payload["selected_graph"] is None

    def test_cli_rkllm_draw_unsupported(self, rkllm_model, tmp_path):
        result = run_cli(rkllm_model, "--draw", tmp_path / "graph.svg")
        assert result.returncode == 1
        assert "not supported for RKLLM" in result.stderr

    def test_cli_layout_output(self, rknn_files):
        if not rknn_files:
            pytest.skip("No .rknn files found in assets directory")

        for model_path in rknn_files:
            result = run_cli(model_path)
            assert result.returncode == 0
            tensor_lines = [
                line for line in result.stdout.splitlines() if "ValueInfo" in line
            ]
            assert tensor_lines
            for line in tensor_lines:
                assert "type" in line
                assert "shape" in line

    def test_cli_flatbuffers_info(self, rknn2_model):
        result = run_cli(rknn2_model)
        assert result.returncode == 0
        for field in ("Format:", "Source:", "Compiler:", "Runtime:"):
            assert field in result.stdout
