"""Tests for the rknncli command-line interface."""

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
        assert "A command line tool for parsing and displaying RKNN model information" in result.stdout
        assert "--draw" in result.stdout
        assert "--graphviz" not in result.stdout

    def test_cli_version(self):
        result = run_cli("--version")
        assert result.returncode == 0
        assert "rknncli" in result.stdout
        assert "0.4.0" in result.stdout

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
