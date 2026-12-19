"""Shared pytest fixtures."""

from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
ASSETS = ROOT / "assets"
FIXTURES = Path(__file__).parent / "fixtures"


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
def json_model():
    path = FIXTURES / "minimal_model.json"
    if not path.exists():
        pytest.skip("JSON fixture not found")
    return path
