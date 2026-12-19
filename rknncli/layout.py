"""Tensor layout normalization shared by RKNN2 and RKNN3 parsers."""

from typing import Any, Iterable, Optional

LAYOUT_NAMES = {
    0: "",
    1: "NHWC",
    2: "NCHW",
    3: "CHWN",
    4: "HWIO",
    5: "OIHW",
}

_ALIASES = {
    "DEFAULT": "",
    "NONE": "",
    "UNDEFINED": "",
    "UNKNOWN": "",
    "NCHW": "NCHW",
    "NHWC": "NHWC",
    "CHWN": "CHWN",
    "HWIO": "HWIO",
    "OIHW": "OIHW",
    "NC1HWC2": "NC1HWC2",
}


def normalize_layout(value: Any) -> str:
    """Return a canonical layout name.

    Accepts RKNN2 JSON strings such as ``nchw`` as well as RKNN3 enum
    values.  Unknown values become an empty string so callers can decide
    whether to infer a layout from the tensor shape.
    """

    if value is None:
        return ""
    if isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return LAYOUT_NAMES.get(value, "")
    text = str(value).strip()
    if not text:
        return ""
    return _ALIASES.get(text.upper(), "")


def infer_layout(shape: Iterable[Any]) -> str:
    """Infer NCHW/NHWC from a 4-D tensor shape."""

    dims = [int(dim) for dim in shape if isinstance(dim, (int, float))]
    if len(dims) != 4:
        return ""
    channels_first = dims[1] in (1, 3, 4)
    channels_last = dims[3] in (1, 3, 4)
    if channels_first and not channels_last:
        return "NCHW"
    if channels_last and not channels_first:
        return "NHWC"
    return ""


def resolve_layout(value: Any, shape: Optional[Iterable[Any]] = None) -> str:
    """Normalize an explicit layout, falling back to shape inference."""

    layout = normalize_layout(value)
    if layout:
        return layout
    return infer_layout(shape or [])
