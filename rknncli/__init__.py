"""RKNN CLI - A command line tool for parsing and displaying RKNN model information."""

try:
    from rknncli._version import __version__
except ImportError:
    try:
        import importlib.metadata as _importlib_metadata
        __version__ = _importlib_metadata.version("rknncli")
    except Exception:
        __version__ = "0.0.0"
