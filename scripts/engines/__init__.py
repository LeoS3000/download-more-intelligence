"""Multi-Engine Adapter Package für Download More Intelligence (Colab Tesla T4 High-RAM)."""

from .base import EngineAdapter, EngineSpec, ServerHandle, get_adapter
from .exllamav3_adapter import ExLlamaV3Adapter
from .ik_llama_adapter import IkLlamaAdapter
from .llama_cpp_adapter import LlamaCppAdapter
from .ninfer_adapter import NinferAdapter, select_ninfer_archive_parts
from .strata_adapter import StrataAdapter
from .tinycoder_adapter import TinyCoderAdapter

__all__ = [
    "EngineAdapter",
    "EngineSpec",
    "ServerHandle",
    "StrataAdapter",
    "NinferAdapter",
    "TinyCoderAdapter",
    "IkLlamaAdapter",
    "ExLlamaV3Adapter",
    "LlamaCppAdapter",
    "get_adapter",
    "select_ninfer_archive_parts",
]
