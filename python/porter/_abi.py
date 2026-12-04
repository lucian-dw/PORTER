"""PORTER C ABI (version 1) ctypes bindings. Does not initialize CUDA."""

from __future__ import annotations

import ctypes as C
import os
import sys
from pathlib import Path

from ._version import ABI_VERSION

P = C.c_void_p
INT = C.c_int
L = C.c_int64
LP = C.POINTER(C.c_int64)

SIGNATURES: dict[str, tuple[list, object]] = {
    "create": ([INT, INT, INT, INT], P),
    "threshold": ([P, C.c_double], INT),
    "group": ([P, INT, INT, INT, INT, INT, INT], INT),
    "index": ([P, INT, C.c_char_p, P, L], INT),
    "link_linear": ([P, INT, INT, P, L], INT),
    "node": ([P, INT, INT, INT, INT, INT, INT], INT),
    "children": ([P, P, P, P, P, INT, L], INT),
    "root": ([P, INT, INT, INT], INT),
    "factor": ([P, P, L, P, INT], INT),
    "reverse": ([P, P, P, INT, P], INT),
    "tangent": ([P, P, P], INT),
    "reverse_csr": ([P, P, P, INT, P, L], INT),
    "tangent_csr": ([P, P, L, P], INT),
    "checks": ([P, P], INT),
    "risk_mask": ([P, P, L], INT),
    "destroy": ([P], INT),
    "symbolic_export": ([P, P, L, LP], INT),
    "symbolic_import": ([P, P, L], INT),
}

_WIN_DLL_HANDLES: list[object] = []
_WIN_DLL_DIRS: set[str] = set()


def _prepare_windows_dll_search(lib_path: Path) -> None:
    """Register Torch/CUDA DLL search directories on Windows before CDLL load."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    candidates: list[Path] = [lib_path.resolve().parent]
    py_root = Path(sys.executable).resolve().parent
    candidates.extend([py_root / "bin", py_root / "Library" / "bin"])
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and getattr(torch_mod, "__file__", None):
        candidates.append(Path(torch_mod.__file__).resolve().parent / "lib")
    for env_var in ("CUDA_PATH", "CUDA_HOME"):
        val = os.environ.get(env_var)
        if val:
            candidates.append(Path(val) / "bin")
    for directory in candidates:
        if directory.is_dir():
            key = str(directory.resolve())
            if key not in _WIN_DLL_DIRS:
                _WIN_DLL_DIRS.add(key)
                _WIN_DLL_HANDLES.append(os.add_dll_directory(key))


def configure_library(lib: C.CDLL) -> C.CDLL:
    """Bind all ABI-1 function prototypes and validate the binary ABI version."""
    lib.porter_error.argtypes = []
    lib.porter_error.restype = C.c_char_p
    lib.porter_abi_version.argtypes = []
    lib.porter_abi_version.restype = C.c_int
    found_abi = int(lib.porter_abi_version())
    if found_abi != ABI_VERSION:
        raise RuntimeError(
            f"Incompatible PORTER ABI version: library reports {found_abi}, "
            f"expected {ABI_VERSION}. Rebuild the native library from matching source."
        )
    for name, (argtypes, restype) in SIGNATURES.items():
        try:
            fn = getattr(lib, f"porter_{name}")
        except AttributeError as exc:
            raise RuntimeError(
                f"PORTER native library is missing required ABI-{ABI_VERSION} symbol "
                f"porter_{name}; rebuild from matching source."
            ) from exc
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


def load_library(path: str | Path) -> C.CDLL:
    lib_path = Path(path)
    _prepare_windows_dll_search(lib_path)
    try:
        return configure_library(C.CDLL(str(lib_path)))
    except OSError as exc:
        raise RuntimeError(
            f"Cannot load PORTER shared library at {lib_path}. Build it with "
            "`python build.py --install-lib` for your active CUDA/PyTorch environment, "
            "or set the PORTER_LIBRARY environment variable."
        ) from exc
