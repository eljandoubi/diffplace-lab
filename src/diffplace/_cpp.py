"""ctypes loader and wrapper for the C++17 placement legaliser and annealer."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

from diffplace.board import Board

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_MTIME: float = -1.0


def _repo_root() -> Path:
    """Locate repository root relative to the diffplace package."""
    return Path(__file__).resolve().parents[2]


def get_cpp_lib() -> ctypes.CDLL:
    """Compile (if out of date) and load the C++17 shared library via ctypes."""
    global _LIB_CACHE, _LIB_MTIME
    root = _repo_root()
    cpp_path = root / "cpp" / "diffplace_core.cpp"
    lib_path = Path(__file__).resolve().parent / "_libdiffplace.so"

    cpp_mtime = cpp_path.stat().st_mtime if cpp_path.exists() else 0.0
    need_build = (not lib_path.exists()) or (
        cpp_path.exists() and cpp_mtime > lib_path.stat().st_mtime
    )
    if need_build:
        cxx = os.environ.get("CXX", "c++")
        tmp_out = lib_path.with_name(f"_libdiffplace.{os.getpid()}.so.tmp")
        cmd = [
            cxx,
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-fPIC",
            "-shared",
            str(cpp_path),
            "-o",
            str(tmp_out),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_out, lib_path)

    cur_mtime = lib_path.stat().st_mtime
    if _LIB_CACHE is None or cur_mtime != _LIB_MTIME:
        lib = ctypes.CDLL(str(lib_path))
        lib.diffplace_abi_version.argtypes = []
        lib.diffplace_abi_version.restype = ctypes.c_int

        dbl_p = ctypes.POINTER(ctypes.c_double)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        lib.diffplace_legalise.argtypes = [
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            dbl_p,
            dbl_p,
            u8_p,
            dbl_p,
            dbl_p,
            dbl_p,
            dbl_p,
            ctypes.c_int,
            dbl_p,
            dbl_p,
            dbl_p,
        ]
        lib.diffplace_legalise.restype = ctypes.c_int

        lib.diffplace_anneal.argtypes = [
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            dbl_p,
            dbl_p,
            u8_p,
            dbl_p,
            dbl_p,
            ctypes.c_int,
            dbl_p,
            ctypes.c_int,
            i32_p,
            i32_p,
            dbl_p,
            dbl_p,
            ctypes.c_int,
            i32_p,
            i32_p,
            dbl_p,
            dbl_p,
            dbl_p,
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.c_double,
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            dbl_p,
            dbl_p,
            dbl_p,
        ]
        lib.diffplace_anneal.restype = ctypes.c_int
        _LIB_CACHE = lib
        _LIB_MTIME = cur_mtime
    return _LIB_CACHE


def _keepout_flat(board: Board) -> np.ndarray:
    """Pack keep-outs into a contiguous (n_ko, 4) float64 array."""
    if not board.keepouts:
        return np.zeros((1, 4), dtype=np.float64)
    return np.ascontiguousarray(
        [[k.x, k.y, k.width, k.height] for k in board.keepouts], dtype=np.float64
    )


def legalise_cpp(
    board: Board, x_in: np.ndarray, y_in: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Legalise component positions using the C++17 grid-hash spiral search."""
    n = len(board.components)
    out_x = np.zeros(n, dtype=np.float64)
    out_y = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out_x, out_y, True

    lib = get_cpp_lib()
    w, h, fixed_bool, x0, y0 = board.component_arrays()
    w_c = np.ascontiguousarray(w, dtype=np.float64)
    h_c = np.ascontiguousarray(h, dtype=np.float64)
    f_c = np.ascontiguousarray(fixed_bool, dtype=np.uint8)
    x0_c = np.ascontiguousarray(x0, dtype=np.float64)
    y0_c = np.ascontiguousarray(y0, dtype=np.float64)
    tx_c = np.ascontiguousarray(x_in, dtype=np.float64)
    ty_c = np.ascontiguousarray(y_in, dtype=np.float64)
    ko_c = _keepout_flat(board)

    dbl_p = ctypes.POINTER(ctypes.c_double)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    ok = lib.diffplace_legalise(
        n,
        float(board.width),
        float(board.height),
        float(board.clearance),
        float(board.edge_margin),
        w_c.ctypes.data_as(dbl_p),
        h_c.ctypes.data_as(dbl_p),
        f_c.ctypes.data_as(u8_p),
        x0_c.ctypes.data_as(dbl_p),
        y0_c.ctypes.data_as(dbl_p),
        tx_c.ctypes.data_as(dbl_p),
        ty_c.ctypes.data_as(dbl_p),
        len(board.keepouts),
        ko_c.ctypes.data_as(dbl_p),
        out_x.ctypes.data_as(dbl_p),
        out_y.ctypes.data_as(dbl_p),
    )
    return out_x, out_y, bool(ok == 1)
