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
_NATIVE_REASON = {
    0: "placement_failed",
    1: "ok",
    2: "fixed_overlap",
    3: "fixed_keepout_overlap",
    4: "fixed_outside_board",
    5: "invalid_input",
}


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

        lib.diffplace_repair_decoupling.argtypes = [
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
            ctypes.c_int,
            i32_p,
            i32_p,
            dbl_p,
            dbl_p,
            dbl_p,
            dbl_p,
            dbl_p,
        ]
        lib.diffplace_repair_decoupling.restype = ctypes.c_int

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


def _float64_array(values: np.ndarray, name: str, expected: int) -> np.ndarray:
    """Validate and pack a real finite one-dimensional array for ctypes."""
    arr = np.asarray(values)
    if arr.ndim != 1 or len(arr) != expected:
        raise ValueError(f"{name} must contain one value per component.")
    if not np.issubdtype(arr.dtype, np.number) or np.iscomplexobj(arr):
        raise ValueError(f"{name} must contain real numeric values.")
    result = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values.")
    return result


def legalise_cpp_detailed(
    board: Board, x_in: np.ndarray, y_in: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool, str]:
    """Legalise with C++ and return the native success or failure reason."""
    n = len(board.components)
    out_x = np.zeros(n, dtype=np.float64)
    out_y = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out_x, out_y, True, "ok"

    w, h, fixed_bool, x0, y0 = board.component_arrays()
    w_c = _float64_array(w, "component widths", n)
    h_c = _float64_array(h, "component heights", n)
    x0_c = _float64_array(x0, "fixed x coordinates", n)
    y0_c = _float64_array(y0, "fixed y coordinates", n)
    tx_c = _float64_array(x_in, "x_in", n)
    ty_c = _float64_array(y_in, "y_in", n)
    f_c = np.ascontiguousarray(fixed_bool, dtype=np.uint8)
    ko_c = _keepout_flat(board)
    if not np.all(np.isfinite(ko_c)):
        raise ValueError("keep-out geometry must contain only finite values.")
    scalars = (board.width, board.height, board.clearance, board.edge_margin)
    if not all(np.isfinite(value) for value in scalars):
        raise ValueError("board geometry must contain only finite values.")

    lib = get_cpp_lib()
    dbl_p = ctypes.POINTER(ctypes.c_double)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    status = lib.diffplace_legalise(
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
    reason = _NATIVE_REASON.get(int(status), "unknown_native_status")
    return out_x, out_y, status == 1, reason


def legalise_cpp(
    board: Board, x_in: np.ndarray, y_in: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Legalise component positions using the C++17 grid-hash spiral search."""
    out_x, out_y, ok, _ = legalise_cpp_detailed(board, x_in, y_in)
    return out_x, out_y, ok


def repair_decoupling_cpp(
    board: Board, x_in: np.ndarray, y_in: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Repair decoupling violations with the C++ spatial-hash spiral search."""
    n = len(board.components)
    original_x = _float64_array(x_in, "x_in", n)
    original_y = _float64_array(y_in, "y_in", n)
    if n == 0:
        return original_x.copy(), original_y.copy(), True

    w, h, fixed_bool, x0, y0 = board.component_arrays()
    w_c = _float64_array(w, "component widths", n)
    h_c = _float64_array(h, "component heights", n)
    x0_c = _float64_array(x0, "fixed x coordinates", n)
    y0_c = _float64_array(y0, "fixed y coordinates", n)
    f_c = np.ascontiguousarray(fixed_bool, dtype=np.uint8)
    ko_c = _keepout_flat(board)
    if not np.all(np.isfinite(ko_c)):
        raise ValueError("keep-out geometry must contain only finite values.")

    n_dec = len(board.decoupling)
    dec_cap_values = np.asarray(
        [rule.cap_id for rule in board.decoupling] if n_dec else [0], dtype=np.int32
    )
    dec_ic_values = np.asarray(
        [rule.ic_id for rule in board.decoupling] if n_dec else [0], dtype=np.int32
    )
    if np.any(dec_cap_values < 0) or np.any(dec_cap_values >= n):
        raise ValueError("decoupling capacitor indices must be valid components.")
    if np.any(dec_ic_values < 0) or np.any(dec_ic_values >= n):
        raise ValueError("decoupling IC indices must be valid components.")
    dec_dx_values = np.asarray(
        [board.components[rule.ic_id].pins[rule.ic_pin][0] for rule in board.decoupling]
        if n_dec
        else [0.0],
        dtype=np.float64,
    )
    dec_dy_values = np.asarray(
        [board.components[rule.ic_id].pins[rule.ic_pin][1] for rule in board.decoupling]
        if n_dec
        else [0.0],
        dtype=np.float64,
    )
    dec_dmax_values = np.asarray(
        [rule.d_max for rule in board.decoupling] if n_dec else [1.0],
        dtype=np.float64,
    )
    if not all(
        np.all(np.isfinite(values))
        for values in (dec_dx_values, dec_dy_values, dec_dmax_values)
    ):
        raise ValueError("decoupling geometry must contain only finite values.")

    out_x = np.zeros(n, dtype=np.float64)
    out_y = np.zeros(n, dtype=np.float64)
    lib = get_cpp_lib()
    dbl_p = ctypes.POINTER(ctypes.c_double)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    status = lib.diffplace_repair_decoupling(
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
        original_x.ctypes.data_as(dbl_p),
        original_y.ctypes.data_as(dbl_p),
        len(board.keepouts),
        ko_c.ctypes.data_as(dbl_p),
        n_dec,
        np.ascontiguousarray(dec_cap_values).ctypes.data_as(i32_p),
        np.ascontiguousarray(dec_ic_values).ctypes.data_as(i32_p),
        np.ascontiguousarray(dec_dx_values).ctypes.data_as(dbl_p),
        np.ascontiguousarray(dec_dy_values).ctypes.data_as(dbl_p),
        np.ascontiguousarray(dec_dmax_values).ctypes.data_as(dbl_p),
        out_x.ctypes.data_as(dbl_p),
        out_y.ctypes.data_as(dbl_p),
    )
    if status != 1:
        return original_x.copy(), original_y.copy(), False
    return out_x, out_y, True
