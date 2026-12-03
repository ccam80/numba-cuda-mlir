# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from numba_cuda_mlir import cuda
from numba_cuda_mlir.numba_cuda.types import float32, float64

ROWS, COLS = 4, 6
SOURCE = np.arange(ROWS * COLS, dtype=np.float64).reshape(ROWS, COLS)


@cuda.jit(device=True, inline=True)
def fill(m):
    for r in range(ROWS):
        for c in range(COLS):
            m[r, c] = r * COLS + c


@cuda.jit(device=True, inline=True)
def store(view, out):
    out[0] = view.shape[0]
    for i in range(view.shape[0]):
        out[i + 1] = view[i]


@cuda.jit
def local_column(out, i):
    m = cuda.local.array((ROWS, COLS), float64)
    fill(m)
    store(m[:, 2], out)


@cuda.jit
def shared_column(out, i):
    m = cuda.shared.array((ROWS, COLS), float64)
    fill(m)
    store(m[:, 2], out)


@cuda.jit
def local_rows(out, i):
    m = cuda.local.array((ROWS, COLS), float64)
    fill(m)
    store(m[1:3, 0], out)


@cuda.jit
def shared_rows(out, i):
    m = cuda.shared.array((ROWS, COLS), float64)
    fill(m)
    store(m[1:3, 0], out)


@cuda.jit
def local_row(out, i):
    m = cuda.local.array((ROWS, COLS), float64)
    fill(m)
    store(m[i, :], out)


@cuda.jit
def shared_row(out, i):
    m = cuda.shared.array((ROWS, COLS), float64)
    fill(m)
    store(m[i, :], out)


@pytest.mark.parametrize(
    "kernel, i, index",
    [
        pytest.param(local_column, 0, (slice(None), 2), id="local-column"),
        pytest.param(shared_column, 0, (slice(None), 2), id="shared-column"),
        pytest.param(local_rows, 0, (slice(1, 3), 0), id="local-rows"),
        pytest.param(shared_rows, 0, (slice(1, 3), 0), id="shared-rows"),
        pytest.param(local_row, 2, (2, slice(None)), id="local-row"),
        pytest.param(shared_row, 2, (2, slice(None)), id="shared-row"),
        pytest.param(local_row, -1, (-1, slice(None)), id="local-last-row"),
        pytest.param(shared_row, -1, (-1, slice(None)), id="shared-last-row"),
    ],
)
def test_tuple_index_of_static_shape_array(kernel, i, index):
    view = SOURCE[index]
    out = np.full(1 + max(ROWS, COLS), -1.0)
    kernel[1, 1](out, i)
    assert out[0] == view.shape[0]
    np.testing.assert_array_equal(out[1 : 1 + view.shape[0]], view)


TAIL = slice(3, 3)
EMPTY = slice(0, 0)


@cuda.jit(device=True, inline=True)
def take_tail(buf):
    return buf[TAIL]


@cuda.jit(device=True, inline=True)
def take_empty(view):
    return view[EMPTY]


@cuda.jit(device=True, inline=True)
def use_tail(tail, out):
    empty = take_empty(tail)
    for i in range(empty.shape[0]):
        empty[i] = float32(-1.0)
    out[0] = tail.shape[0]
    out[1] = empty.shape[0]


@cuda.jit
def local_empty_tail(out):
    buf = cuda.local.array(3, float32)
    for i in range(3):
        buf[i] = out[i + 2]
    use_tail(take_tail(buf), out)
    for i in range(3):
        out[i + 2] = buf[i] + 1


def test_empty_tail_slice_of_local_array():
    buf = np.arange(1, 4, dtype=np.float32)
    out = np.concatenate([np.zeros(2, np.float32), buf])
    local_empty_tail[1, 1](out)
    tail = buf[TAIL]
    expected = np.concatenate([[tail.shape[0], tail[EMPTY].shape[0]], buf + 1])
    np.testing.assert_array_equal(out, expected)
