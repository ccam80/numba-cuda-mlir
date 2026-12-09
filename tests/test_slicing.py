# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from numba_cuda_mlir import cuda
from numba_cuda_mlir import compiler, testing
import numpy as np
import pytest


def test_numba_issue_9324():
    # https://github.com/numba/numba/issues/9324
    @cuda.jit(dump=True)
    def f_gpu(array):
        i = cuda.grid(1)

        array1 = array[:, 1]
        array0 = array[:, 0]

        if i < array.shape[0]:
            array1[i] += 1.0
            array1[i] = array0[i]

    array_cpu = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)

    f_gpu.forall(array_cpu.shape[0])(array_cpu)
    print(array_cpu)
    assert np.allclose(array_cpu, np.array([[1, 1, 3], [4, 4, 6]]))


INCOMPLETE_SLICE_CASES = (
    (
        [5, 2, 4],
        np.array(
            [
                [[1, 1, 1, 1], [1, 1, 1, 1]],
                [[1, 1, 1, 1], [1, 1, 1, 1]],
                [[1, 1, 1, 1], [1, 1, 1, 1]],
                [[5, 5, 5, 5], [5, 5, 5, 5]],
                [[1, 1, 1, 1], [1, 1, 1, 1]],
            ],
            dtype=np.int32,
        ),
    ),
    ([4, 1, 2], np.array([[[1, 1]], [[1, 1]], [[1, 1]], [[5, 5]]], dtype=np.int32)),
)


@pytest.mark.parametrize("shape,answer", INCOMPLETE_SLICE_CASES)
def test_incomplete_slice(shape, answer):
    shape = tuple(shape)

    @cuda.jit(dump=True, print_after_all=False)
    def k(array: cuda.DeviceNDArray):
        array[3] = 5

    h = np.ones(shape, dtype=np.int32)
    d = cuda.to_device(h)
    k[1, 1](d)
    assert np.allclose(d.copy_to_host(), answer), f"Expected {answer}, got {d.copy_to_host()}"

    # CHECK-LABEL: gpu.func
    # CHECK-SAME: (%[[ARG:.+]]: memref
    # CHECK-SAME: kernel
    # CHECK: scf.forall
    # CHECK: memref.store %{{.+}}, %[[ARG]]

    cres = compiler.compile_for(k, d)
    mlir = cres.mlir_module_str
    testing.filecheck_with_comments(mlir)


@pytest.mark.parametrize("start", [0, 1, 3])
def test_slice_axis0_offset_2d(start):
    rows, cols, window = 6, 4, 2

    @cuda.jit
    def k(src, dst, s):
        view = src[s:]
        for r in range(window):
            for c in range(cols):
                dst[r, c] = view[r, c]

    src = np.arange(rows * cols, dtype=np.float64).reshape(rows, cols)
    dst = cuda.to_device(np.zeros((window, cols), dtype=np.float64))
    k[1, 1](cuda.to_device(src), dst, start)
    np.testing.assert_array_equal(dst.copy_to_host(), src[start : start + window])


def test_slice_axis0_offset_3d_per_block():
    num_blocks, chunk, rows, cols = 4, 2, 3, 5

    @cuda.jit
    def k(src, dst):
        base = cuda.blockIdx.x * chunk
        view = src[base:]
        for m in range(chunk):
            for r in range(rows):
                for c in range(cols):
                    dst[base + m, r, c] = view[m, r, c]

    n = num_blocks * chunk
    src = np.arange(n * rows * cols, dtype=np.float64).reshape(n, rows, cols)
    dst = cuda.to_device(np.zeros_like(src))
    k[num_blocks, 1](cuda.to_device(src), dst)
    np.testing.assert_array_equal(dst.copy_to_host(), src)


@pytest.mark.parametrize(
    "start,stop,step",
    [
        (-3, None, None),
        (-7, -2, None),
        (4, 50, None),
        (-50, 3, None),
        (5, 2, None),
        (None, None, 2),
        (1, 7, 3),
        (None, None, -1),
        (None, None, -2),
        (5, 1, -1),
        (5, 0, -3),
        (-2, None, -1),
    ],
)
def test_tuple_index_slice(start, stop, step):
    omit_start, omit_stop, omit_step = start is None, stop is None, step is None

    @cuda.jit
    def kernel(src, row_out, col_out, sizes, runtime_start, runtime_stop, runtime_step):
        start = None if omit_start else runtime_start
        stop = None if omit_stop else runtime_stop
        step = None if omit_step else runtime_step
        row = src[1, start:stop:step]
        col = src[start:stop:step, 2]
        sizes[0] = row.size
        sizes[1] = col.size
        for i in range(row.size):
            row_out[i] = row[i]
        for i in range(col.size):
            col_out[i] = col[i]

    src = np.arange(6 * 8, dtype=np.float64).reshape(6, 8)
    selection = slice(start, stop, step)
    row_out = cuda.to_device(np.full(8, -1.0))
    col_out = cuda.to_device(np.full(6, -1.0))
    sizes = cuda.to_device(np.full(2, -1, dtype=np.int64))
    kernel[1, 1](cuda.to_device(src), row_out, col_out, sizes, start or 0, stop or 0, step or 1)
    row, col = src[1, selection], src[selection, 2]
    np.testing.assert_array_equal(sizes.copy_to_host(), [row.size, col.size])
    np.testing.assert_array_equal(row_out.copy_to_host()[: row.size], row)
    np.testing.assert_array_equal(col_out.copy_to_host()[: col.size], col)


if __name__ == "__main__":
    test_incomplete_slice(*INCOMPLETE_SLICE_CASES[0])
    test_slice_axis0_offset_2d(3)
    test_slice_axis0_offset_3d_per_block()
