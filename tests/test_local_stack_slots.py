# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re

import numpy as np

from numba_cuda_mlir import cuda


def _compiled_mlir(kernel):
    return next(iter(kernel.inspect_mlir().values()))


def _compiled_ptx(kernel):
    return next(iter(kernel.inspect_asm().values()))


def _truncated_slot_loads(mlir):
    """Return the stack slot loads and loaded fields that the kernel truncates to i1."""
    slots = set(re.findall(r"(%\w+) = (?:memref|llvm)\.alloca", mlir))
    loads = {
        result
        for result, slot in re.findall(r"(%\w+) = (?:memref|llvm)\.load (%\w+)", mlir)
        if slot in slots
    }
    fields = {
        result
        for result, aggregate in re.findall(r"(%\w+) = llvm\.extractvalue (%\w+)\[", mlir)
        if aggregate in loads
    }
    truncated = set(re.findall(r"arith\.trunci (%\w+) : \w+ to i1", mlir))
    return truncated & (loads | fields)


def test_multiply_assigned_boolean_loads_through_slot_conversion():
    @cuda.jit
    def kernel(inp, out):
        flag = inp[0] > 0
        if inp[1] > 0:
            flag = inp[2] > 0
        else:
            flag = inp[3] > 0
        out[0] = flag

    out = np.zeros(1, dtype=np.bool_)
    for inp, expected in (
        (np.array([1, 1, 0, 1], dtype=np.int32), False),
        (np.array([0, 0, 0, 1], dtype=np.int32), True),
    ):
        kernel[1, 1](inp, out)
        assert out[0] == expected

    assert _truncated_slot_loads(_compiled_mlir(kernel))


def test_multiply_assigned_unituple_loads_through_slot_conversion():
    @cuda.jit
    def kernel(inp, out):
        flags = (inp[0] > 0, inp[1] > 0)
        if inp[2] > 0:
            flags = (inp[3] > 0, inp[4] > 0)
        else:
            flags = (inp[5] > 0, inp[6] > 0)
        out[0] = flags[0]
        out[1] = flags[1]

    out = np.zeros(2, dtype=np.bool_)
    for inp, expected in (
        (np.array([0, 0, 1, 1, 0, 0, 1], dtype=np.int32), [True, False]),
        (np.array([1, 1, 0, 0, 1, 0, 1], dtype=np.int32), [False, True]),
    ):
        kernel[1, 1](inp, out)
        np.testing.assert_array_equal(out, expected)

    assert len(_truncated_slot_loads(_compiled_mlir(kernel))) >= 2


def test_multiply_assigned_heterogeneous_tuple_loads_through_slot_conversion():
    @cuda.jit
    def kernel(inp, bool_out, int_out):
        pair = (inp[0] > 0, inp[1])
        if inp[2] > 0:
            pair = (inp[3] > 0, inp[4])
        else:
            pair = (inp[5] > 0, inp[6])
        bool_out[0] = pair[0]
        int_out[0] = pair[1]

    bool_out = np.zeros(1, dtype=np.bool_)
    int_out = np.zeros(1, dtype=np.int32)
    for inp, expected in (
        (np.array([0, 0, 1, 1, 8, 0, 9], dtype=np.int32), (True, 8)),
        (np.array([1, 1, 0, 0, 8, 0, 9], dtype=np.int32), (False, 9)),
    ):
        kernel[1, 1](inp, bool_out, int_out)
        assert (bool_out[0], int_out[0]) == expected

    assert _truncated_slot_loads(_compiled_mlir(kernel))


def test_multiply_assigned_optional_loads_through_slot_conversion():
    @cuda.jit
    def kernel(inp, out):
        value = inp[0]
        if inp[1] > 0:
            value = None
        else:
            value = inp[2]
        if value is None:
            out[0] = np.int32(-1)
        else:
            out[0] = value

    out = np.zeros(1, dtype=np.int32)
    for inp, expected in (
        (np.array([7, 1, 9], dtype=np.int32), -1),
        (np.array([7, 0, 9], dtype=np.int32), 9),
    ):
        kernel[1, 1](inp, out)
        assert out[0] == expected

    assert _truncated_slot_loads(_compiled_mlir(kernel))


def test_loop_carried_boolean_local_stays_in_a_predicate_register():
    @cuda.jit
    def kernel(dts, out, n):
        t = np.float32(0.0)
        t64 = 0.0
        finished = False
        truncated = False
        i = 0
        while not finished:
            dt_raw = dts[i % n]
            if truncated:
                t64 = t64 + np.float64(dt_raw)
            remaining = np.float32(50.0) - t
            dt_eff = dt_raw
            truncated = False
            if dt_raw > remaining:
                dt_eff = remaining
                truncated = dt_raw > np.float32(2.0) * remaining
            t += dt_eff
            i += 1
            finished = finished or t >= np.float32(50.0) or i > 1000
        out[0] = t + np.float32(t64)

    out = np.zeros(1, dtype=np.float32)
    kernel[1, 1](np.full(4, 7.0, dtype=np.float32), out, 4)
    assert out[0] == 50.0

    assert re.search(r"\bmov\.pred\b", _compiled_ptx(kernel))


def test_boolean_array_reads_every_nonzero_byte_as_true():
    @cuda.jit
    def kernel(flags, direct, via_local):
        i = cuda.grid(1)
        if i < flags.size:
            direct[i] = 1 if flags[i] else 0
            flag = False
            if i >= 0:
                flag = flags[i]
            via_local[i] = 1 if flag else 0

    flags = np.arange(4, dtype=np.uint8).view(np.bool_)
    direct = np.full(flags.size, -1, dtype=np.int32)
    via_local = np.full(flags.size, -1, dtype=np.int32)
    kernel[1, flags.size](flags, direct, via_local)

    expected = (flags.view(np.uint8) != 0).astype(np.int32)
    np.testing.assert_array_equal(direct, expected)
    np.testing.assert_array_equal(via_local, expected)
    assert _truncated_slot_loads(_compiled_mlir(kernel))
