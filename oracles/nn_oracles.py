"""Exact reference Python oracles for Ivaldi general-purpose quantized NN kernels."""

from __future__ import annotations

import math
from typing import Any


def _f32(x: float) -> float:
    import struct
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def oracle_gemm_q8_f32(
    a_q: list[int],
    a_scale: list[float],
    b_q: list[int],
    b_scale: list[float],
    out: list[float],
    M: int,
    N: int,
    K: int,
    out_stride: int,
) -> dict[str, Any]:
    if M < 0 or M > 4096 or N < 0 or N > 4096 or K < 0 or K > 4096 or out_stride < N or out_stride > 4096:
        return {"return_code": -1, "out": list(out)}
    if M == 0 or N == 0 or K == 0:
        return {"return_code": 0, "out": list(out)}
    res = list(out)
    for m in range(M):
        a_off = m * K
        a_s = float(a_scale[m])
        o_off = m * out_stride
        for n in range(N):
            b_off = n * K
            acc = 0
            for k in range(K):
                acc += int(a_q[a_off + k]) * int(b_q[b_off + k])
            res[o_off + n] = float(res[o_off + n]) + float(acc) * (a_s * float(b_scale[n]))
    return {"return_code": 0, "out": res}


def _sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def oracle_gru_step_q8_f32(
    x_proj: list[float],
    h_prev: list[float],
    r_q: list[int],
    r_scale: list[float],
    b_h: list[float],
    H: int,
) -> dict[str, Any]:
    if H < 0 or H > 2048:
        return {"return_code": -1, "h_out": []}
    if H == 0:
        return {"return_code": 0, "h_out": []}

    # Dynamic per-vector symmetric int8 quantization of h_prev
    amax = 0.0
    for i in range(H):
        v = abs(float(h_prev[i]))
        if v > amax:
            amax = v
    h_scale = (amax / 127.0) if amax > 1e-12 else 1.0
    inv_scale = 1.0 / h_scale
    h_q = [0] * H
    for i in range(H):
        q = int(math.floor(float(h_prev[i]) * inv_scale + 0.5)) if h_prev[i] >= 0.0 else int(math.ceil(float(h_prev[i]) * inv_scale - 0.5))
        if q > 127:
            q = 127
        elif q < -127:
            q = -127
        h_q[i] = q

    r_proj = [0.0] * (3 * H)
    for row in range(3 * H):
        off = row * H
        acc = 0
        for k in range(H):
            acc += int(r_q[off + k]) * h_q[k]
        r_proj[row] = float(acc) * (h_scale * float(r_scale[row])) + float(b_h[row])

    res = [0.0] * H
    for i in range(H):
        z = _sigmoid(float(x_proj[i]) + r_proj[i])
        r = _sigmoid(float(x_proj[H + i]) + r_proj[H + i])
        n = math.tanh(float(x_proj[2 * H + i]) + r * r_proj[2 * H + i])
        res[i] = (1.0 - z) * n + z * float(h_prev[i])
    return {"return_code": 0, "h_out": res}
