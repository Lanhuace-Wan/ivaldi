"""Example pure-Python float32 DSP oracle for the Generic Declarative Kernel Compiler.

Demonstrates compiling an arbitrary f32 array-to-array DSP kernel (FIR convolution with
linear boundary extension + f64 accumulation) via JSON spec alone — zero custom harness code.
"""

from __future__ import annotations


def fir_linear_pad_oracle(
    x: list[float],
    n: int,
    h: list[float],
    n_taps: int,
) -> dict[str, list[float]]:
    """Apply an n_taps causal/centered FIR filter `h` to signal `x[0..n-1]` using
    linear boundary extension (`padtype='line'`, matching SciPy/Melos audio resampling)
    with f64 internal accumulation, returning `{'y': y_out}`.
    """
    if n == 0:
        return {"y": []}
    half = n_taps // 2
    slope = (x[n - 1] - x[0]) / (n - 1) if n > 1 else 0.0
    x_first = float(x[0])
    x_last = float(x[n - 1])
    y = [0.0] * n
    for i in range(n):
        acc = 0.0
        base = i + half
        for k in range(n_taps):
            p = base - k
            if p < 0:
                xv = x_first + p * slope
            elif p >= n:
                xv = x_last + (p - (n - 1)) * slope
            else:
                xv = float(x[p])
            acc += float(h[k]) * xv
        y[i] = float(acc)
    return {"y": y}
