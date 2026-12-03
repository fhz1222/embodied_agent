"""统计：Wilson 区间（单组成功率）与精确 McNemar 检验（配对比较）。"""

from __future__ import annotations

import math

from scipy.stats import binomtest


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b: int, c: int) -> float:
    """配对二元结果的精确 McNemar 检验。b = A 成功 B 失败的回合数，c = A 失败 B 成功的回合数。"""
    if b + c == 0:
        return 1.0
    return float(binomtest(b, b + c, 0.5).pvalue)


def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n if n else 0:.0%}（Wilson 95% {lo:.0%}～{hi:.0%}）"
