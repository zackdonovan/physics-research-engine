"""Exact truncated power series in one variable over Fractions (oracle only).

A series is a list of N Fraction coefficients [a_0, ..., a_{N-1}] representing
sum a_k x^k mod x^N. Elementary functions are applied to series with zero
constant term through their Maclaurin coefficients, which is exact because the
argument is nilpotent modulo x^N.
"""

from fractions import Fraction
from math import factorial


def mul(a, b):
    n = len(a)
    out = [Fraction(0)] * n
    for i, ai in enumerate(a):
        if ai:
            for j in range(n - i):
                out[i + j] += ai * b[j]
    return out


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def scale(a, s):
    return [x * s for x in a]


def compose(coeffs, p):
    """sum_k coeffs[k] p^k for p with p[0] == 0."""
    if p[0] != 0:
        raise ValueError("argument must have zero constant term")
    n = len(p)
    out = [Fraction(0)] * n
    term = [Fraction(1)] + [Fraction(0)] * (n - 1)
    for c in coeffs[:n]:
        out = add(out, scale(term, c))
        term = mul(term, p)
    return out


def maclaurin(name, n, r=None):
    if name == "exp":
        return [Fraction(1, factorial(k)) for k in range(n)]
    if name == "log1p":
        return [Fraction(0)] + [Fraction((-1) ** (k + 1), k) for k in range(1, n)]
    if name == "sin":
        return [Fraction(0) if k % 2 == 0 else Fraction((-1) ** (k // 2), factorial(k)) for k in range(n)]
    if name == "cos":
        return [Fraction((-1) ** (k // 2), factorial(k)) if k % 2 == 0 else Fraction(0) for k in range(n)]
    if name == "geometric":
        return [Fraction(1)] * n
    if name == "binomial":  # (1 + t)^r
        out, c = [], Fraction(1)
        for k in range(n):
            out.append(c)
            c = c * (Fraction(r) - k) / (k + 1)
        return out
    raise ValueError(name)


def apply(name, p, r=None):
    return compose(maclaurin(name, len(p), r), p)


def from_poly(coeffs, n):
    out = [Fraction(0)] * n
    for k, c in enumerate(coeffs[:n]):
        out[k] = Fraction(c)
    return out
