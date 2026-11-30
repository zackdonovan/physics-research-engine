"""Outward-rounded interval evaluation of real SymPy expressions at exact points.

`enclose(expr, point, prec)` returns an `mpmath.iv.mpf` interval guaranteed to
contain the real value of `expr` at `point`, or `None` when the expression is
outside the supported real fragment or undefined on part of the enclosure
(e.g. a logarithm of an interval that reaches zero).

Trusted base: mpmath's interval arithmetic (outward rounding for +, -, *, /,
integer powers, sqrt, exp, log, sin, cos, tan, pi, e). `atan` and `asin` are
not provided by `mpmath.iv`; they are monotone, so endpoint values computed at
working precision are widened by 2**(16 - prec) relative plus one ulp at the
working precision. This widening dominates the documented mpmath rounding error
by many orders of magnitude, but it is an additional trust assumption.
"""

import mpmath
from mpmath import iv
import sympy as sp


class Unsupported(Exception):
    pass


def _monotone(f, x, prec):
    lo, hi = x.a, x.b
    with mpmath.workprec(prec + 20):
        a, b = f(mpmath.mpf(lo)), f(mpmath.mpf(hi))
        pad = mpmath.mpf(2) ** (16 - prec)
        a -= abs(a) * pad + pad
        b += abs(b) * pad + pad
    return iv.mpf([a, b])


def _contains_zero(x):
    return x.a <= 0 <= x.b


def _ev(expr, point, prec):
    if expr in point:
        return iv.mpf(point[expr])
    if expr.is_Integer:
        return iv.mpf(int(expr))
    if expr.is_Rational:
        return iv.mpf(int(expr.p)) / iv.mpf(int(expr.q))
    if expr is sp.pi:
        return iv.pi
    if expr is sp.E:
        return iv.e
    if expr.is_Float:
        # A Float is a binary rational at its own precision; enclose exactly.
        m, e = sp.Float(expr)._mpf_[1], sp.Float(expr)._mpf_[2]
        sign = -1 if sp.Float(expr)._mpf_[0] else 1
        return iv.mpf(sign * m) * iv.mpf(2) ** e
    if expr.is_Symbol:
        raise Unsupported(f"no value for {expr}")
    args = [_ev(a, point, prec) for a in expr.args]
    if expr.is_Add:
        total = args[0]
        for a in args[1:]:
            total = total + a
        return total
    if expr.is_Mul:
        total = args[0]
        for a in args[1:]:
            total = total * a
        return total
    if expr.is_Pow:
        base, exponent = args
        e = expr.exp
        if e.is_Integer:
            n = int(e)
            if n < 0 and _contains_zero(base):
                raise Unsupported("negative power of an interval containing zero")
            return base ** n
        if e == sp.S.Half:
            if base.a < 0:
                raise Unsupported("sqrt of a possibly negative interval")
            return iv.sqrt(base)
        if e.is_Rational:
            if base.a <= 0:
                raise Unsupported("non-integer power of a possibly non-positive interval")
            return iv.exp(iv.log(base) * exponent)
        if base.a <= 0:
            raise Unsupported("real power of a possibly non-positive interval")
        return iv.exp(iv.log(base) * exponent)
    func = expr.func
    (a,) = args if len(args) == 1 else (None,)
    if a is None:
        raise Unsupported(f"unsupported {func}")
    if func is sp.sin:
        return iv.sin(a)
    if func is sp.cos:
        return iv.cos(a)
    if func is sp.tan:
        c = iv.cos(a)
        if _contains_zero(c):
            raise Unsupported("tan pole")
        return iv.sin(a) / c
    if func is sp.exp:
        return iv.exp(a)
    if func is sp.log:
        if a.a <= 0:
            raise Unsupported("log of a possibly non-positive interval")
        return iv.log(a)
    if func is sp.Abs:
        return abs(a)
    if func is sp.atan:
        return _monotone(mpmath.atan, a, prec)
    if func is sp.asin:
        if a.a < -1 or a.b > 1:
            raise Unsupported("asin outside [-1, 1]")
        return _monotone(mpmath.asin, a, prec)
    raise Unsupported(f"unsupported {func}")


def enclose(expr, point, prec=128):
    """Return an interval enclosing expr at an exact rational point, or None."""
    old = iv.prec
    iv.prec = prec
    try:
        exact = {sym: sp.Rational(val) for sym, val in point.items()}
        ipoint = {}
        for sym, val in exact.items():
            ipoint[sym] = iv.mpf(int(val.p)) / iv.mpf(int(val.q))
        value = _ev(sp.sympify(expr), ipoint, prec)
        if not (mpmath.isfinite(value.a) and mpmath.isfinite(value.b)):
            return None
        return value
    except (Unsupported, ValueError, ZeroDivisionError):
        return None
    finally:
        iv.prec = old


def certified_nonzero(expr, point, precisions=(64, 128, 256, 512)):
    """Return (interval, prec) when an enclosure excludes zero, else None."""
    for prec in precisions:
        value = enclose(expr, point, prec)
        if value is None:
            # Undefined or unsupported; higher precision can still tighten
            # an enclosure whose sign was ambiguous (e.g. sqrt near 0).
            continue
        if not _contains_zero(value):
            return value, prec
    return None
