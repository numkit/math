/// @file math.hpp
/// @defgroup group_math Applied Mathematics and Data Analysis
/// @brief Polynomials, interpolation, adaptive quadrature, computational geometry, special functions, combinatorics, set operations, histogram binning, and split-apply-combine grouping.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/fn_handle.hpp>
#include <numkit/value/value.hpp>

#ifndef NUMKIT_MATH_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_MATH_EXPORTS)
#      define NUMKIT_MATH_API __declspec(dllexport)
#    elif defined(NUMKIT_MATH_STATIC)
#      define NUMKIT_MATH_API
#    else
#      define NUMKIT_MATH_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_MATH_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_MATH_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
} // namespace numkit

namespace numkit::math {

/// @addtogroup group_math
/// @{

/// @brief Register all applied-math builtins into the bare namespace.
/// @param ctx  Target plugin context receiving the global math entries.
NUMKIT_MATH_API void install(PluginContext &ctx);

// ── Polynomials ──────────────────────────────────────────────────────────────

/// @brief Polynomial with specified roots or characteristic polynomial of a matrix (`poly(r)`).
/// @param r   Vector of roots or square numeric matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Row vector of polynomial coefficients in descending powers.
[[nodiscard]] NUMKIT_MATH_API Value poly(const Value &r, keel::Allocator *mr = nullptr);

/// @brief Polynomial roots (`roots(p)`).
/// @param p   Vector of polynomial coefficients in descending powers.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Column vector of polynomial roots.
[[nodiscard]] NUMKIT_MATH_API Value roots(const Value &p, keel::Allocator *mr = nullptr);

/// @brief Polynomial derivative (`polyder(p)`, `q = polyder(a, b)`, or `[q, d] = polyder(b, a)`).
/// @param b     Polynomial coefficient vector (or numerator polynomial for quotient derivative).
/// @param a     Optional second polynomial (product factor when 1 output, denominator when 2 outputs).
/// @param outs  Output slice (`[q]` for derivative/product, `[q, d]` for quotient).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void polyder(const Value &b, const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b   Polynomial coefficient vector.
/// @param a   Optional second polynomial factor for product derivative.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Derivative polynomial coefficient row vector.
[[nodiscard]] inline Value polyder(const Value &b, const Value &a = Value(), keel::Allocator *mr = nullptr) {
    Value out; polyder(b, a, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref polyder returning `[q]` or `[q, d]`.
/// @tparam N  Output arity in `[1, 2]`.
/// @param b   Polynomial coefficient vector (or numerator polynomial when `N == 2`).
/// @param a   Optional second polynomial (denominator polynomial when `N == 2`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple of derivative polynomial coefficients.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> polyder(const Value &b, const Value &a = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; polyder(b, a, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Polynomial integral (`polyint(p[, k])`).
/// @param p   Vector of polynomial coefficients in descending powers.
/// @param k   Optional scalar constant of integration (default `0`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Row vector of integrated polynomial coefficients.
[[nodiscard]] NUMKIT_MATH_API Value polyint(const Value &p, const Value &k = Value(), keel::Allocator *mr = nullptr);

/// @brief Polynomial evaluation and error-bound estimate (`[y, delta] = polyval(p, x[, S[, mu]])`).
/// @param p     Vector of polynomial coefficients in descending powers.
/// @param x     Evaluation point array.
/// @param S     Optional fit structure from @ref polyfit for uncertainty estimation.
/// @param mu    Optional centering and scaling vector `[mean; std]`.
/// @param outs  Output slice (`[y]` or `[y, delta]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void polyval(const Value &p, const Value &x, const Value &S, const Value &mu, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param p   Vector of polynomial coefficients in descending powers.
/// @param x   Evaluation point array.
/// @param S   Optional fit structure from @ref polyfit.
/// @param mu  Optional centering and scaling vector `[mean; std]`.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Evaluated values matching the shape of \p x.
[[nodiscard]] inline Value polyval(const Value &p, const Value &x, const Value &S = Value(), const Value &mu = Value(), keel::Allocator *mr = nullptr) {
    Value out; polyval(p, x, S, mu, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref polyval returning `[y]` or `[y, delta]`.
/// @tparam N  Output arity in `[1, 2]`.
/// @param p   Vector of polynomial coefficients in descending powers.
/// @param x   Evaluation point array.
/// @param S   Optional fit structure from @ref polyfit.
/// @param mu  Optional centering and scaling vector `[mean; std]`.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `{y[, delta]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> polyval(const Value &p, const Value &x, const Value &S = Value(), const Value &mu = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; polyval(p, x, S, mu, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Matrix polynomial evaluation (`polyvalm(p, A)`).
/// @param p   Vector of polynomial coefficients in descending powers.
/// @param A   Square floating-point matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Square matrix `p(A)`.
[[nodiscard]] NUMKIT_MATH_API Value polyvalm(const Value &p, const Value &A, keel::Allocator *mr = nullptr);

/// @brief Least-squares polynomial curve fitting (`[p, S, mu] = polyfit(x, y, n)`).
/// @param x     Sample x-coordinates.
/// @param y     Sample y-values matching `numel(x)`.
/// @param n     Non-negative integer polynomial degree.
/// @param outs  Output slice (`[p]`, `[p, S]`, or `[p, S, mu]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void polyfit(const Value &x, const Value &y, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x   Sample x-coordinates.
/// @param y   Sample y-values.
/// @param n   Non-negative integer polynomial degree.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Row vector of fitted polynomial coefficients.
[[nodiscard]] inline Value polyfit(const Value &x, const Value &y, const Value &n, keel::Allocator *mr = nullptr) {
    Value out; polyfit(x, y, n, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref polyfit returning `[p]`, `[p, S]`, or `[p, S, mu]`.
/// @tparam N  Output arity in `[1, 3]`.
/// @param x   Sample x-coordinates.
/// @param y   Sample y-values.
/// @param n   Non-negative integer polynomial degree.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `{p[, S[, mu]]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> polyfit(const Value &x, const Value &y, const Value &n, keel::Allocator *mr = nullptr) {
    Value buf[N]; polyfit(x, y, n, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Polynomial division and deconvolution (`[q, r] = polydiv(b, a)`).
/// @param b     Dividend polynomial coefficients.
/// @param a     Divisor polynomial coefficients.
/// @param outs  Output slice (`[q]` or `[q, r]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void polydiv(const Value &b, const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b   Dividend polynomial coefficients.
/// @param a   Divisor polynomial coefficients.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Quotient polynomial row vector.
[[nodiscard]] inline Value polydiv(const Value &b, const Value &a, keel::Allocator *mr = nullptr) {
    Value out; polydiv(b, a, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref polydiv returning `[q]` or `[q, r]`.
/// @tparam N  Output arity in `[1, 2]`.
/// @param b   Dividend polynomial coefficients.
/// @param a   Divisor polynomial coefficients.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `{q[, r]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> polydiv(const Value &b, const Value &a, keel::Allocator *mr = nullptr) {
    Value buf[N]; polydiv(b, a, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Partial fraction expansion in the Laplace s-domain (`[r, p, k] = residue(b, a[, tol])`).
/// @param b     Numerator polynomial coefficients in descending powers of `s`.
/// @param a     Denominator polynomial coefficients in descending powers of `s`.
/// @param tol   Optional pole-grouping tolerance argument.
/// @param outs  Output slice (`[r]`, `[r, p]`, or `[r, p, k]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void residue(const Value &b, const Value &a, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b    Numerator polynomial coefficients.
/// @param a    Denominator polynomial coefficients.
/// @param tol  Optional pole-grouping tolerance argument.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Column vector of residues `r`.
[[nodiscard]] inline Value residue(const Value &b, const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr) {
    Value out; residue(b, a, tol, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref residue returning `[r]`, `[r, p]`, or `[r, p, k]`.
/// @tparam N   Output arity in `[1, 3]`.
/// @param b    Numerator polynomial coefficients.
/// @param a    Denominator polynomial coefficients.
/// @param tol  Optional pole-grouping tolerance argument.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Structured tuple `{r[, p[, k]]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> residue(const Value &b, const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; residue(b, a, tol, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Partial fraction expansion in the Z-domain (`[r, p, k] = residuez(b, a[, tol])`).
/// @param b     Numerator polynomial coefficients in ascending powers of `z^-1`.
/// @param a     Denominator polynomial coefficients in ascending powers of `z^-1`.
/// @param tol   Optional pole-grouping tolerance argument.
/// @param outs  Output slice (`[r]`, `[r, p]`, or `[r, p, k]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void residuez(const Value &b, const Value &a, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b    Numerator polynomial coefficients.
/// @param a    Denominator polynomial coefficients.
/// @param tol  Optional pole-grouping tolerance argument.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Column vector of residues `r`.
[[nodiscard]] inline Value residuez(const Value &b, const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr) {
    Value out; residuez(b, a, tol, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref residuez returning `[r]`, `[r, p]`, or `[r, p, k]`.
/// @tparam N   Output arity in `[1, 3]`.
/// @param b    Numerator polynomial coefficients.
/// @param a    Denominator polynomial coefficients.
/// @param tol  Optional pole-grouping tolerance argument.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Structured tuple `{r[, p[, k]]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> residuez(const Value &b, const Value &a, const Value &tol = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; residuez(b, a, tol, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Transfer function to zero-pole-gain conversion (`[z, p, k] = tf2zp(b, a)`).
/// @param b     Numerator polynomial coefficients.
/// @param a     Denominator polynomial coefficients.
/// @param outs  Output slice (`[z]`, `[z, p]`, or `[z, p, k]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void tf2zp(const Value &b, const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param b   Numerator polynomial coefficients.
/// @param a   Denominator polynomial coefficients.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Column vector of zeros `z`.
[[nodiscard]] inline Value tf2zp(const Value &b, const Value &a, keel::Allocator *mr = nullptr) {
    Value out; tf2zp(b, a, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref tf2zp returning `[z]`, `[z, p]`, or `[z, p, k]`.
/// @tparam N  Output arity in `[1, 3]`.
/// @param b   Numerator polynomial coefficients.
/// @param a   Denominator polynomial coefficients.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `{z[, p[, k]]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> tf2zp(const Value &b, const Value &a, keel::Allocator *mr = nullptr) {
    Value buf[N]; tf2zp(b, a, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Zero-pole-gain to transfer function conversion (`[b, a] = zp2tf(z, p, k)`).
/// @param z     Zeros vector.
/// @param p     Poles vector.
/// @param k     Scalar gain factor.
/// @param outs  Output slice (`[b]` or `[b, a]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void zp2tf(const Value &z, const Value &p, const Value &k, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param z   Zeros vector.
/// @param p   Poles vector.
/// @param k   Scalar gain factor.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Numerator polynomial row vector `b`.
[[nodiscard]] inline Value zp2tf(const Value &z, const Value &p, const Value &k, keel::Allocator *mr = nullptr) {
    Value out; zp2tf(z, p, k, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref zp2tf returning `[b]` or `[b, a]`.
/// @tparam N  Output arity in `[1, 2]`.
/// @param z   Zeros vector.
/// @param p   Poles vector.
/// @param k   Scalar gain factor.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `{b[, a]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> zp2tf(const Value &z, const Value &p, const Value &k, keel::Allocator *mr = nullptr) {
    Value buf[N]; zp2tf(z, p, k, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Pade approximation of continuous time delay (`[num, den] = padecoef(T, N)`).
/// @param T     Time delay scalar.
/// @param N     Non-negative integer approximation order.
/// @param outs  Output slice (`[num]` or `[num, den]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void padecoef(const Value &T, const Value &N, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param T   Time delay scalar.
/// @param N   Non-negative integer approximation order.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Numerator polynomial row vector `num`.
[[nodiscard]] inline Value padecoef(const Value &T, const Value &N, keel::Allocator *mr = nullptr) {
    Value out; padecoef(T, N, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref padecoef returning `[num]` or `[num, den]`.
/// @tparam M  Output arity in `[1, 2]`.
/// @param T   Time delay scalar.
/// @param N   Non-negative integer approximation order.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `{num[, den]}`.
template <keel::usize M> requires (M >= 1u && M <= 2u)
[[nodiscard]] inline ValueOut<M> padecoef(const Value &T, const Value &N, keel::Allocator *mr = nullptr) {
    Value buf[M]; padecoef(T, N, keel::MutArrayRef<Value>(buf, M), mr); return moveValueOut<M>(buf);
}

/// @brief Convert lattice/ladder filter coefficients to transfer function (`[num, den] = latc2tf(k[, opt])`).
/// @param k     Lattice reflection coefficient vector.
/// @param opt   Optional mode text (`'fir'`, `'iir'`, `'allpole'`, `'allpass'`, `'min'`, `'max'`) or ladder vector `v`.
/// @param outs  Output slice (`[num]` or `[num, den]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void latc2tf(const Value &k, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param k    Lattice reflection coefficient vector.
/// @param opt  Optional filter mode string or ladder vector.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Numerator polynomial row vector `num`.
[[nodiscard]] inline Value latc2tf(const Value &k, const Value &opt = Value(), keel::Allocator *mr = nullptr) {
    Value out; latc2tf(k, opt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref latc2tf returning `[num]` or `[num, den]`.
/// @tparam N   Output arity in `[1, 2]`.
/// @param k    Lattice reflection coefficient vector.
/// @param opt  Optional filter mode string or ladder vector.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Structured tuple `{num[, den]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> latc2tf(const Value &k, const Value &opt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; latc2tf(k, opt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Interpolation & Piecewise Polynomials ────────────────────────────────────

/// @brief 1-D table lookup and data interpolation (`interp1([x, ]v, xq[, method[, extrap]])`).
/// @param xOrV  Sample grid vector `x` (or sample values `v` in omitted-x form).
/// @param vOrXq Sample values `v` (or query points `xq` in omitted-x form).
/// @param opts  Optional tail arguments (`xq[, method[, extrap]]` or `method[, extrap]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Interpolated values at query points.
[[nodiscard]] NUMKIT_MATH_API Value interp1(const Value &xOrV, const Value &vOrXq, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 2-D gridded data interpolation (`interp2([X, Y, ]V, Xq, Yq[, method])`).
/// @param a0    Grid `X` (6-arg/5-arg form) or sample matrix `V` (3-arg/4-arg form).
/// @param a1    Grid `Y` or query array `Xq`.
/// @param a2    Sample matrix `V` or query array `Yq`.
/// @param opts  Optional tail arguments (`[method]` or `[Xq, Yq[, method]]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Interpolated 2-D array.
[[nodiscard]] NUMKIT_MATH_API Value interp2(const Value &a0, const Value &a1, const Value &a2, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief 3-D gridded data interpolation (`interp3([X, Y, Z, ]V, Xq, Yq, Zq[, method])`).
/// @param a0    Grid `X` or 3-D sample volume `V`.
/// @param a1    Grid `Y` or query array `Xq`.
/// @param a2    Grid `Z` or query array `Yq`.
/// @param a3    Sample volume `V` or query array `Zq`.
/// @param opts  Optional tail arguments (`[method]` or `[Xq, Yq, Zq[, method]]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Interpolated 3-D array.
[[nodiscard]] NUMKIT_MATH_API Value interp3(const Value &a0, const Value &a1, const Value &a2, const Value &a3, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief N-D gridded data interpolation (`interpn([X1..XN, ]V, Xq1..XqN[, method])`).
/// @param a0    First grid coordinate array `X1` or N-D sample array `V`.
/// @param opts  Remaining grids, value array, query coordinates, and optional method string.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Interpolated N-D array.
[[nodiscard]] NUMKIT_MATH_API Value interpn(const Value &a0, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Shape-preserving piecewise cubic Hermite interpolation (`pchip(x, y[, xq])`).
/// @param x   Strictly increasing sample coordinates.
/// @param y   Sample values matching `length(x)`.
/// @param xq  Optional query points (omitted returns a piecewise polynomial struct).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Interpolated values or piecewise polynomial struct.
[[nodiscard]] NUMKIT_MATH_API Value pchip(const Value &x, const Value &y, const Value &xq = Value(), keel::Allocator *mr = nullptr);

/// @brief Modified Akima piecewise cubic Hermite interpolation (`makima(x, y[, xq])`).
/// @param x   Strictly increasing sample coordinates.
/// @param y   Sample values matching `length(x)`.
/// @param xq  Optional query points (omitted returns a piecewise polynomial struct).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Interpolated values or piecewise polynomial struct.
[[nodiscard]] NUMKIT_MATH_API Value makima(const Value &x, const Value &y, const Value &xq = Value(), keel::Allocator *mr = nullptr);

/// @brief Not-a-knot cubic spline interpolation (`spline(x, y[, xq])`).
/// @param x   Strictly increasing sample coordinates.
/// @param y   Sample values matching `length(x)`.
/// @param xq  Optional query points (omitted returns a piecewise polynomial struct).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Interpolated values or piecewise polynomial struct.
[[nodiscard]] NUMKIT_MATH_API Value spline(const Value &x, const Value &y, const Value &xq = Value(), keel::Allocator *mr = nullptr);

/// @brief Construct a piecewise polynomial structure (`mkpp(breaks, coefs[, d])`).
/// @param breaks  Vector of break points (`length >= 2`).
/// @param coefs   Matrix of local polynomial coefficients.
/// @param dim     Optional target value dimension (`1` by default).
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Piecewise polynomial structure (`pp`).
[[nodiscard]] NUMKIT_MATH_API Value mkpp(const Value &breaks, const Value &coefs, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Extract piecewise polynomial components (`[breaks, coefs, l, k, d] = unmkpp(pp)`).
/// @param pp    Piecewise polynomial structure.
/// @param outs  Output slice receiving up to 5 components `{breaks, coefs, pieces, order, dim}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void unmkpp(const Value &pp, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param pp  Piecewise polynomial structure.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Breaks vector from \p pp.
[[nodiscard]] inline Value unmkpp(const Value &pp, keel::Allocator *mr = nullptr) {
    Value out; unmkpp(pp, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref unmkpp returning up to 5 components `[breaks, coefs, l, k, d]`.
/// @tparam N  Output arity in `[1, 5]`.
/// @param pp  Piecewise polynomial structure.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `{breaks[, coefs[, l[, k[, d]]]]}`.
template <keel::usize N> requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> unmkpp(const Value &pp, keel::Allocator *mr = nullptr) {
    Value buf[N]; unmkpp(pp, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Evaluate a piecewise polynomial structure at query points (`ppval(pp, xq)`).
/// @param pp  Piecewise polynomial structure.
/// @param xq  Query points array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Evaluated values matching the shape of \p xq.
[[nodiscard]] NUMKIT_MATH_API Value ppval(const Value &pp, const Value &xq, keel::Allocator *mr = nullptr);

/// @brief 2-D scattered data interpolation (`[xq, yq, vq] = griddata(x, y, v, xq, yq[, method[, options]])`).
/// @param x     Scattered sample x-coordinates.
/// @param y     Scattered sample y-coordinates.
/// @param v     Scattered sample values.
/// @param xq    Query x-coordinates or grid vector.
/// @param yq    Query y-coordinates or grid vector.
/// @param opts  Optional tail arguments (`[method[, options]]`).
/// @param outs  Output slice (`[vq]` or `[xq, yq, vq]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void griddata(const Value &x, const Value &y, const Value &v, const Value &xq, const Value &yq, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x     Scattered sample x-coordinates.
/// @param y     Scattered sample y-coordinates.
/// @param v     Scattered sample values.
/// @param xq    Query x-coordinates or grid vector.
/// @param yq    Query y-coordinates or grid vector.
/// @param opts  Optional tail arguments (`[method[, options]]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Interpolated surface values `vq`.
[[nodiscard]] inline Value griddata(const Value &x, const Value &y, const Value &v, const Value &xq, const Value &yq, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; griddata(x, y, v, xq, yq, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref griddata returning `[vq]` or `[xq, yq, vq]`.
/// @tparam N    Output arity (`1` or `3`).
/// @param x     Scattered sample x-coordinates.
/// @param y     Scattered sample y-coordinates.
/// @param v     Scattered sample values.
/// @param xq    Query x-coordinates or grid vector.
/// @param yq    Query y-coordinates or grid vector.
/// @param opts  Optional tail arguments (`[method[, options]]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `{vq}` or `{xq, yq, vq}`.
template <keel::usize N> requires (N == 1u || N == 3u)
[[nodiscard]] inline ValueOut<N> griddata(const Value &x, const Value &y, const Value &v, const Value &xq, const Value &yq, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; griddata(x, y, v, xq, yq, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief N-D scattered data interpolation (`griddatan(X, v, xi[, method[, options]])`).
/// @param X        `M x N` matrix of scattered sample coordinates.
/// @param v        `M x 1` vector of sample values.
/// @param xi       `P x N` matrix of query point coordinates.
/// @param method   Optional interpolation method (`'linear'` or `'nearest'`).
/// @param options  Optional triangulation options (accepted for compatibility).
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         `P x 1` column vector of interpolated values.
[[nodiscard]] NUMKIT_MATH_API Value griddatan(const Value &X, const Value &v, const Value &xi, const Value &method = Value(), const Value &options = Value(), keel::Allocator *mr = nullptr);

// ── Numerical Integration, Differentiation & Geometry ─────────────────────────

/// @brief Trapezoidal numerical integration (`trapz(Y)`, `trapz(Y, dim)`, `trapz(X, Y[, dim])`).
/// @param y       Input array `Y` (1-arg or `(Y, dim)`) or coordinate vector `X` (when `Y` follows).
/// @param xOrDim  Scalar dimension `dim` (2-arg `(Y, dim)`) or integrand array `Y` (when `X` is first).
/// @param dim     Optional explicit 1-based dimension along which to integrate.
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Trapezoidal integral array or scalar.
[[nodiscard]] NUMKIT_MATH_API Value trapz(const Value &y,
                                          const Value &xOrDim = Value(),
                                          const Value &dim = Value(),
                                          keel::Allocator *mr = nullptr);

/// @brief Cumulative trapezoidal numerical integration (`cumtrapz(Y)`, `cumtrapz(Y, dim)`, `cumtrapz(X, Y[, dim])`).
/// @param y       Input array `Y` or coordinate vector/array `X` (when `Y` follows).
/// @param xOrDim  Scalar dimension `dim` (2-arg `(Y, dim)`) or integrand array `Y` (when `X` is first).
/// @param dim     Optional explicit 1-based dimension along which to integrate.
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Cumulative trapezoidal integral array matching `Y` shape.
[[nodiscard]] NUMKIT_MATH_API Value cumtrapz(const Value &y,
                                             const Value &xOrDim = Value(),
                                             const Value &dim = Value(),
                                             keel::Allocator *mr = nullptr);

/// @brief Gauss-Kronrod 15-point abscissae and weights (`[xk, wk, wg] = __gk15_nodes()`).
/// @param unused  Reserved unset placeholder (`Value()`).
/// @param outs    Output slice receiving `[xk]`, `[xk, wk]`, or `[xk, wk, wg]`.
/// @param mr      Memory resource for output allocation (`nullptr` for default).
NUMKIT_MATH_API void gk15Nodes(const Value &unused,
                               keel::MutArrayRef<Value> outs,
                               keel::Allocator *mr = nullptr);

/// @overload
/// @param unused  Reserved unset placeholder (`Value()`).
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Row vector `xk` of 15 Gauss-Kronrod abscissae on `[-1, 1]`.
[[nodiscard]] NUMKIT_MATH_API Value gk15Nodes(const Value &unused = Value(),
                                              keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N      Output arity in `[1, 3]`.
/// @param unused  Reserved unset placeholder (`Value()`).
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Structured-binding tuple of `N` node/weight row vectors.
template <keel::usize N>
requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> gk15Nodes(const Value &unused = Value(),
                                           keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    gk15Nodes(unused, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @brief Adaptive 1-D Gauss-Kronrod quadrature (C++ callback, `[q, errbnd] = quadgk(...)`).
/// @param fn      Integrand callback taking scalar/vector `x` and writing `outs[0]`.
/// @param a       Finite lower integration limit.
/// @param b       Finite upper integration limit.
/// @param absTol  Positive absolute error tolerance.
/// @param outs    Output slice receiving `[q]` or `[q, errbnd]`.
/// @param mr      Memory resource for output allocation (`nullptr` for default).
NUMKIT_MATH_API void quadgk(FnHandle fn,
                            keel::f64 a,
                            keel::f64 b,
                            keel::f64 absTol,
                            keel::MutArrayRef<Value> outs,
                            keel::Allocator *mr = nullptr);

/// @brief Adaptive 1-D Gauss-Kronrod quadrature (plugin handle dispatch, `[q, errbnd] = quadgk(...)`).
/// @param fn    Callable runtime function handle evaluated through \p ctx.
/// @param a     Finite lower integration limit.
/// @param b     Finite upper integration limit.
/// @param opts  Optional Name-Value pairs (`'AbsTol'`, `'RelTol'`).
/// @param ctx   Active plugin context used to evaluate \p fn.
/// @param outs  Output slice receiving `[q]` or `[q, errbnd]`.
/// @param mr    Memory resource for output allocation (`nullptr` for context/default).
NUMKIT_MATH_API void quadgk(const Value &fn,
                            const Value &a,
                            const Value &b,
                            keel::ArrayRef<Value> opts,
                            PluginContext *ctx,
                            keel::MutArrayRef<Value> outs,
                            keel::Allocator *mr = nullptr);

/// @overload
/// @param fn      Integrand callback taking `x`.
/// @param a       Finite lower integration limit.
/// @param b       Finite upper integration limit.
/// @param absTol  Positive absolute error tolerance (default `1e-10`).
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Integral value `q`.
[[nodiscard]] NUMKIT_MATH_API Value quadgk(FnHandle fn,
                                           keel::f64 a,
                                           keel::f64 b,
                                           keel::f64 absTol = 1e-10,
                                           keel::Allocator *mr = nullptr);

/// @overload
/// @param fn    Callable runtime function handle evaluated through \p ctx.
/// @param a     Finite lower integration limit.
/// @param b     Finite upper integration limit.
/// @param opts  Optional Name-Value pairs (`'AbsTol'`, `'RelTol'`).
/// @param ctx   Active plugin context used to evaluate \p fn.
/// @param mr    Memory resource for output allocation (`nullptr` for context/default).
/// @return      Integral value `q`.
[[nodiscard]] NUMKIT_MATH_API Value quadgk(const Value &fn,
                                           const Value &a,
                                           const Value &b,
                                           keel::ArrayRef<Value> opts = {},
                                           PluginContext *ctx = nullptr,
                                           keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N      Output arity in `[1, 2]`.
/// @param fn      Integrand callback taking `x`.
/// @param a       Finite lower integration limit.
/// @param b       Finite upper integration limit.
/// @param absTol  Positive absolute error tolerance (default `1e-10`).
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Structured-binding tuple `[q]` or `[q, errbnd]`.
template <keel::usize N>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> quadgk(FnHandle fn,
                                        keel::f64 a,
                                        keel::f64 b,
                                        keel::f64 absTol = 1e-10,
                                        keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    quadgk(fn, a, b, absTol, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @overload
/// @tparam N    Output arity in `[1, 2]`.
/// @param fn    Callable runtime function handle evaluated through \p ctx.
/// @param a     Finite lower integration limit.
/// @param b     Finite upper integration limit.
/// @param opts  Optional Name-Value pairs (`'AbsTol'`, `'RelTol'`).
/// @param ctx   Active plugin context used to evaluate \p fn.
/// @param mr    Memory resource for output allocation (`nullptr` for context/default).
/// @return      Structured-binding tuple `[q]` or `[q, errbnd]`.
template <keel::usize N>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> quadgk(const Value &fn,
                                        const Value &a,
                                        const Value &b,
                                        keel::ArrayRef<Value> opts = {},
                                        PluginContext *ctx = nullptr,
                                        keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    quadgk(fn, a, b, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @brief Adaptive 2-D quadrature over `[a, b] x [c, d]` (C++ callback, `[q, errbnd] = quad2d(...)`).
/// @param fn      Integrand callback taking `(x, y)` and writing `outs[0]`.
/// @param a       Finite lower limit in `x`.
/// @param b       Finite upper limit in `x`.
/// @param c       Finite lower limit in `y`.
/// @param d       Finite upper limit in `y`.
/// @param absTol  Positive absolute error tolerance.
/// @param outs    Output slice receiving `[q]` or `[q, errbnd]`.
/// @param mr      Memory resource for output allocation (`nullptr` for default).
NUMKIT_MATH_API void quad2d(FnHandle fn,
                            keel::f64 a,
                            keel::f64 b,
                            keel::f64 c,
                            keel::f64 d,
                            keel::f64 absTol,
                            keel::MutArrayRef<Value> outs,
                            keel::Allocator *mr = nullptr);

/// @brief Adaptive 2-D quadrature over `[a, b] x [c(x), d(x)]` (plugin handle dispatch, `[q, errbnd] = quad2d(...)`).
/// @param fn    Callable runtime function handle `f(x, y)` evaluated through \p ctx.
/// @param a     Finite lower limit in `x`.
/// @param b     Finite upper limit in `x`.
/// @param c     Lower limit in `y` (finite scalar or handle `c(x)`).
/// @param d     Upper limit in `y` (finite scalar or handle `d(x)`).
/// @param opts  Optional Name-Value pairs (`'AbsTol'`, `'RelTol'`, `'Method'`).
/// @param ctx   Active plugin context used to evaluate \p fn.
/// @param outs  Output slice receiving `[q]` or `[q, errbnd]`.
/// @param mr    Memory resource for output allocation (`nullptr` for context/default).
NUMKIT_MATH_API void quad2d(const Value &fn,
                            const Value &a,
                            const Value &b,
                            const Value &c,
                            const Value &d,
                            keel::ArrayRef<Value> opts,
                            PluginContext *ctx,
                            keel::MutArrayRef<Value> outs,
                            keel::Allocator *mr = nullptr);

/// @overload
/// @param fn      Integrand callback taking `(x, y)`.
/// @param a       Finite lower limit in `x`.
/// @param b       Finite upper limit in `x`.
/// @param c       Finite lower limit in `y`.
/// @param d       Finite upper limit in `y`.
/// @param absTol  Positive absolute error tolerance (default `1e-10`).
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Double integral value `q`.
[[nodiscard]] NUMKIT_MATH_API Value quad2d(FnHandle fn,
                                           keel::f64 a,
                                           keel::f64 b,
                                           keel::f64 c,
                                           keel::f64 d,
                                           keel::f64 absTol = 1e-10,
                                           keel::Allocator *mr = nullptr);

/// @overload
/// @param fn    Callable runtime function handle `f(x, y)` evaluated through \p ctx.
/// @param a     Finite lower limit in `x`.
/// @param b     Finite upper limit in `x`.
/// @param c     Lower limit in `y` (finite scalar or handle `c(x)`).
/// @param d     Upper limit in `y` (finite scalar or handle `d(x)`).
/// @param opts  Optional Name-Value pairs (`'AbsTol'`, `'RelTol'`, `'Method'`).
/// @param ctx   Active plugin context used to evaluate \p fn.
/// @param mr    Memory resource for output allocation (`nullptr` for context/default).
/// @return      Double integral value `q`.
[[nodiscard]] NUMKIT_MATH_API Value quad2d(const Value &fn,
                                           const Value &a,
                                           const Value &b,
                                           const Value &c,
                                           const Value &d,
                                           keel::ArrayRef<Value> opts = {},
                                           PluginContext *ctx = nullptr,
                                           keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N      Output arity in `[1, 2]`.
/// @param fn      Integrand callback taking `(x, y)`.
/// @param a       Finite lower limit in `x`.
/// @param b       Finite upper limit in `x`.
/// @param c       Finite lower limit in `y`.
/// @param d       Finite upper limit in `y`.
/// @param absTol  Positive absolute error tolerance (default `1e-10`).
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Structured-binding tuple `[q]` or `[q, errbnd]`.
template <keel::usize N>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> quad2d(FnHandle fn,
                                        keel::f64 a,
                                        keel::f64 b,
                                        keel::f64 c,
                                        keel::f64 d,
                                        keel::f64 absTol = 1e-10,
                                        keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    quad2d(fn, a, b, c, d, absTol, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @overload
/// @tparam N    Output arity in `[1, 2]`.
/// @param fn    Callable runtime function handle `f(x, y)` evaluated through \p ctx.
/// @param a     Finite lower limit in `x`.
/// @param b     Finite upper limit in `x`.
/// @param c     Lower limit in `y` (finite scalar or handle `c(x)`).
/// @param d     Upper limit in `y` (finite scalar or handle `d(x)`).
/// @param opts  Optional Name-Value pairs (`'AbsTol'`, `'RelTol'`, `'Method'`).
/// @param ctx   Active plugin context used to evaluate \p fn.
/// @param mr    Memory resource for output allocation (`nullptr` for context/default).
/// @return      Structured-binding tuple `[q]` or `[q, errbnd]`.
template <keel::usize N>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> quad2d(const Value &fn,
                                        const Value &a,
                                        const Value &b,
                                        const Value &c,
                                        const Value &d,
                                        keel::ArrayRef<Value> opts = {},
                                        PluginContext *ctx = nullptr,
                                        keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    quad2d(fn, a, b, c, d, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @brief Numerically evaluate 2-D integral (`integral2(fn, a, b, c, d)`, C++ callback).
/// @param fn      Integrand callback taking `(x, y)`.
/// @param a       Finite lower limit in `x`.
/// @param b       Finite upper limit in `x`.
/// @param c       Finite lower limit in `y`.
/// @param d       Finite upper limit in `y`.
/// @param absTol  Positive absolute error tolerance (default `1e-10`).
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Double integral scalar value.
[[nodiscard]] NUMKIT_MATH_API Value integral2(FnHandle fn,
                                              keel::f64 a,
                                              keel::f64 b,
                                              keel::f64 c,
                                              keel::f64 d,
                                              keel::f64 absTol = 1e-10,
                                              keel::Allocator *mr = nullptr);

/// @brief Numerically evaluate 2-D integral (`integral2(fn, a, b, c, d, ...)`, plugin handle dispatch).
/// @param fn    Callable runtime function handle `f(x, y)` evaluated through \p ctx.
/// @param a     Finite lower limit in `x`.
/// @param b     Finite upper limit in `x`.
/// @param c     Lower limit in `y` (finite scalar or handle `c(x)`).
/// @param d     Upper limit in `y` (finite scalar or handle `d(x)`).
/// @param opts  Optional Name-Value pairs (`'AbsTol'`, `'RelTol'`, `'Method'`).
/// @param ctx   Active plugin context used to evaluate \p fn.
/// @param mr    Memory resource for output allocation (`nullptr` for context/default).
/// @return      Double integral scalar value.
[[nodiscard]] NUMKIT_MATH_API Value integral2(const Value &fn,
                                              const Value &a,
                                              const Value &b,
                                              const Value &c,
                                              const Value &d,
                                              keel::ArrayRef<Value> opts = {},
                                              PluginContext *ctx = nullptr,
                                              keel::Allocator *mr = nullptr);

/// @brief Numerically evaluate 3-D integral (`integral3(fn, a, b, c, d, e, f)`, C++ callback).
/// @param fn      Integrand callback taking `(x, y, z)`.
/// @param a       Finite lower limit in `x`.
/// @param b       Finite upper limit in `x`.
/// @param c       Finite lower limit in `y`.
/// @param d       Finite upper limit in `y`.
/// @param e       Finite lower limit in `z`.
/// @param f       Finite upper limit in `z`.
/// @param absTol  Positive absolute error tolerance (default `1e-10`).
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Triple integral scalar value.
[[nodiscard]] NUMKIT_MATH_API Value integral3(FnHandle fn,
                                              keel::f64 a,
                                              keel::f64 b,
                                              keel::f64 c,
                                              keel::f64 d,
                                              keel::f64 e,
                                              keel::f64 f,
                                              keel::f64 absTol = 1e-10,
                                              keel::Allocator *mr = nullptr);

/// @brief Numerically evaluate 3-D integral (`integral3(fn, a, b, c, d, e, f, ...)`, plugin handle dispatch).
/// @param fn    Callable runtime function handle `f(x, y, z)` evaluated through \p ctx.
/// @param a     Finite lower limit in `x`.
/// @param b     Finite upper limit in `x`.
/// @param c     Finite lower limit in `y`.
/// @param d     Finite upper limit in `y`.
/// @param e     Finite lower limit in `z`.
/// @param f     Finite upper limit in `z`.
/// @param opts  Optional Name-Value pairs (`'AbsTol'`, `'RelTol'`, `'Method'`).
/// @param ctx   Active plugin context used to evaluate \p fn.
/// @param mr    Memory resource for output allocation (`nullptr` for context/default).
/// @return      Triple integral scalar value.
[[nodiscard]] NUMKIT_MATH_API Value integral3(const Value &fn,
                                              const Value &a,
                                              const Value &b,
                                              const Value &c,
                                              const Value &d,
                                              const Value &e,
                                              const Value &f,
                                              keel::ArrayRef<Value> opts = {},
                                              PluginContext *ctx = nullptr,
                                              keel::Allocator *mr = nullptr);

/// @brief Numerical gradient across 1 to N dimensions (`[FX, FY, ...] = gradient(F, h1, h2, ...)`).
/// @param f     Input numeric or logical array.
/// @param opts  Optional scalar spacings or coordinate vectors per dimension.
/// @param outs  Output array receiving partial derivative tensors per requested output.
/// @param mr    Memory resource for output allocation (`nullptr` for default).
NUMKIT_MATH_API void gradient(const Value &f,
                              keel::ArrayRef<Value> opts,
                              keel::MutArrayRef<Value> outs,
                              keel::Allocator *mr = nullptr);

/// @overload
/// @param f     Input numeric or logical array.
/// @param opts  Optional scalar spacings or coordinate vectors per dimension.
/// @param mr    Memory resource for output allocation (`nullptr` for default).
/// @return      Primary gradient array `FX` (along x/columns for 2-D+, or along vector for 1-D).
[[nodiscard]] NUMKIT_MATH_API Value gradient(const Value &f,
                                             keel::ArrayRef<Value> opts = {},
                                             keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N    Number of requested output dimensions (`>= 1`).
/// @param f     Input numeric or logical array.
/// @param opts  Optional scalar spacings or coordinate vectors per dimension.
/// @param mr    Memory resource for output allocation (`nullptr` for default).
/// @return      Structured-binding tuple `[FX, FY, ...]`.
template <keel::usize N>
requires (N >= 1u)
[[nodiscard]] inline ValueOut<N> gradient(const Value &f,
                                          keel::ArrayRef<Value> opts = {},
                                          keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    gradient(f, opts, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @brief Discrete Laplacian (`del2(U[, h])` or `del2(U, hx, hy)`).
/// @param u   Real numeric or logical 1-D vector or 2-D matrix.
/// @param hx  Optional uniform spacing or x-spacing scalar (default `1.0`).
/// @param hy  Optional y-spacing scalar (defaults to \p hx).
/// @param mr  Memory resource for output allocation (`nullptr` for default).
/// @return    Discrete Laplacian array matching \p u shape.
[[nodiscard]] NUMKIT_MATH_API Value del2(const Value &u,
                                         const Value &hx = Value(),
                                         const Value &hy = Value(),
                                         keel::Allocator *mr = nullptr);

/// @brief Points inside or on edge of polygonal region (`[in, on] = inpolygon(xq, yq, xv, yv)`).
/// @param xq    Query point x-coordinates.
/// @param yq    Query point y-coordinates.
/// @param xv    Polygon vertex x-coordinates (NaN separates sub-loops).
/// @param yv    Polygon vertex y-coordinates (NaN separates sub-loops).
/// @param outs  Output slice receiving `[in]` or `[in, on]` logical arrays.
/// @param mr    Memory resource for output allocation (`nullptr` for default).
NUMKIT_MATH_API void inpolygon(const Value &xq,
                               const Value &yq,
                               const Value &xv,
                               const Value &yv,
                               keel::MutArrayRef<Value> outs,
                               keel::Allocator *mr = nullptr);

/// @overload
/// @param xq  Query point x-coordinates.
/// @param yq  Query point y-coordinates.
/// @param xv  Polygon vertex x-coordinates.
/// @param yv  Polygon vertex y-coordinates.
/// @param mr  Memory resource for output allocation (`nullptr` for default).
/// @return    Logical array `in` indicating points inside or on boundary.
[[nodiscard]] NUMKIT_MATH_API Value inpolygon(const Value &xq,
                                              const Value &yq,
                                              const Value &xv,
                                              const Value &yv,
                                              keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N  Output arity in `[1, 2]`.
/// @param xq  Query point x-coordinates.
/// @param yq  Query point y-coordinates.
/// @param xv  Polygon vertex x-coordinates.
/// @param yv  Polygon vertex y-coordinates.
/// @param mr  Memory resource for output allocation (`nullptr` for default).
/// @return    Structured-binding tuple `[in]` or `[in, on]`.
template <keel::usize N>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> inpolygon(const Value &xq,
                                           const Value &yq,
                                           const Value &xv,
                                           const Value &yv,
                                           keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    inpolygon(xq, yq, xv, yv, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @brief 2-D convex hull indices and enclosed area (`[K, v] = convhull(x, y)` or `convhull(P)`).
/// @param x     Point x-coordinates or `N x 2` coordinate matrix `P`.
/// @param y     Optional point y-coordinates (`Value()` when `P` is passed).
/// @param opts  Optional Name-Value pairs (`'Simplify'`).
/// @param outs  Output slice receiving `[K]` or `[K, v]`.
/// @param mr    Memory resource for output allocation (`nullptr` for default).
NUMKIT_MATH_API void convhull(const Value &x,
                              const Value &y,
                              keel::ArrayRef<Value> opts,
                              keel::MutArrayRef<Value> outs,
                              keel::Allocator *mr = nullptr);

/// @overload
/// @param x     Point x-coordinates or `N x 2` coordinate matrix `P`.
/// @param y     Optional point y-coordinates.
/// @param opts  Optional Name-Value pairs (`'Simplify'`).
/// @param mr    Memory resource for output allocation (`nullptr` for default).
/// @return      Column vector `K` of 1-based closed convex hull vertex indices.
[[nodiscard]] NUMKIT_MATH_API Value convhull(const Value &x,
                                             const Value &y = Value(),
                                             keel::ArrayRef<Value> opts = {},
                                             keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N    Output arity in `[1, 2]`.
/// @param x     Point x-coordinates or `N x 2` coordinate matrix `P`.
/// @param y     Optional point y-coordinates.
/// @param opts  Optional Name-Value pairs (`'Simplify'`).
/// @param mr    Memory resource for output allocation (`nullptr` for default).
/// @return      Structured-binding tuple `[K]` or `[K, v]`.
template <keel::usize N>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> convhull(const Value &x,
                                          const Value &y = Value(),
                                          keel::ArrayRef<Value> opts = {},
                                          keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    convhull(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @brief Area of 2-D polygon(s) (`polyarea(x, y[, dim])`).
/// @param x    Polygon vertex x-coordinates.
/// @param y    Polygon vertex y-coordinates.
/// @param dim  Optional operating dimension for matrix/N-D inputs.
/// @param mr   Memory resource for output allocation (`nullptr` for default).
/// @return     Unsigned polygon area scalar or reduced array.
[[nodiscard]] NUMKIT_MATH_API Value polyarea(const Value &x,
                                             const Value &y,
                                             const Value &dim = Value(),
                                             keel::Allocator *mr = nullptr);

/// @brief Boundary / alpha-shape polygon of 2-D points (`[k, v] = boundary(x, y[, s])` or `boundary(P[, s])`).
/// @param x       Point x-coordinates or `N x 2` matrix `P`.
/// @param y       Optional point y-coordinates (or scalar shrink factor when `P` is passed).
/// @param shrink  Optional shrink factor in `[0, 1]` (default `0.5`).
/// @param outs    Output slice receiving `[k]` or `[k, v]`.
/// @param mr      Memory resource for output allocation (`nullptr` for default).
NUMKIT_MATH_API void boundary(const Value &x,
                              const Value &y,
                              const Value &shrink,
                              keel::MutArrayRef<Value> outs,
                              keel::Allocator *mr = nullptr);

/// @overload
/// @param x       Point x-coordinates or `N x 2` matrix `P`.
/// @param y       Optional point y-coordinates (or scalar shrink factor when `P` is passed).
/// @param shrink  Optional shrink factor in `[0, 1]` (default `0.5`).
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Column vector `k` of 1-based closed boundary vertex indices.
[[nodiscard]] NUMKIT_MATH_API Value boundary(const Value &x,
                                             const Value &y = Value(),
                                             const Value &shrink = Value(),
                                             keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N      Output arity in `[1, 2]`.
/// @param x       Point x-coordinates or `N x 2` matrix `P`.
/// @param y       Optional point y-coordinates (or scalar shrink factor when `P` is passed).
/// @param shrink  Optional shrink factor in `[0, 1]` (default `0.5`).
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Structured-binding tuple `[k]` or `[k, v]`.
template <keel::usize N>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> boundary(const Value &x,
                                          const Value &y = Value(),
                                          const Value &shrink = Value(),
                                          keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    boundary(x, y, shrink, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @brief 2-D Delaunay triangulation (`delaunay(x, y)` or `delaunay(P)`).
/// @param x   Point x-coordinates or `N x 2` matrix `P`.
/// @param y   Optional point y-coordinates (`Value()` when `P` is passed).
/// @param mr  Memory resource for output allocation (`nullptr` for default).
/// @return    `M x 3` matrix of 1-based triangle vertex indices.
[[nodiscard]] NUMKIT_MATH_API Value delaunay(const Value &x,
                                             const Value &y = Value(),
                                             keel::Allocator *mr = nullptr);

/// @brief N-D nearest-point search (`[k, d] = dsearchn(P, [T, ]PQ[, outval])`).
/// @param p     Reference point matrix `P` (`M x D`).
/// @param a1    Query matrix `PQ` or triangulation connectivity `T`.
/// @param a2    Optional scalar `outval` (with `(P, PQ, outval)`) or `PQ` (with `(P, T, PQ)`).
/// @param a3    Optional scalar `outval` (with `(P, T, PQ, outval)`).
/// @param outs  Output slice receiving `[k]` or `[k, d]`.
/// @param mr    Memory resource for output allocation (`nullptr` for default).
NUMKIT_MATH_API void dsearchn(const Value &p,
                              const Value &a1,
                              const Value &a2,
                              const Value &a3,
                              keel::MutArrayRef<Value> outs,
                              keel::Allocator *mr = nullptr);

/// @overload
/// @param p   Reference point matrix `P` (`M x D`).
/// @param a1  Query matrix `PQ` or triangulation connectivity `T`.
/// @param a2  Optional scalar `outval` or `PQ`.
/// @param a3  Optional scalar `outval`.
/// @param mr  Memory resource for output allocation (`nullptr` for default).
/// @return    Column vector `k` of 1-based nearest point indices.
[[nodiscard]] NUMKIT_MATH_API Value dsearchn(const Value &p,
                                             const Value &a1,
                                             const Value &a2 = Value(),
                                             const Value &a3 = Value(),
                                             keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N  Output arity in `[1, 2]`.
/// @param p   Reference point matrix `P` (`M x D`).
/// @param a1  Query matrix `PQ` or triangulation connectivity `T`.
/// @param a2  Optional scalar `outval` or `PQ`.
/// @param a3  Optional scalar `outval`.
/// @param mr  Memory resource for output allocation (`nullptr` for default).
/// @return    Structured-binding tuple `[k]` or `[k, d]`.
template <keel::usize N>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> dsearchn(const Value &p,
                                          const Value &a1,
                                          const Value &a2 = Value(),
                                          const Value &a3 = Value(),
                                          keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    dsearchn(p, a1, a2, a3, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @brief Linear sum assignment with unmatched penalty (`[M, uR, uC] = matchpairs(Cost, costUnmatched[, mode])`).
/// @param cost           2-D real cost/profit matrix.
/// @param costUnmatched  Scalar penalty for leaving a row or column unmatched.
/// @param mode           Optional optimization sense (`'min'` or `'max'`, default `'min'`).
/// @param outs           Output slice receiving `[M]`, `[M, uR]`, or `[M, uR, uC]`.
/// @param mr             Memory resource for output allocation (`nullptr` for default).
NUMKIT_MATH_API void matchpairs(const Value &cost,
                                const Value &costUnmatched,
                                const Value &mode,
                                keel::MutArrayRef<Value> outs,
                                keel::Allocator *mr = nullptr);

/// @overload
/// @param cost           2-D real cost/profit matrix.
/// @param costUnmatched  Scalar penalty for leaving a row or column unmatched.
/// @param mode           Optional optimization sense (`'min'` or `'max'`).
/// @param mr             Memory resource for output allocation (`nullptr` for default).
/// @return               `K x 2` matrix `M` of 1-based matched `[row, col]` pairs.
[[nodiscard]] NUMKIT_MATH_API Value matchpairs(const Value &cost,
                                               const Value &costUnmatched,
                                               const Value &mode = Value(),
                                               keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N             Output arity in `[1, 3]`.
/// @param cost           2-D real cost/profit matrix.
/// @param costUnmatched  Scalar penalty for leaving a row or column unmatched.
/// @param mode           Optional optimization sense (`'min'` or `'max'`).
/// @param mr             Memory resource for output allocation (`nullptr` for default).
/// @return               Structured-binding tuple `[M]`, `[M, uR]`, or `[M, uR, uC]`.
template <keel::usize N>
requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> matchpairs(const Value &cost,
                                            const Value &costUnmatched,
                                            const Value &mode = Value(),
                                            keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    matchpairs(cost, costUnmatched, mode, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @brief Rectangular Munkres minimum-cost assignment (`[assignment, cost] = assignmentoptimal(distMatrix)`).
/// @param distMatrix  2-D non-negative cost matrix (`+Inf` forbids an edge).
/// @param outs        Output slice receiving `[assignment]` or `[assignment, cost]`.
/// @param mr          Memory resource for output allocation (`nullptr` for default).
NUMKIT_MATH_API void assignmentoptimal(const Value &distMatrix,
                                       keel::MutArrayRef<Value> outs,
                                       keel::Allocator *mr = nullptr);

/// @overload
/// @param distMatrix  2-D non-negative cost matrix (`+Inf` forbids an edge).
/// @param mr          Memory resource for output allocation (`nullptr` for default).
/// @return            Column vector of 1-based assigned column indices (`0` if unassigned).
[[nodiscard]] NUMKIT_MATH_API Value assignmentoptimal(const Value &distMatrix,
                                                      keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N          Output arity in `[1, 2]`.
/// @param distMatrix  2-D non-negative cost matrix (`+Inf` forbids an edge).
/// @param mr          Memory resource for output allocation (`nullptr` for default).
/// @return            Structured-binding tuple `[assignment]` or `[assignment, cost]`.
template <keel::usize N>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> assignmentoptimal(const Value &distMatrix,
                                                   keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    assignmentoptimal(distMatrix, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

// ── Special Functions (28) ───────────────────────────────────────────────────

/// @brief Airy functions and derivatives (`[w, ierr] = airy([k,] z[, scale])`).
/// @param kOrZ   Derivative/kind index `0..3` when @p z is provided, or input array `z` for 1-arg form.
/// @param z      Input array `z` (unset in 1-arg form).
/// @param scale  Optional scaling flag `0` (unscaled, default) or `1` (exponentially scaled).
/// @param outs   Output slice (`[w]` or `[w, ierr]`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void airy(const Value &kOrZ, const Value &z, const Value &scale, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param kOrZ   Derivative/kind index `0..3` or input array `z`.
/// @param z      Optional input array `z`.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Primary Airy function result @ref Value.
[[nodiscard]] inline Value airy(const Value &kOrZ, const Value &z = Value(), const Value &scale = Value(), keel::Allocator *mr = nullptr)
{ Value out; airy(kOrZ, z, scale, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }
/// @brief Typed multi-output @ref airy returning `[w]` or `[w, ierr]`.
/// @tparam N     Output arity (`1..2`).
/// @param kOrZ   Derivative/kind index `0..3` or input array `z`.
/// @param z      Optional input array `z`.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> airy(const Value &kOrZ, const Value &z = Value(), const Value &scale = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; airy(kOrZ, z, scale, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Hankel function of the third kind (`[w, ierr] = besselh(nu, [k,] z[, scale])`).
/// @param nu     Order of the Hankel function.
/// @param kOrZ   Hankel kind (`1` or `2`) when @p z is provided, or input `z` when 2-arg form.
/// @param z      Input argument `z` (unset in 2-arg form).
/// @param scale  Optional scaling flag `0` or `1`.
/// @param outs   Output slice (`[w]` or `[w, ierr]`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void besselh(const Value &nu, const Value &kOrZ, const Value &z, const Value &scale, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param nu     Order of the Hankel function.
/// @param kOrZ   Hankel kind (`1` or `2`) or input `z`.
/// @param z      Optional input argument `z`.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Complex Hankel function values.
[[nodiscard]] inline Value besselh(const Value &nu, const Value &kOrZ, const Value &z = Value(), const Value &scale = Value(), keel::Allocator *mr = nullptr)
{ Value out; besselh(nu, kOrZ, z, scale, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }
/// @brief Typed multi-output @ref besselh returning `[w]` or `[w, ierr]`.
/// @tparam N     Output arity (`1..2`).
/// @param nu     Order of the Hankel function.
/// @param kOrZ   Hankel kind (`1` or `2`) or input `z`.
/// @param z      Optional input argument `z`.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> besselh(const Value &nu, const Value &kOrZ, const Value &z = Value(), const Value &scale = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; besselh(nu, kOrZ, z, scale, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Modified Bessel function of the first kind (`[w, ierr] = besseli(nu, z[, scale])`).
/// @param nu     Order of the modified Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1` (scales by `exp(-|Re(z)|)`).
/// @param outs   Output slice (`[w]` or `[w, ierr]`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void besseli(const Value &nu, const Value &z, const Value &scale, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param nu     Order of the modified Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Modified Bessel function values `I_nu(z)`.
[[nodiscard]] inline Value besseli(const Value &nu, const Value &z, const Value &scale = Value(), keel::Allocator *mr = nullptr)
{ Value out; besseli(nu, z, scale, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }
/// @brief Typed multi-output @ref besseli returning `[w]` or `[w, ierr]`.
/// @tparam N     Output arity (`1..2`).
/// @param nu     Order of the modified Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> besseli(const Value &nu, const Value &z, const Value &scale = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; besseli(nu, z, scale, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Bessel function of the first kind (`[w, ierr] = besselj(nu, z[, scale])`).
/// @param nu     Order of the Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param outs   Output slice (`[w]` or `[w, ierr]`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void besselj(const Value &nu, const Value &z, const Value &scale, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param nu     Order of the Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Bessel function values `J_nu(z)`.
[[nodiscard]] inline Value besselj(const Value &nu, const Value &z, const Value &scale = Value(), keel::Allocator *mr = nullptr)
{ Value out; besselj(nu, z, scale, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }
/// @brief Typed multi-output @ref besselj returning `[w]` or `[w, ierr]`.
/// @tparam N     Output arity (`1..2`).
/// @param nu     Order of the Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> besselj(const Value &nu, const Value &z, const Value &scale = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; besselj(nu, z, scale, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Modified Bessel function of the second kind (`[w, ierr] = besselk(nu, z[, scale])`).
/// @param nu     Order of the modified Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1` (scales by `exp(z)`).
/// @param outs   Output slice (`[w]` or `[w, ierr]`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void besselk(const Value &nu, const Value &z, const Value &scale, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param nu     Order of the modified Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Modified Bessel function values `K_nu(z)`.
[[nodiscard]] inline Value besselk(const Value &nu, const Value &z, const Value &scale = Value(), keel::Allocator *mr = nullptr)
{ Value out; besselk(nu, z, scale, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }
/// @brief Typed multi-output @ref besselk returning `[w]` or `[w, ierr]`.
/// @tparam N     Output arity (`1..2`).
/// @param nu     Order of the modified Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> besselk(const Value &nu, const Value &z, const Value &scale = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; besselk(nu, z, scale, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Bessel function of the second kind (`[w, ierr] = bessely(nu, z[, scale])`).
/// @param nu     Order of the Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param outs   Output slice (`[w]` or `[w, ierr]`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void bessely(const Value &nu, const Value &z, const Value &scale, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param nu     Order of the Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Bessel function values `Y_nu(z)`.
[[nodiscard]] inline Value bessely(const Value &nu, const Value &z, const Value &scale = Value(), keel::Allocator *mr = nullptr)
{ Value out; bessely(nu, z, scale, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }
/// @brief Typed multi-output @ref bessely returning `[w]` or `[w, ierr]`.
/// @tparam N     Output arity (`1..2`).
/// @param nu     Order of the Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> bessely(const Value &nu, const Value &z, const Value &scale = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; bessely(nu, z, scale, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Beta function (`B(z, w) = Gamma(z) * Gamma(w) / Gamma(z + w)`).
/// @param z   First operand.
/// @param w   Second operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Beta function values.
[[nodiscard]] NUMKIT_MATH_API Value beta(const Value &z, const Value &w, keel::Allocator *mr = nullptr);

/// @brief Regularized incomplete beta function (`betainc(x, z, w[, tail])`).
/// @param x     Upper limit in `[0, 1]`.
/// @param z     First shape parameter.
/// @param w     Second shape parameter.
/// @param tail  Optional tail selector (`"lower"` default, or `"upper"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Regularized incomplete beta values.
[[nodiscard]] NUMKIT_MATH_API Value betainc(const Value &x, const Value &z, const Value &w, const Value &tail = Value(), keel::Allocator *mr = nullptr);

/// @brief Inverse regularized incomplete beta function (`betaincinv(y, z, w[, tail])`).
/// @param y     Probability values in `[0, 1]`.
/// @param z     First shape parameter.
/// @param w     Second shape parameter.
/// @param tail  Optional tail selector (`"lower"` default, or `"upper"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Inverse incomplete beta values `x` in `[0, 1]`.
[[nodiscard]] NUMKIT_MATH_API Value betaincinv(const Value &y, const Value &z, const Value &w, const Value &tail = Value(), keel::Allocator *mr = nullptr);

/// @brief Natural logarithm of the beta function (`betaln(z, w)`).
/// @param z   First operand.
/// @param w   Second operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Log-beta values.
[[nodiscard]] NUMKIT_MATH_API Value betaln(const Value &z, const Value &w, keel::Allocator *mr = nullptr);

/// @brief Jacobi elliptic functions (`[sn, cn, dn] = ellipj(u, m[, tol])`).
/// @param u     Argument array or scalar.
/// @param m     Elliptic parameter in `[0, 1]`.
/// @param tol   Optional AGM convergence tolerance (`> 0`).
/// @param outs  Output slice (`[sn]`, `[sn, cn]`, or `[sn, cn, dn]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void ellipj(const Value &u, const Value &m, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param u     Argument array or scalar.
/// @param m     Elliptic parameter in `[0, 1]`.
/// @param tol   Optional AGM convergence tolerance (`> 0`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Jacobi elliptic sine `sn(u | m)`.
[[nodiscard]] inline Value ellipj(const Value &u, const Value &m, const Value &tol = Value(), keel::Allocator *mr = nullptr)
{ Value out; ellipj(u, m, tol, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }
/// @brief Typed multi-output @ref ellipj returning `[sn, cn]` or `[sn, cn, dn]`.
/// @tparam N    Output arity (`1..3`).
/// @param u     Argument array or scalar.
/// @param m     Elliptic parameter in `[0, 1]`.
/// @param tol   Optional AGM convergence tolerance (`> 0`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> ellipj(const Value &u, const Value &m, const Value &tol = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ellipj(u, m, tol, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Complete elliptic integrals of the first and second kinds (`[k, e] = ellipke(m[, tol])`).
/// @param m     Elliptic parameter in `[0, 1]`.
/// @param tol   Optional AGM convergence tolerance (`> 0`).
/// @param outs  Output slice (`[k]` or `[k, e]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void ellipke(const Value &m, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param m     Elliptic parameter in `[0, 1]`.
/// @param tol   Optional AGM convergence tolerance (`> 0`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Complete elliptic integral of the first kind `K(m)`.
[[nodiscard]] inline Value ellipke(const Value &m, const Value &tol = Value(), keel::Allocator *mr = nullptr)
{ Value out; ellipke(m, tol, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }
/// @brief Typed multi-output @ref ellipke returning `[k, e]`.
/// @tparam N    Output arity (`1..2`).
/// @param m     Elliptic parameter in `[0, 1]`.
/// @param tol   Optional AGM convergence tolerance (`> 0`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> ellipke(const Value &m, const Value &tol = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ellipke(m, tol, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Error function (`erf(x)`).
/// @param x   Input numeric, logical, or character array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Error function values.
[[nodiscard]] NUMKIT_MATH_API Value erf(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Complementary error function (`erfc(x) = 1 - erf(x)`).
/// @param x   Input numeric, logical, or character array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Complementary error function values.
[[nodiscard]] NUMKIT_MATH_API Value erfc(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Inverse complementary error function (`erfcinv(x)`).
/// @param x   Input values in `[0, 2]`.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Inverse complementary error function values.
[[nodiscard]] NUMKIT_MATH_API Value erfcinv(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Scaled complementary error function (`erfcx(x) = exp(x^2) * erfc(x)`).
/// @param x   Input numeric, logical, or character array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Scaled complementary error function values.
[[nodiscard]] NUMKIT_MATH_API Value erfcx(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Inverse error function (`erfinv(x)`).
/// @param x   Input values in `[-1, 1]`.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Inverse error function values.
[[nodiscard]] NUMKIT_MATH_API Value erfinv(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Exponential integral (`expint(x)`).
/// @param x   Input numeric, logical, or character array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Exponential integral values `E_1(x)`.
[[nodiscard]] NUMKIT_MATH_API Value expint(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Complete gamma function (`gamma(x)`).
/// @param x   Input numeric, logical, or character array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Gamma function values.
[[nodiscard]] NUMKIT_MATH_API Value gamma(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Regularized incomplete gamma function (`gammainc(x, a[, tail])`).
/// @param x     Upper integration limit (`x >= 0`).
/// @param a     Shape parameter (`a > 0`).
/// @param tail  Optional tail selector (`"lower"` default, `"upper"`, `"scaledlower"`, or `"scaledupper"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Incomplete gamma values.
[[nodiscard]] NUMKIT_MATH_API Value gammainc(const Value &x, const Value &a, const Value &tail = Value(), keel::Allocator *mr = nullptr);

/// @brief Inverse regularized incomplete gamma function (`gammaincinv(y, a[, tail])`).
/// @param y     Probability values in `[0, 1]`.
/// @param a     Shape parameter (`a > 0`).
/// @param tail  Optional tail selector (`"lower"` default, or `"upper"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Inverse incomplete gamma values `x >= 0`.
[[nodiscard]] NUMKIT_MATH_API Value gammaincinv(const Value &y, const Value &a, const Value &tail = Value(), keel::Allocator *mr = nullptr);

/// @brief Natural logarithm of `|gamma(x)|` (`gammaln(x)`).
/// @param x   Input numeric, logical, or character array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Log-gamma values.
[[nodiscard]] NUMKIT_MATH_API Value gammaln(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Associated Legendre functions (`legendre(n, x[, normalize])`).
/// @param n          Non-negative integer degree.
/// @param x          Real values in `[-1, 1]`.
/// @param normalize  Optional normalization (`"unnorm"` default, `"sch"`, or `"norm"`).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Array of size `(n + 1) x numel(x)` or `[n + 1, size(x)]`.
[[nodiscard]] NUMKIT_MATH_API Value legendre(const Value &n, const Value &x, const Value &normalize = Value(), keel::Allocator *mr = nullptr);

/// @brief Digamma and polygamma functions (`psi([k,] x)`).
/// @param kOrX  Derivative order `k >= 0` (2-arg form) or input `x` (1-arg form).
/// @param x     Optional input array `x` (unset in 1-arg form).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Digamma or polygamma values.
[[nodiscard]] NUMKIT_MATH_API Value psi(const Value &kOrX, const Value &x = Value(), keel::Allocator *mr = nullptr);

/// @brief Heaviside step function (`heaviside(x)`).
/// @param x   Input real array (`0` for `< 0`, `0.5` for `== 0`, `1` for `> 0`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Step function values.
[[nodiscard]] NUMKIT_MATH_API Value heaviside(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Sine integral (`sinint(x)`).
/// @param x   Input real array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Sine integral `Si(x)` values.
[[nodiscard]] NUMKIT_MATH_API Value sinint(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Cosine integral (`cosint(x)`).
/// @param x   Input real array (returns complex when any element `< 0`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Cosine integral `Ci(x)` values.
[[nodiscard]] NUMKIT_MATH_API Value cosint(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Lambert W function (`lambertw([k,] x)`).
/// @param kOrX  Integer branch `k` (`0` or `-1` in 2-arg form) or input `x` (1-arg form).
/// @param x     Optional input array `x` (unset in 1-arg form).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Lambert W values `W_k(x)`.
[[nodiscard]] NUMKIT_MATH_API Value lambertw(const Value &kOrX, const Value &x = Value(), keel::Allocator *mr = nullptr);

// ── Combinatorics, Number Theory & Graph Ordering (10) ───────────────────────

/// @brief Prime factorization of a non-negative integer scalar (`factor(n)`).
/// @param n   Non-negative integer scalar.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Row vector of prime factors in ascending order.
[[nodiscard]] NUMKIT_MATH_API Value factor(const Value &n, keel::Allocator *mr = nullptr);

/// @brief Factorial of non-negative integer elements (`factorial(n)`).
/// @param n   Array of non-negative integers.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Factorials `n!` preserving input shape.
[[nodiscard]] NUMKIT_MATH_API Value factorial(const Value &n, keel::Allocator *mr = nullptr);

/// @brief Greatest common divisor and Bezout coefficients (`[g, c, d] = gcd(a, b)`).
/// @param a     First integer-valued operand.
/// @param b     Second integer-valued operand.
/// @param outs  Output slice (`[g]`, `[g, c]`, or `[g, c, d]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void gcd(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a   First integer-valued operand.
/// @param b   Second integer-valued operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Greatest common divisor `g`.
[[nodiscard]] inline Value gcd(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{ Value out; gcd(a, b, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }
/// @brief Typed multi-output @ref gcd returning `[g, c]` or `[g, c, d]`.
/// @tparam N  Output arity (`1..3`).
/// @param a   First integer-valued operand.
/// @param b   Second integer-valued operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> gcd(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; gcd(a, b, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Elementwise primality test (`isprime(x)`).
/// @param x   Input numeric, logical, or character array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Logical array indicating prime elements.
[[nodiscard]] NUMKIT_MATH_API Value isprime(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Least common multiple (`lcm(a, b)`).
/// @param a   First integer-valued operand.
/// @param b   Second integer-valued operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Least common multiple preserving integer class when applicable.
[[nodiscard]] NUMKIT_MATH_API Value lcm(const Value &a, const Value &b, keel::Allocator *mr = nullptr);

/// @brief Binomial coefficient or all k-combinations (`nchoosek(vOrN, k)`).
/// @param vOrN  Non-negative integer scalar `n` or vector `v`.
/// @param k     Subset size non-negative integer scalar.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Binomial coefficient scalar or `C(numel(v), k) x k` matrix.
[[nodiscard]] NUMKIT_MATH_API Value nchoosek(const Value &vOrN, const Value &k, keel::Allocator *mr = nullptr);

/// @brief All permutations of a vector (`perms(v)`).
/// @param v   Input vector (length `<= 11`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Matrix of size `n! x n` in reverse lexicographic order.
[[nodiscard]] NUMKIT_MATH_API Value perms(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Row vector of prime numbers `<= n` (`primes(n)`).
/// @param n   Upper bound real scalar.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Row vector of primes `<= n`.
[[nodiscard]] NUMKIT_MATH_API Value primes(const Value &n, keel::Allocator *mr = nullptr);

/// @brief Column permutation sorting columns by ascending nonzero count (`colperm(s)`).
/// @param s   2-D numeric, logical, or character matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `1 x cols` 1-based permutation row vector.
[[nodiscard]] NUMKIT_MATH_API Value colperm(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Symmetric reverse Cuthill-McKee ordering (`symrcm(s)`).
/// @param s   Square 2-D numeric, logical, or character matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `1 x n` 1-based permutation row vector.
[[nodiscard]] NUMKIT_MATH_API Value symrcm(const Value &s, keel::Allocator *mr = nullptr);

// ── Set Operations, Histograms & Grouping ────────────────────────────────────

/// @brief Binning method for histograms.
enum class HistBinMethod {
    Auto,
    Scott,
    Fd,
    Integers,
    Sturges,
    Sqrt
};

/// @brief Histogram normalization type.
enum class HistNorm {
    Count,
    Probability,
    CountDensity,
    Pdf,
    CumCount,
    Cdf
};

/// @brief Specification for automatic histogram bin estimation.
struct HistBinSpec {
    HistBinMethod method = HistBinMethod::Auto;
    bool hasNumBins = false;
    keel::f64 numBins = 0.0;
    bool hasBinWidth = false;
    keel::f64 binWidth = 0.0;
    bool hasBinLimits = false;
    keel::f64 limLo = 0.0;
    keel::f64 limHi = 0.0;
};

/// @brief Unique values or rows (`[C, ia, ic] = unique(x, ...)`).
/// @param x     Input array (numeric, logical, char, string, or cell of text).
/// @param opts  Optional order/occurrence/rows flags (`"sorted"`, `"stable"`, `"first"`, `"last"`, `"rows"`).
/// @param outs  Output slice `{C}` / `{C, ia}` / `{C, ia, ic}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void unique(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Optional order/occurrence/rows flags.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Unique values or rows preserving input class.
[[nodiscard]] NUMKIT_MATH_API Value unique(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..3`).
/// @param x     Input array.
/// @param opts  Optional order/occurrence/rows flags.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{C, ia[, ic]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> unique(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; unique(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Set membership test (`[lia, loc] = ismember(a, b, ...)`).
/// @param a     Query array.
/// @param b     Reference set array.
/// @param opts  Optional `"rows"` flag.
/// @param outs  Output slice `{lia}` or `{lia, loc}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void ismember(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a     Query array.
/// @param b     Reference set array.
/// @param opts  Optional `"rows"` flag.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Logical membership indicator array.
[[nodiscard]] NUMKIT_MATH_API Value ismember(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..2`).
/// @param a     Query array.
/// @param b     Reference set array.
/// @param opts  Optional `"rows"` flag.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{lia[, loc]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> ismember(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ismember(a, b, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Set union of two arrays (`[c, ia, ib] = union(a, b, ...)`).
/// @param a     First input array.
/// @param b     Second input array.
/// @param opts  Optional `"rows"`, `"sorted"`, `"stable"` flags.
/// @param outs  Output slice `{c}` / `{c, ia}` / `{c, ia, ib}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void setUnion(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a     First input array.
/// @param b     Second input array.
/// @param opts  Optional `"rows"`, `"sorted"`, `"stable"` flags.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Combined unique elements or rows.
[[nodiscard]] NUMKIT_MATH_API Value setUnion(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..3`).
/// @param a     First input array.
/// @param b     Second input array.
/// @param opts  Optional `"rows"`, `"sorted"`, `"stable"` flags.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{c, ia[, ib]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> setUnion(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; setUnion(a, b, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Set intersection of two arrays (`[c, ia, ib] = intersect(a, b, ...)`).
/// @param a     First input array.
/// @param b     Second input array.
/// @param opts  Optional `"rows"`, `"sorted"`, `"stable"` flags.
/// @param outs  Output slice `{c}` / `{c, ia}` / `{c, ia, ib}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void intersect(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a     First input array.
/// @param b     Second input array.
/// @param opts  Optional `"rows"`, `"sorted"`, `"stable"` flags.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Common unique elements or rows.
[[nodiscard]] NUMKIT_MATH_API Value intersect(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..3`).
/// @param a     First input array.
/// @param b     Second input array.
/// @param opts  Optional `"rows"`, `"sorted"`, `"stable"` flags.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{c, ia[, ib]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> intersect(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; intersect(a, b, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Set difference of two arrays (`[c, ia] = setdiff(a, b, ...)`).
/// @param a     First input array.
/// @param b     Second input array.
/// @param opts  Optional `"rows"`, `"sorted"`, `"stable"` flags.
/// @param outs  Output slice `{c}` or `{c, ia}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void setdiff(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a     First input array.
/// @param b     Second input array.
/// @param opts  Optional `"rows"`, `"sorted"`, `"stable"` flags.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Unique elements or rows in \p a not in \p b.
[[nodiscard]] NUMKIT_MATH_API Value setdiff(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..2`).
/// @param a     First input array.
/// @param b     Second input array.
/// @param opts  Optional `"rows"`, `"sorted"`, `"stable"` flags.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{c[, ia]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> setdiff(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; setdiff(a, b, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Set exclusive OR of two arrays (`[c, ia, ib] = setxor(a, b, ...)`).
/// @param a     First input array.
/// @param b     Second input array.
/// @param opts  Optional `"rows"`, `"sorted"`, `"stable"` flags.
/// @param outs  Output slice `{c}` / `{c, ia}` / `{c, ia, ib}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void setxor(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a     First input array.
/// @param b     Second input array.
/// @param opts  Optional `"rows"`, `"sorted"`, `"stable"` flags.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Unique elements or rows in either \p a or \p b, not both.
[[nodiscard]] NUMKIT_MATH_API Value setxor(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..3`).
/// @param a     First input array.
/// @param b     Second input array.
/// @param opts  Optional `"rows"`, `"sorted"`, `"stable"` flags.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{c, ia[, ib]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> setxor(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; setxor(a, b, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Determine whether all elements or rows are unique (`allunique(x[, 'rows'])`).
/// @param x     Input array.
/// @param opts  Optional `"rows"` flag.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Logical scalar indicating uniqueness.
[[nodiscard]] NUMKIT_MATH_API Value allunique(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Count unique elements or rows (`numunique(x[, 'rows'])`).
/// @param x     Input array.
/// @param opts  Optional `"rows"` flag.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Scalar count of unique values or rows.
[[nodiscard]] NUMKIT_MATH_API Value numunique(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Set membership within tolerance (`[lia, loc] = ismembertol(a, b[, tol])`).
/// @param a     Query real numeric or logical array.
/// @param b     Reference set real numeric or logical array.
/// @param opts  Optional relative tolerance scalar (default `1e-6`).
/// @param outs  Output slice `{lia}` or `{lia, loc}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void ismembertol(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a     Query real numeric or logical array.
/// @param b     Reference set real numeric or logical array.
/// @param opts  Optional relative tolerance scalar (default `1e-6`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Logical membership array matching \p a.
[[nodiscard]] NUMKIT_MATH_API Value ismembertol(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..2`).
/// @param a     Query real numeric or logical array.
/// @param b     Reference set real numeric or logical array.
/// @param opts  Optional relative tolerance scalar (default `1e-6`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{lia[, loc]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> ismembertol(const Value &a, const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; ismembertol(a, b, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Unique values within tolerance (`[c, ia, ic] = uniquetol(x[, tol])`).
/// @param x     Input real numeric or logical array.
/// @param opts  Optional relative tolerance scalar (default `1e-6`).
/// @param outs  Output slice `{c}` / `{c, ia}` / `{c, ia, ic}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void uniquetol(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input real numeric or logical array.
/// @param opts  Optional relative tolerance scalar (default `1e-6`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Unique values within tolerance preserving input class.
[[nodiscard]] NUMKIT_MATH_API Value uniquetol(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..3`).
/// @param x     Input real numeric or logical array.
/// @param opts  Optional relative tolerance scalar (default `1e-6`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{c, ia[, ic]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> uniquetol(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; uniquetol(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Compute automatic histogram bin edges from a specification (`histcountsAutoEdges(x, spec)`).
/// @param x     Real numeric or logical input data array.
/// @param spec  Histogram binning specification.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Row vector of monotonically non-decreasing bin edges.
[[nodiscard]] NUMKIT_MATH_API Value histcountsAutoEdges(const Value &x, const HistBinSpec &spec, keel::Allocator *mr = nullptr);

/// @brief Compute normalized 1-D histogram bin values over explicit edges.
/// @param x      Real numeric or logical input data array.
/// @param edges  Non-decreasing bin edges vector of length >= 2.
/// @param norm   Normalization scheme.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Row vector of normalized bin values.
[[nodiscard]] NUMKIT_MATH_API Value histcounts(const Value &x, const Value &edges, HistNorm norm, keel::Allocator *mr = nullptr);

/// @brief Compute 1-D histogram bin counts (`[n, edges, bin] = histcounts(x, ...)`).
/// @param x     Real numeric or logical input data array.
/// @param opts  Optional bin count, bin edges, and Name-Value options.
/// @param outs  Output slice `{n}` / `{n, edges}` / `{n, edges, bin}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void histcounts(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Real numeric or logical input data array.
/// @param opts  Optional bin count, bin edges, and Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Row vector of bin counts or normalized bin values.
[[nodiscard]] NUMKIT_MATH_API Value histcounts(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..3`).
/// @param x     Real numeric or logical input data array.
/// @param opts  Optional bin count, bin edges, and Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{n, edges[, bin]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> histcounts(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; histcounts(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Compute 2-D bivariate histogram bin counts (`[N, Xedges, Yedges, binX, binY] = histcounts2(x, y, ...)`).
/// @param x     First real numeric or logical coordinate array.
/// @param y     Second real numeric or logical coordinate array with `numel(y) == numel(x)`.
/// @param opts  Optional bin counts, bin edges, and Name-Value options.
/// @param outs  Output slice `{N}` .. `{N, Xedges, Yedges, binX, binY}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void histcounts2(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     First real numeric or logical coordinate array.
/// @param y     Second real numeric or logical coordinate array.
/// @param opts  Optional bin counts, bin edges, and Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      2-D matrix of bivariate bin counts or normalized values.
[[nodiscard]] NUMKIT_MATH_API Value histcounts2(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..5`).
/// @param x     First real numeric or logical coordinate array.
/// @param y     Second real numeric or logical coordinate array.
/// @param opts  Optional bin counts, bin edges, and Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{N[, Xedges, Yedges, binX, binY]}`.
template <keel::usize N> requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> histcounts2(const Value &x, const Value &y, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; histcounts2(x, y, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Legacy histogram bin counts along a dimension (`[n, bin] = histc(x, edges[, dim])`).
/// @param x      Real numeric or logical input array.
/// @param edges  Non-decreasing bin edges vector.
/// @param dim    Optional 1-based dimension along which to bin.
/// @param outs   Output slice `{n}` or `{n, bin}`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void histc(const Value &x, const Value &edges, const Value &dim, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x      Real numeric or logical input array.
/// @param edges  Non-decreasing bin edges vector.
/// @param dim    Optional 1-based dimension along which to bin.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Histogram counts array.
[[nodiscard]] NUMKIT_MATH_API Value histc(const Value &x, const Value &edges, const Value &dim = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N     Number of requested outputs (`1..2`).
/// @param x      Real numeric or logical input array.
/// @param edges  Non-decreasing bin edges vector.
/// @param dim    Optional 1-based dimension along which to bin.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured-binding tuple `{n[, bin]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> histc(const Value &x, const Value &edges, const Value &dim = Value(), keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; histc(x, edges, dim, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Group data into discrete bins (`[bins, E] = discretize(x, edges, ...)`).
/// @param x      Real numeric or logical input array.
/// @param edges  Bin edges vector or positive integer bin count.
/// @param opts   Optional output `values` vector and Name-Value options (`"IncludedEdge"`).
/// @param outs   Output slice `{bins}` or `{bins, E}`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void discretize(const Value &x, const Value &edges, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x      Real numeric or logical input array.
/// @param edges  Bin edges vector or positive integer bin count.
/// @param opts   Optional output `values` vector and Name-Value options.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Array of 1-based bin indices or mapped values (`NaN` out of range).
[[nodiscard]] NUMKIT_MATH_API Value discretize(const Value &x, const Value &edges, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N     Number of requested outputs (`1..2`).
/// @param x      Real numeric or logical input array.
/// @param edges  Bin edges vector or positive integer bin count.
/// @param opts   Optional output `values` vector and Name-Value options.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured-binding tuple `{bins[, E]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> discretize(const Value &x, const Value &edges, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; discretize(x, edges, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Construct array by accumulation (`A = accumarray(subs, val[, sz[, fun[, fillval[, issparse]]]])`).
/// @param subs  `N x D` matrix of 1-based positive integer subscripts.
/// @param val   Length-`N` vector of values or scalar to broadcast.
/// @param opts  Optional positional `[sz, fun, fillval, issparse]` arguments.
/// @param ctx   Host plugin context for non-builtin function handles (`nullptr` in standalone C++).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Accumulated output array.
[[nodiscard]] NUMKIT_MATH_API Value accumarray(const Value &subs, const Value &val, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Find groups and return group numbers (`[G, ID...] = findgroups(g, ...)`).
/// @param g     First grouping variable.
/// @param opts  Additional grouping variables (`A2, ...`).
/// @param outs  Output slice `{G[, ID1, ID2, ...]}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void findgroups(const Value &g, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param g     First grouping variable.
/// @param opts  Additional grouping variables.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      1-based group index array matching shape of \p g (`NaN` for missing).
[[nodiscard]] NUMKIT_MATH_API Value findgroups(const Value &g, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..8`).
/// @param g     First grouping variable.
/// @param opts  Additional grouping variables.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{G[, ID1, ...]}`.
template <keel::usize N> requires (N >= 1u && N <= 8u)
[[nodiscard]] inline ValueOut<N> findgroups(const Value &g, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; findgroups(g, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Split data into groups and apply function (`[Y1, ...] = splitapply(fun, X1, ..., G)`).
/// @param fun   Function handle applied to each group slice.
/// @param opts  One or more data arrays `X1, ...` followed by trailing grouping vector `G`.
/// @param ctx   Host plugin context used to evaluate \p fun.
/// @param outs  Output slice receiving concatenated per-group outputs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void splitapply(const Value &fun, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param fun   Function handle applied to each group slice.
/// @param opts  One or more data arrays followed by trailing grouping vector `G`.
/// @param ctx   Host plugin context used to evaluate \p fun.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Primary concatenated per-group output vector.
[[nodiscard]] NUMKIT_MATH_API Value splitapply(const Value &fun, keel::ArrayRef<Value> opts, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..8`).
/// @param fun   Function handle applied to each group slice.
/// @param opts  One or more data arrays followed by trailing grouping vector `G`.
/// @param ctx   Host plugin context used to evaluate \p fun.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{Y1, ...}`.
template <keel::usize N> requires (N >= 1u && N <= 8u)
[[nodiscard]] inline ValueOut<N> splitapply(const Value &fun, keel::ArrayRef<Value> opts, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; splitapply(fun, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Count elements per group (`[C, GR, P] = groupcounts(g)`).
/// @param g     Grouping variable (numeric, logical, char, string, or cell of text).
/// @param opts  Reserved trailing options.
/// @param outs  Output slice `{C}` / `{C, GR}` / `{C, GR, P}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void groupcounts(const Value &g, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param g     Grouping variable.
/// @param opts  Reserved trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Column vector of counts per group.
[[nodiscard]] NUMKIT_MATH_API Value groupcounts(const Value &g, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N    Number of requested outputs (`1..3`).
/// @param g     Grouping variable.
/// @param opts  Reserved trailing options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured-binding tuple `{C[, GR, P]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> groupcounts(const Value &g, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; groupcounts(g, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Group summary computation (`[B, BG, BC] = groupsummary(a, g, method)`).
/// @param a       Input 2-D data matrix or column vector.
/// @param g       Grouping vector of length `size(a, 1)`.
/// @param method  Summary method name or function handle.
/// @param opts    Reserved trailing options.
/// @param ctx     Host plugin context for function-handle \p method (`nullptr` for named methods).
/// @param outs    Output slice `{B}` / `{B, BG}` / `{B, BG, BC}`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void groupsummary(const Value &a, const Value &g, const Value &method, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a       Input 2-D data matrix or column vector.
/// @param g       Grouping vector of length `size(a, 1)`.
/// @param method  Summary method name or function handle.
/// @param opts    Reserved trailing options.
/// @param ctx     Host plugin context for function-handle \p method.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        `nGroups x cols(a)` summary matrix.
[[nodiscard]] NUMKIT_MATH_API Value groupsummary(const Value &a, const Value &g, const Value &method, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N      Number of requested outputs (`1..3`).
/// @param a       Input 2-D data matrix or column vector.
/// @param g       Grouping vector of length `size(a, 1)`.
/// @param method  Summary method name or function handle.
/// @param opts    Reserved trailing options.
/// @param ctx     Host plugin context for function-handle \p method.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured-binding tuple `{B[, BG, BC]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> groupsummary(const Value &a, const Value &g, const Value &method, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; groupsummary(a, g, method, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Group-wise data transformation (`[B, BG] = grouptransform(a, g, method)`).
/// @param a       Input 2-D data matrix or column vector.
/// @param g       Grouping vector of length `size(a, 1)`.
/// @param method  Transform method name or function handle.
/// @param opts    Reserved trailing options.
/// @param ctx     Host plugin context for function-handle \p method (`nullptr` for named methods).
/// @param outs    Output slice `{B}` or `{B, BG}`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void grouptransform(const Value &a, const Value &g, const Value &method, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a       Input 2-D data matrix or column vector.
/// @param g       Grouping vector of length `size(a, 1)`.
/// @param method  Transform method name or function handle.
/// @param opts    Reserved trailing options.
/// @param ctx     Host plugin context for function-handle \p method.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Transformed array matching shape of \p a.
[[nodiscard]] NUMKIT_MATH_API Value grouptransform(const Value &a, const Value &g, const Value &method, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N      Number of requested outputs (`1..2`).
/// @param a       Input 2-D data matrix or column vector.
/// @param g       Grouping vector of length `size(a, 1)`.
/// @param method  Transform method name or function handle.
/// @param opts    Reserved trailing options.
/// @param ctx     Host plugin context for function-handle \p method.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured-binding tuple `{B[, BG]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> grouptransform(const Value &a, const Value &g, const Value &method, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; grouptransform(a, g, method, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Filter data by group predicate (`[B, BG] = groupfilter(a, g, method)`).
/// @param a       Input 2-D data matrix or column vector.
/// @param g       Grouping vector of length `size(a, 1)`.
/// @param method  Predicate function handle evaluated per group.
/// @param opts    Reserved trailing options.
/// @param ctx     Host plugin context used to evaluate \p method.
/// @param outs    Output slice `{B}` or `{B, BG}`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void groupfilter(const Value &a, const Value &g, const Value &method, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a       Input 2-D data matrix or column vector.
/// @param g       Grouping vector of length `size(a, 1)`.
/// @param method  Predicate function handle evaluated per group.
/// @param opts    Reserved trailing options.
/// @param ctx     Host plugin context used to evaluate \p method.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Filtered subset of rows from \p a.
[[nodiscard]] NUMKIT_MATH_API Value groupfilter(const Value &a, const Value &g, const Value &method, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @overload
/// @tparam N      Number of requested outputs (`1..2`).
/// @param a       Input 2-D data matrix or column vector.
/// @param g       Grouping vector of length `size(a, 1)`.
/// @param method  Predicate function handle evaluated per group.
/// @param opts    Reserved trailing options.
/// @param ctx     Host plugin context used to evaluate \p method.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured-binding tuple `{B[, BG]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> groupfilter(const Value &a, const Value &g, const Value &method, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; groupfilter(a, g, method, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Convert 1-hot / indicator vectors to 1-based row indices (`vec2ind(x)`).
/// @param x   2-D indicator matrix (`R x Q`) or row vector (`1 x Q`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `1 x Q` row vector of 1-based indices (`NaN` where no entry > 0.5).
[[nodiscard]] NUMKIT_MATH_API Value vec2ind(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Euclidean weight distance (`dist(P)` or `dist(W, P)`).
/// @param w   Weight matrix `S x R` (or `R x Q` data matrix in 1-arg form).
/// @param p   Optional `R x Q` input matrix (`Value()` for 1-arg self-distance).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    `S x Q` (or `Q x Q`) Euclidean distance matrix.
[[nodiscard]] NUMKIT_MATH_API Value dist(const Value &w, const Value &p = Value(), keel::Allocator *mr = nullptr);

/// @}

} // namespace numkit::math
