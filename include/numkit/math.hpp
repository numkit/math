/// @file math.hpp
/// @defgroup group_math Applied Mathematics and Data Analysis
/// @brief Polynomials, interpolation, adaptive quadrature, computational geometry, special functions, combinatorics, set operations, histogram binning, and split-apply-combine grouping.
#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>

#include <numkit/sys/rng_context.hpp>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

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

using sys::RngContext;
using numkit::NanPlace;
using numkit::ShiftDimAuto;

/// @brief 2-D polar coordinate pair returned by @ref cart2pol.
struct PolarPair { Value theta; Value rho; };
/// @brief 3-D cylindrical coordinate triple returned by @ref cart2pol.
struct CylTriple { Value theta; Value rho; Value z; };
/// @brief 2-D Cartesian coordinate pair returned by @ref pol2cart.
struct CartPair { Value x; Value y; };
/// @brief 3-D Cartesian coordinate triple returned by @ref pol2cart and @ref sph2cart.
struct CartTriple { Value x; Value y; Value z; };
/// @brief 3-D spherical coordinate triple returned by @ref cart2sph.
struct SphTriple { Value az; Value el; Value r; };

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

/// @brief Partial fraction expansion and inverse synthesis (`[r, p, k] = residue(b, a)` or `[b, a] = residue(r, p, k[, tol])`).
/// @param bOrR    Numerator polynomial `b` (2-arg forward PFE) or residue vector `r` (3/4-arg inverse form).
/// @param aOrP    Denominator polynomial `a` (2-arg forward PFE) or pole vector `p` (3/4-arg inverse form).
/// @param kOpt    Optional direct-term polynomial `k` enabling inverse partial-fraction synthesis.
/// @param tolOpt  Optional pole-grouping relative tolerance for inverse partial-fraction synthesis.
/// @param outs    Output slice (`[r]`, `[r, p]`, `[r, p, k]` in forward mode; `[b]` or `[b, a]` in inverse mode).
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void residue(const Value &bOrR, const Value &aOrP, const Value &kOpt, const Value &tolOpt,
                             keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param bOrR    Numerator polynomial `b` or residue vector `r`.
/// @param aOrP    Denominator polynomial `a` or pole vector `p`.
/// @param kOpt    Optional direct-term polynomial `k` for inverse synthesis.
/// @param tolOpt  Optional pole-grouping relative tolerance.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Column vector of residues `r` (forward) or numerator polynomial row vector `b` (inverse).
[[nodiscard]] inline Value residue(const Value &bOrR, const Value &aOrP, const Value &kOpt = Value(),
                                   const Value &tolOpt = Value(), keel::Allocator *mr = nullptr) {
    Value out; residue(bOrR, aOrP, kOpt, tolOpt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref residue returning `[r[, p[, k]]]` or `[b[, a]]`.
/// @tparam N      Output arity in `[1, 3]`.
/// @param bOrR    Numerator polynomial `b` or residue vector `r`.
/// @param aOrP    Denominator polynomial `a` or pole vector `p`.
/// @param kOpt    Optional direct-term polynomial `k` for inverse synthesis.
/// @param tolOpt  Optional pole-grouping relative tolerance.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple `{r[, p[, k]]}` or `{b[, a]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> residue(const Value &bOrR, const Value &aOrP, const Value &kOpt = Value(),
                                        const Value &tolOpt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; residue(bOrR, aOrP, kOpt, tolOpt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Z-domain partial fraction expansion and inverse synthesis (`[r, p, k] = residuez(b, a)` or `[b, a] = residuez(r, p, k)`).
/// @param bOrR  Numerator polynomial `b` in ascending powers of `z^-1` or residue vector `r`.
/// @param aOrP  Denominator polynomial `a` in ascending powers of `z^-1` or pole vector `p`.
/// @param kOpt  Optional direct-term polynomial `k` enabling inverse Z-domain synthesis.
/// @param outs  Output slice (`[r]`, `[r, p]`, `[r, p, k]` or `[b[, a]]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void residuez(const Value &bOrR, const Value &aOrP, const Value &kOpt,
                              keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param bOrR  Numerator polynomial `b` or residue vector `r`.
/// @param aOrP  Denominator polynomial `a` or pole vector `p`.
/// @param kOpt  Optional direct-term polynomial `k` for inverse Z-domain synthesis.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Column vector of residues `r` (forward) or numerator polynomial row vector `b` (inverse).
[[nodiscard]] inline Value residuez(const Value &bOrR, const Value &aOrP, const Value &kOpt = Value(),
                                    keel::Allocator *mr = nullptr) {
    Value out; residuez(bOrR, aOrP, kOpt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref residuez returning `[r[, p[, k]]]` or `[b[, a]]`.
/// @tparam N    Output arity in `[1, 3]`.
/// @param bOrR  Numerator polynomial `b` or residue vector `r`.
/// @param aOrP  Denominator polynomial `a` or pole vector `p`.
/// @param kOpt  Optional direct-term polynomial `k` for inverse Z-domain synthesis.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `{r[, p[, k]]}` or `{b[, a]}`.
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> residuez(const Value &bOrR, const Value &aOrP, const Value &kOpt = Value(),
                                         keel::Allocator *mr = nullptr) {
    Value buf[N]; residuez(bOrR, aOrP, kOpt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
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

/// @brief Pade approximation of continuous time delay (`[num, den] = padecoef(T[, N])`).
/// @param T     Time delay scalar.
/// @param N     Non-negative integer approximation order (default `1`).
/// @param outs  Output slice (`[num]` or `[num, den]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void padecoef(const Value &T, const Value &N, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param T   Time delay scalar.
/// @param N   Non-negative integer approximation order (default `1`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Numerator polynomial row vector `num`.
[[nodiscard]] inline Value padecoef(const Value &T, const Value &N = Value(), keel::Allocator *mr = nullptr) {
    Value out; padecoef(T, N, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

/// @brief Typed multi-output @ref padecoef returning `[num]` or `[num, den]`.
/// @tparam M  Output arity in `[1, 2]`.
/// @param T   Time delay scalar.
/// @param N   Non-negative integer approximation order (default `1`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `{num[, den]}`.
template <keel::usize M> requires (M >= 1u && M <= 2u)
[[nodiscard]] inline ValueOut<M> padecoef(const Value &T, const Value &N = Value(), keel::Allocator *mr = nullptr) {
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

/// @brief 3-D gridded data interpolation (`interp3([X, Y, Z, ]V, Xq, Yq, Zq[, method[, extrapval]])` or `interp3(V[, k[, method]])`).
/// @param a0    Grid `X` or 3-D sample volume `V`.
/// @param a1    Grid `Y`, query array `Xq`, refinement `k`, or method name.
/// @param a2    Grid `Z`, query array `Yq`, or method name.
/// @param a3    Sample volume `V` or query array `Zq`.
/// @param opts  Optional tail arguments (`[method[, extrapval]]` or `[Xq, Yq, Zq[, method[, extrapval]]]`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Interpolated 3-D array.
[[nodiscard]] NUMKIT_MATH_API Value interp3(const Value &a0, const Value &a1 = Value(), const Value &a2 = Value(), const Value &a3 = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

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

/// @brief Adaptive 1-D numerical integration (`q = integral(fn, a, b, Name, Value...)`).
/// @param fn    Callable runtime function handle evaluated through \p ctx.
/// @param a     Finite real or complex lower integration limit.
/// @param b     Finite real or complex upper integration limit.
/// @param opts  Optional Name-Value pairs (`'AbsTol'`, `'RelTol'`, `'Waypoints'`, `'ArrayValued'`).
/// @param ctx   Active plugin context used to evaluate \p fn.
/// @param mr    Memory resource for output allocation (`nullptr` for context/default).
/// @return      Integral scalar or array (when `'ArrayValued'` is `true`).
[[nodiscard]] NUMKIT_MATH_API Value integral(const Value &fn,
                                             const Value &a,
                                             const Value &b,
                                             keel::ArrayRef<Value> opts = {},
                                             PluginContext *ctx = nullptr,
                                             keel::Allocator *mr = nullptr);

/// @brief Adaptive 1-D Simpson/Gauss-Kronrod quadrature (`[q, fcnt] = quad(fun, a, b[, tol[, trace]])`).
/// @param fn    Callable function handle or function name evaluated through \p ctx.
/// @param a     Finite real lower integration limit.
/// @param b     Finite real upper integration limit.
/// @param opts  Optional `[tol, trace, p1, ...]` trailing arguments.
/// @param ctx   Active plugin context used to evaluate \p fn.
/// @param outs  Output slice receiving `[q]` or `[q, fcnt]`.
/// @param mr    Memory resource for output allocation (`nullptr` for context/default).
NUMKIT_MATH_API void quad(const Value &fn,
                          const Value &a,
                          const Value &b,
                          keel::ArrayRef<Value> opts,
                          PluginContext *ctx,
                          keel::MutArrayRef<Value> outs,
                          keel::Allocator *mr = nullptr);

/// @overload
/// @param fn    Callable function handle or function name evaluated through \p ctx.
/// @param a     Finite real lower integration limit.
/// @param b     Finite real upper integration limit.
/// @param opts  Optional `[tol, trace, p1, ...]` trailing arguments.
/// @param ctx   Active plugin context used to evaluate \p fn.
/// @param mr    Memory resource for output allocation (`nullptr` for context/default).
/// @return      Integral scalar value `q`.
[[nodiscard]] inline Value quad(const Value &fn,
                                const Value &a,
                                const Value &b,
                                keel::ArrayRef<Value> opts = {},
                                PluginContext *ctx = nullptr,
                                keel::Allocator *mr = nullptr)
{
    Value out;
    quad(fn, a, b, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref quad returning `ValueOut<N>` (`[q]` or `[q, fcnt]`).
/// @tparam N    Output arity in `[1, 2]`.
/// @param fn    Callable function handle or function name evaluated through \p ctx.
/// @param a     Finite real lower integration limit.
/// @param b     Finite real upper integration limit.
/// @param opts  Optional `[tol, trace, p1, ...]` trailing arguments.
/// @param ctx   Active plugin context used to evaluate \p fn.
/// @param mr    Memory resource for output allocation (`nullptr` for context/default).
/// @return      Structured-binding tuple `[q]` or `[q, fcnt]`.
template <keel::usize N>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> quad(const Value &fn,
                                      const Value &a,
                                      const Value &b,
                                      keel::ArrayRef<Value> opts = {},
                                      PluginContext *ctx = nullptr,
                                      keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    quad(fn, a, b, opts, ctx, keel::MutArrayRef<Value>(outBuf_, N), mr);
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

/// @brief Boundary / alpha-shape of 2-D or 3-D points (`[k, v] = boundary(x, y[, z][, s])` or `boundary(P[, s])`).
/// @param x       Point x-coordinates or `N x 2` / `N x 3` matrix `P`.
/// @param y       Optional point y-coordinates (or scalar shrink factor when `P` is passed).
/// @param shrink  Optional z-coordinates (3-D form) or shrink factor in `[0, 1]`.
/// @param s4      Optional shrink factor in 4-argument 3-D form `boundary(x, y, z, s)`.
/// @param outs    Output slice receiving `[k]` or `[k, v]`.
/// @param mr      Memory resource for output allocation (`nullptr` for default).
NUMKIT_MATH_API void boundary(const Value &x,
                              const Value &y,
                              const Value &shrink,
                              const Value &s4,
                              keel::MutArrayRef<Value> outs,
                              keel::Allocator *mr = nullptr);

/// @overload
/// @param x       Point x-coordinates or `N x 2` / `N x 3` matrix `P`.
/// @param y       Optional point y-coordinates (or scalar shrink factor when `P` is passed).
/// @param shrink  Optional z-coordinates (3-D form) or shrink factor in `[0, 1]`.
/// @param s4      Optional shrink factor in 4-argument 3-D form.
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Column vector (2-D) or facet index matrix (3-D) of 1-based vertex indices.
[[nodiscard]] NUMKIT_MATH_API Value boundary(const Value &x,
                                             const Value &y = Value(),
                                             const Value &shrink = Value(),
                                             const Value &s4 = Value(),
                                             keel::Allocator *mr = nullptr);

/// @overload
/// @tparam N      Output arity in `[1, 2]`.
/// @param x       Point x-coordinates or `N x 2` / `N x 3` matrix `P`.
/// @param y       Optional point y-coordinates (or scalar shrink factor when `P` is passed).
/// @param shrink  Optional z-coordinates (3-D form) or shrink factor in `[0, 1]`.
/// @param s4      Optional shrink factor in 4-argument 3-D form.
/// @param mr      Memory resource for output allocation (`nullptr` for default).
/// @return        Structured-binding tuple `[k]` or `[k, v]`.
template <keel::usize N>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> boundary(const Value &x,
                                          const Value &y = Value(),
                                          const Value &shrink = Value(),
                                          const Value &s4 = Value(),
                                          keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    boundary(x, y, shrink, s4, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

/// @brief 2-D or 3-D Delaunay triangulation (`delaunay(x, y[, z])` or `delaunay(P)`).
/// @param x   Point x-coordinates or `N x 2` / `N x 3` matrix `P`.
/// @param y   Optional point y-coordinates (`Value()` when `P` is passed).
/// @param z   Optional point z-coordinates for 3-D tetrahedralization.
/// @param mr  Memory resource for output allocation (`nullptr` for default).
/// @return    `M x 3` triangle (2-D) or `M x 4` tetrahedron (3-D) 1-based index matrix.
[[nodiscard]] NUMKIT_MATH_API Value delaunay(const Value &x,
                                             const Value &y = Value(),
                                             const Value &z = Value(),
                                             keel::Allocator *mr = nullptr);

/// @brief Pairwise intersection area of axis-aligned rectangles (`rectint(A, B)`).
/// @param a   `M x 4` matrix of `[x, y, width, height]` rectangles.
/// @param b   `N x 4` matrix of `[x, y, width, height]` rectangles.
/// @param mr  Memory resource for output allocation (`nullptr` for default).
/// @return    `M x N` matrix of intersection areas.
[[nodiscard]] NUMKIT_MATH_API Value rectint(const Value &a,
                                            const Value &b,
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

/// @brief Airy functions and derivatives (`w = airy([k,] z[, scale])`).
/// @param kOrZ   Derivative/kind index `0..3` when @p z is provided, or input array `z` for 1-arg form.
/// @param z      Input array `z` (unset in 1-arg form).
/// @param scale  Optional scaling flag `0` (unscaled, default) or `1` (exponentially scaled).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Airy function result @ref Value.
[[nodiscard]] NUMKIT_MATH_API Value airy(const Value &kOrZ, const Value &z = Value(), const Value &scale = Value(), keel::Allocator *mr = nullptr);

/// @brief Hankel function of the third kind (`w = besselh(nu, [k,] z[, scale])`).
/// @param nu     Order of the Hankel function.
/// @param kOrZ   Hankel kind (`1` or `2`) when @p z is provided, or input `z` when 2-arg form.
/// @param z      Input argument `z` (unset in 2-arg form).
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Complex Hankel function values.
[[nodiscard]] NUMKIT_MATH_API Value besselh(const Value &nu, const Value &kOrZ, const Value &z = Value(), const Value &scale = Value(), keel::Allocator *mr = nullptr);

/// @brief Modified Bessel function of the first kind (`w = besseli(nu, z[, scale])`).
/// @param nu     Order of the modified Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1` (scales by `exp(-|Re(z)|)`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Modified Bessel function values `I_nu(z)`.
[[nodiscard]] NUMKIT_MATH_API Value besseli(const Value &nu, const Value &z, const Value &scale = Value(), keel::Allocator *mr = nullptr);

/// @brief Bessel function of the first kind (`w = besselj(nu, z[, scale])`).
/// @param nu     Order of the Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Bessel function values `J_nu(z)`.
[[nodiscard]] NUMKIT_MATH_API Value besselj(const Value &nu, const Value &z, const Value &scale = Value(), keel::Allocator *mr = nullptr);

/// @brief Modified Bessel function of the second kind (`w = besselk(nu, z[, scale])`).
/// @param nu     Order of the modified Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1` (scales by `exp(z)`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Modified Bessel function values `K_nu(z)`.
[[nodiscard]] NUMKIT_MATH_API Value besselk(const Value &nu, const Value &z, const Value &scale = Value(), keel::Allocator *mr = nullptr);

/// @brief Bessel function of the second kind (`w = bessely(nu, z[, scale])`).
/// @param nu     Order of the Bessel function.
/// @param z      Input argument array or scalar.
/// @param scale  Optional scaling flag `0` or `1`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Bessel function values `Y_nu(z)`.
[[nodiscard]] NUMKIT_MATH_API Value bessely(const Value &nu, const Value &z, const Value &scale = Value(), keel::Allocator *mr = nullptr);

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

/// @brief Continued-fraction rational approximation (`[N, D] = rat(x[, tol])` or `S = rat(x[, tol])`).
/// @param x     Input real numeric, logical, or character array.
/// @param opts  Optional tolerance argument `{tol}` (`<= 0` uses default `1e-6 * max(1, |x|)`).
/// @param outs  Output slice (`[S]` character array or `[N, D]` numerator/denominator double arrays).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void rat(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x    Input real numeric, logical, or character array.
/// @param tol  Approximation tolerance (`<= 0` uses default `1e-6 * max(1, |x|)`).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Character array of nested continued-fraction expansions.
[[nodiscard]] NUMKIT_MATH_API Value rat(const Value &x, keel::f64 tol = 0.0, keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref rat returning `[S]` or `[N, D]`.
/// @tparam N     Output arity (`1..2`).
/// @param x      Input real numeric, logical, or character array.
/// @param opts   Optional tolerance argument `{tol}`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> rat(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{ Value outBuf_[N]; rat(x, opts, keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @overload
/// @tparam N   Output arity (`1..2`).
/// @param x    Input real numeric, logical, or character array.
/// @param tol  Approximation tolerance (`<= 0` uses default `1e-6 * max(1, |x|)`).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Structured-binding tuple of @p N @ref Value results.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> rat(const Value &x, keel::f64 tol, keel::Allocator *mr = nullptr)
{ const Value tv = Value::scalar(tol, mr); Value outBuf_[N]; rat(x, keel::ArrayRef<Value>(&tv, 1u), keel::MutArrayRef<Value>(outBuf_, N), mr); return moveValueOut<N>(outBuf_); }

/// @brief Fixed-width rational string representation (`rats(x[, len])`).
/// @param x     Input real numeric, logical, or character array.
/// @param opts  Optional field length `{len}` (default `13`, rendered field width `len + 1`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Character array of centered `numer/denom` fields.
[[nodiscard]] NUMKIT_MATH_API Value rats(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @overload
/// @param x    Input real numeric, logical, or character array.
/// @param len  Target fraction field length (`<= 0` defaults to `13`).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Character array of centered `numer/denom` fields.
[[nodiscard]] NUMKIT_MATH_API Value rats(const Value &x, keel::i32 len, keel::Allocator *mr = nullptr);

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

// ── Elementary Math (Trigonometry, Exp/Log, Complex, Rounding) ──────────────

/// @brief Elementwise sine (`sin(x)`).
/// @param x   Input angle array in radians.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sin(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise cosine (`cos(x)`).
/// @param x   Input angle array in radians.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cos(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise tangent (`tan(x)`).
/// @param x   Input angle array in radians.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value tan(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse sine (`asin(x)`).
/// @param x   Input value array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value asin(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse cosine (`acos(x)`).
/// @param x   Input value array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value acos(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse tangent (`atan(x)`).
/// @param x   Input value array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value atan(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise four-quadrant inverse tangent (`atan2(y, x)`).
/// @param y   Y-coordinate array.
/// @param x   X-coordinate array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value atan2(const Value &y, const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise secant (`sec(x)`).
/// @param x   Input angle array in radians.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sec(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise cosecant (`csc(x)`).
/// @param x   Input angle array in radians.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value csc(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise cotangent (`cot(x)`).
/// @param x   Input angle array in radians.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cot(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse secant (`asec(x)`).
/// @param x   Input value array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value asec(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse cosecant (`acsc(x)`).
/// @param x   Input value array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value acsc(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse cotangent (`acot(x)`).
/// @param x   Input value array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value acot(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise sine in degrees (`sind(x)`).
/// @param x   Input angle array in degrees.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sind(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise cosine in degrees (`cosd(x)`).
/// @param x   Input angle array in degrees.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cosd(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise tangent in degrees (`tand(x)`).
/// @param x   Input angle array in degrees.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value tand(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse sine in degrees (`asind(x)`).
/// @param x   Input value array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value asind(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse cosine in degrees (`acosd(x)`).
/// @param x   Input value array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value acosd(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse tangent in degrees (`atand(x)`).
/// @param x   Input value array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value atand(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise four-quadrant inverse tangent in degrees (`atan2d(y, x)`).
/// @param y   Y-coordinate array.
/// @param x   X-coordinate array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value atan2d(const Value &y, const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise secant in degrees (`secd(x)`).
/// @param x   Input angle array in degrees.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value secd(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise cosecant in degrees (`cscd(x)`).
/// @param x   Input angle array in degrees.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cscd(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise cotangent in degrees (`cotd(x)`).
/// @param x   Input angle array in degrees.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cotd(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse secant in degrees (`asecd(x)`).
/// @param x   Input value array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value asecd(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse cosecant in degrees (`acscd(x)`).
/// @param x   Input value array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value acscd(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse cotangent in degrees (`acotd(x)`).
/// @param x   Input value array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value acotd(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Compute `sin(pi * x)` accurately (`sinpi(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sinpi(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Compute `cos(pi * x)` accurately (`cospi(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cospi(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Convert angles from degrees to radians (`deg2rad(x)`).
/// @param x   Input angles in degrees.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value deg2rad(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Convert angles from radians to degrees (`rad2deg(x)`).
/// @param x   Input angles in radians.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value rad2deg(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Wrap angles in radians to `[-pi, pi]`.
/// @param x   Input angles in radians.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value wrapToPi(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Wrap angles in radians to `[0, 2*pi]`.
/// @param x   Input angles in radians.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value wrapTo2Pi(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Wrap angles in degrees to `[-180, 180]`.
/// @param x   Input angles in degrees.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value wrapTo180(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Wrap angles in degrees to `[0, 360]`.
/// @param x   Input angles in degrees.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value wrapTo360(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Elementwise hyperbolic sine (`sinh(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sinh(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise hyperbolic cosine (`cosh(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cosh(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise hyperbolic tangent (`tanh(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value tanh(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse hyperbolic sine (`asinh(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value asinh(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse hyperbolic cosine (`acosh(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value acosh(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse hyperbolic tangent (`atanh(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value atanh(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise hyperbolic secant (`sech(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sech(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise hyperbolic cosecant (`csch(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value csch(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise hyperbolic cotangent (`coth(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value coth(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse hyperbolic secant (`asech(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value asech(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse hyperbolic cosecant (`acsch(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value acsch(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise inverse hyperbolic cotangent (`acoth(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value acoth(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Transform 2D Cartesian coordinates to polar (`cart2pol(x, y)`).
/// @param x   Cartesian x-coordinates.
/// @param y   Cartesian y-coordinates.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API PolarPair cart2pol(const Value &x, const Value &y, keel::Allocator *mr = nullptr);
/// @overload
/// @param x   Cartesian x-coordinates.
/// @param y   Cartesian y-coordinates.
/// @param z   Cartesian z-coordinates.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API CylTriple cart2pol(const Value &x, const Value &y, const Value &z, keel::Allocator *mr = nullptr);
/// @overload
/// @param args  Positional coordinates `[x, y[, z]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cart2pol(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Cartesian x-coordinates.
/// @param y     Cartesian y-coordinates.
/// @param z     Optional Cartesian z-coordinates (`Value()` for 2D polar).
/// @param outs  Output slice `[theta[, rho[, z]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void cart2pol(const Value &x, const Value &y, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @brief Typed multi-output @ref cart2pol returning `[theta, rho]` or `[theta, rho, z]`.
/// @tparam N  Output arity in `[1, 3]`.
/// @param x   Cartesian x-coordinates.
/// @param y   Cartesian y-coordinates.
/// @param z   Optional Cartesian z-coordinates (`Value()` for 2D polar).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> cart2pol(const Value &x, const Value &y, const Value &z = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::cart2pol(x, y, z, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Transform polar coordinates to 2D Cartesian (`pol2cart(theta, rho)`).
/// @param theta  Angular coordinates in radians.
/// @param rho    Radial coordinates.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API CartPair pol2cart(const Value &theta, const Value &rho, keel::Allocator *mr = nullptr);
/// @overload
/// @param theta  Angular coordinates in radians.
/// @param rho    Radial coordinates.
/// @param z      Cartesian z-coordinates.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API CartTriple pol2cart(const Value &theta, const Value &rho, const Value &z, keel::Allocator *mr = nullptr);
/// @overload
/// @param args  Positional coordinates `[theta, rho[, z]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value pol2cart(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @overload
/// @param theta  Angular coordinates in radians.
/// @param rho    Radial coordinates.
/// @param z      Optional z-coordinates (`Value()` for 2D polar).
/// @param outs   Output slice `[x[, y[, z]]]`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void pol2cart(const Value &theta, const Value &rho, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @brief Typed multi-output @ref pol2cart returning `[x, y]` or `[x, y, z]`.
/// @tparam N     Output arity in `[1, 3]`.
/// @param theta  Angular coordinates in radians.
/// @param rho    Radial coordinates.
/// @param z      Optional z-coordinates (`Value()` for 2D polar).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> pol2cart(const Value &theta, const Value &rho, const Value &z = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::pol2cart(theta, rho, z, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Transform Cartesian coordinates to spherical (`cart2sph(x, y, z)`).
/// @param x   Cartesian x-coordinates.
/// @param y   Cartesian y-coordinates.
/// @param z   Cartesian z-coordinates.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API SphTriple cart2sph(const Value &x, const Value &y, const Value &z, keel::Allocator *mr = nullptr);
/// @overload
/// @param args  Positional coordinates `[x, y, z]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cart2sph(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Cartesian x-coordinates.
/// @param y     Cartesian y-coordinates.
/// @param z     Cartesian z-coordinates.
/// @param outs  Output slice `[az[, el[, r]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void cart2sph(const Value &x, const Value &y, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @brief Typed multi-output @ref cart2sph returning `[az, el, r]`.
/// @tparam N  Output arity in `[1, 3]`.
/// @param x   Cartesian x-coordinates.
/// @param y   Cartesian y-coordinates.
/// @param z   Cartesian z-coordinates.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> cart2sph(const Value &x, const Value &y, const Value &z, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::cart2sph(x, y, z, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Transform spherical coordinates to Cartesian (`sph2cart(az, el, r)`).
/// @param az  Azimuth angle array in radians.
/// @param el  Elevation angle array in radians.
/// @param r   Radius array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API CartTriple sph2cart(const Value &az, const Value &el, const Value &r, keel::Allocator *mr = nullptr);
/// @overload
/// @param args  Positional coordinates `[az, el, r]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sph2cart(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @overload
/// @param az    Azimuth angle array in radians.
/// @param el    Elevation angle array in radians.
/// @param r     Radius array.
/// @param outs  Output slice `[x[, y[, z]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void sph2cart(const Value &az, const Value &el, const Value &r, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @brief Typed multi-output @ref sph2cart returning `[x, y, z]`.
/// @tparam N  Output arity in `[1, 3]`.
/// @param az  Azimuth angle array in radians.
/// @param el  Elevation angle array in radians.
/// @param r   Radius array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> sph2cart(const Value &az, const Value &el, const Value &r, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::sph2cart(az, el, r, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Elementwise natural exponential (`exp(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value exp(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Compute `exp(x) - 1` accurately near zero (`expm1(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value expm1(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise natural logarithm (`log(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value log(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise common logarithm (`log10(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value log10(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise base-2 logarithm (`log2(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value log2(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param outs  Output slice `[y]` or `[f, e]` mantissa and exponent.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void log2(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @brief Typed multi-output @ref log2 returning `[y]` or `[f, e]`.
/// @tparam N  Output arity in `[1, 2]`.
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> log2(const Value &x, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::log2(x, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}
/// @brief Compute `log(1 + x)` accurately near zero (`log1p(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value log1p(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Base-2 power (`pow2(x)`).
/// @param x   Exponent array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value pow2(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param f   Mantissa array.
/// @param e   Integer exponent array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value pow2(const Value &f, const Value &e, keel::Allocator *mr = nullptr);
/// @brief Elementwise square root (`sqrt(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sqrt(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Real-only square root throwing on negative entries (`realsqrt(x)`).
/// @param x   Non-negative real input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value realsqrt(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Real-only natural logarithm throwing on negative entries (`reallog(x)`).
/// @param x   Non-negative real input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value reallog(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise real cube root (`cbrt(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cbrt(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Real `n`-th root of `x` (`nthroot(x, n)`).
/// @param x   Input array.
/// @param n   Real root degree.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value nthroot(const Value &x, const Value &n, keel::Allocator *mr = nullptr);
/// @brief Square root of sum of squares avoiding overflow (`hypot(x, y)`).
/// @param x   First input array.
/// @param y   Second input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value hypot(const Value &x, const Value &y, keel::Allocator *mr = nullptr);
/// @brief Matrix/scalar power (`x ^ y`).
/// @param x   Base array.
/// @param y   Exponent array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value pow(const Value &x, const Value &y, keel::Allocator *mr = nullptr);
/// @brief Real-only elementwise power throwing on complex results (`realpow(x, y)`).
/// @param x   Base array.
/// @param y   Exponent array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value realpow(const Value &x, const Value &y, keel::Allocator *mr = nullptr);

/// @brief Real part of complex array (`real(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value real(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Imaginary part of complex array (`imag(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value imag(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise complex conjugate (`conj(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value conj(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Phase angle in radians (`angle(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value angle(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise absolute value / complex magnitude (`abs(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value abs(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Construct complex array with zero imaginary part (`complex(re)`).
/// @param re  Real part array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value complex(const Value &re, keel::Allocator *mr = nullptr);
/// @overload
/// @param re  Real part array.
/// @param im  Imaginary part array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value complex(const Value &re, const Value &im, keel::Allocator *mr = nullptr);
/// @brief Sort complex values into conjugate pairs (`cplxpair(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cplxpair(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param tol  Relative tolerance for conjugate matching.
/// @param dim  1-based dimension along which to pair (`0` for first non-singleton).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cplxpair(const Value &x, keel::f64 tol, keel::i32 dim = 0, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param tol  Tolerance scalar Value.
/// @param dim  Optional 1-based dimension scalar Value.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cplxpair(const Value &x, const Value &tol, const Value &dim = Value(), keel::Allocator *mr = nullptr);
/// @brief Signum function (`sign(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sign(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Unwrap phase angles in radians (`unwrap(p[, tol[, dim]])`).
/// @param p    Phase array in radians.
/// @param tol  Jump threshold (default `pi`).
/// @param dim  1-based dimension (`-1` for first non-singleton).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value unwrap(const Value &p, keel::f64 tol = keel::kPi, keel::i32 dim = -1, keel::Allocator *mr = nullptr);
/// @overload
/// @param p    Phase array in radians.
/// @param tol  Jump threshold scalar Value (`[]` for default `pi`).
/// @param dim  Optional 1-based dimension scalar Value.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value unwrap(const Value &p, const Value &tol, const Value &dim = Value(), keel::Allocator *mr = nullptr);
/// @brief Check whether array stores purely real values (`isreal(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isreal(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Round to nearest integer (`round(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value round(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param n     Number of decimals or significant digits.
/// @param type  Optional `"decimals"` or `"significant"` selector.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value round(const Value &x, const Value &n, const Value &type = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Optional rounding digits, mode flag, and `TieBreaker` Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value round(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
/// @brief Round to `n` decimals or significant digits (`roundN(x, n, significant)`).
/// @param x            Input array.
/// @param n            Digit count.
/// @param significant  True for significant digits, false for decimal places.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value roundN(const Value &x, keel::i32 n, bool significant = false, keel::Allocator *mr = nullptr);
/// @brief Round toward negative infinity (`floor(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value floor(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Round toward positive infinity (`ceil(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ceil(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Round toward zero (`fix(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value fix(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Positive part `max(x, 0)` (`subplus(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value subplus(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Remainder after floored division (`mod(x, y)`).
/// @param x   Dividend array.
/// @param y   Divisor array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value mod(const Value &x, const Value &y, keel::Allocator *mr = nullptr);
/// @brief Remainder after truncated division (`rem(x, y)`).
/// @param x   Dividend array.
/// @param y   Divisor array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value rem(const Value &x, const Value &y, keel::Allocator *mr = nullptr);

// ── Elementwise Operators & Bitwise Math ────────────────────────────────────

/// @brief Elementwise addition (`a + b`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value plus(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise subtraction (`a - b`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value minus(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise multiplication (`a .* b`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value times(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise right division (`a ./ b`).
/// @param a   Numerator array.
/// @param b   Denominator array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value rdivide(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise left division (`a .\ b`).
/// @param a   Denominator array.
/// @param b   Numerator array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ldivide(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise power (`a .^ b`).
/// @param a   Base array.
/// @param b   Exponent array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value elementPower(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Array power (`power(a, b)`).
/// @param a   Base array.
/// @param b   Exponent array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value power(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Integer division with rounding option (`idivide(a, b[, mode])`).
/// @param a     Dividend integer/double array.
/// @param b     Divisor scalar/array.
/// @param mode  Rounding option (`"fix"`, `"floor"`, `"ceil"`, `"round"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value idivide(const Value &a, const Value &b, keel::StringRef mode = "fix", keel::Allocator *mr = nullptr);
/// @overload
/// @param a    Dividend array.
/// @param b    Divisor array.
/// @param opt  Rounding mode Value.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value idivide(const Value &a, const Value &b, const Value &opt, keel::Allocator *mr = nullptr);

/// @brief Unary plus (`+a`).
/// @param a   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value uplus(const Value &a, keel::Allocator *mr = nullptr);
/// @brief Unary negation (`-a`).
/// @param a   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value uminus(const Value &a, keel::Allocator *mr = nullptr);
/// @brief Non-conjugate transpose (`a.'`).
/// @param a   Input 2D array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value transposeNC(const Value &a, keel::Allocator *mr = nullptr);
/// @brief Non-conjugate transpose alias (`transpose(a)`).
/// @param a   Input 2D array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value transpose(const Value &a, keel::Allocator *mr = nullptr) { return transposeNC(a, mr); }
/// @brief Complex conjugate transpose (`a'`).
/// @param a   Input 2D array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ctranspose(const Value &a, keel::Allocator *mr = nullptr);

/// @brief Elementwise equality (`a == b`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value eq(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise inequality (`a ~= b`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ne(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise less-than (`a < b`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value lt(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise less-or-equal (`a <= b`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value le(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise greater-than (`a > b`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value gt(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise greater-or-equal (`a >= b`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ge(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise logical AND (`a & b`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value logical_and(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise logical OR (`a | b`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value logical_or(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise logical NOT (`~a`).
/// @param a   Input operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value logical_not(const Value &a, keel::Allocator *mr = nullptr);
/// @brief Elementwise logical XOR (`xor(a, b)`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value logical_xor(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @brief Elementwise logical AND alias (`and(a, b)`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value logicalAnd(const Value &a, const Value &b, keel::Allocator *mr = nullptr) { return logical_and(a, b, mr); }
/// @brief Elementwise logical OR alias (`or(a, b)`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value logicalOr(const Value &a, const Value &b, keel::Allocator *mr = nullptr) { return logical_or(a, b, mr); }
/// @brief Elementwise logical NOT alias (`not(a)`).
/// @param a   Input operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value logicalNot(const Value &a, keel::Allocator *mr = nullptr) { return logical_not(a, mr); }
/// @brief Elementwise logical XOR alias (`xor(a, b)`).
/// @param a   Left operand.
/// @param b   Right operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value logicalXor(const Value &a, const Value &b, keel::Allocator *mr = nullptr) { return logical_xor(a, b, mr); }

/// @brief Bitwise AND (`bitand(a, b)`).
/// @param a   First integer/double operand.
/// @param b   Second integer/double operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitand_(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @overload
/// @param a            First operand.
/// @param b            Second operand.
/// @param assumedType  Optional assumed integer class name.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitand_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr = nullptr);
/// @brief Bitwise OR (`bitor(a, b)`).
/// @param a   First operand.
/// @param b   Second operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitor_(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @overload
/// @param a            First operand.
/// @param b            Second operand.
/// @param assumedType  Optional assumed integer class name.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitor_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr = nullptr);
/// @brief Bitwise XOR (`bitxor(a, b)`).
/// @param a   First operand.
/// @param b   Second operand.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitxor_(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @overload
/// @param a            First operand.
/// @param b            Second operand.
/// @param assumedType  Optional assumed integer class name.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitxor_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr = nullptr);
/// @brief Bitwise shift (`bitshift(a, k)`).
/// @param a   Input integer/double array.
/// @param k   Shift count (positive left, negative right).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitshift(const Value &a, const Value &k, keel::Allocator *mr = nullptr);
/// @overload
/// @param a            Input array.
/// @param k            Shift count.
/// @param assumedType  Optional assumed integer class name.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitshift(const Value &a, const Value &k, const Value &assumedType, keel::Allocator *mr = nullptr);
/// @brief Bitwise complement (`bitcmp(a[, width])`).
/// @param a      Input integer/double array.
/// @param width  Assumed bit width when `a` is floating-point (default `64`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitcmp(const Value &a, keel::i32 width = 64, keel::Allocator *mr = nullptr);
/// @overload
/// @param a                   Input array.
/// @param assumedTypeOrWidth  Assumed integer class name or scalar bit width.
/// @param mr                  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitcmp(const Value &a, const Value &assumedTypeOrWidth, keel::Allocator *mr = nullptr);
/// @brief Set bit at 1-based position `n` (`bitset(a, n[, val])`).
/// @param a    Input array.
/// @param n    1-based bit index.
/// @param val  Optional bit value (`0` or `1`, default `1`).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitset(const Value &a, const Value &n, const Value &val = Value(), keel::Allocator *mr = nullptr);
/// @overload
/// @param a            Input array.
/// @param n            1-based bit index.
/// @param val          Bit value (`0` or `1`).
/// @param assumedType  Assumed integer class name.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitset(const Value &a, const Value &n, const Value &val, const Value &assumedType, keel::Allocator *mr = nullptr);
/// @brief Get bit at 1-based position `n` (`bitget(a, n)`).
/// @param a   Input array.
/// @param n   1-based bit index.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitget(const Value &a, const Value &n, keel::Allocator *mr = nullptr);
/// @overload
/// @param a            Input array.
/// @param n            1-based bit index.
/// @param assumedType  Assumed integer class name.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bitget(const Value &a, const Value &n, const Value &assumedType, keel::Allocator *mr = nullptr);
/// @brief Elementwise binary function with implicit singleton expansion (`bsxfun(op, a, b)`).
/// @param op  Builtin binary operator name.
/// @param a   Left array.
/// @param b   Right array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bsxfun(keel::StringRef op, const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @overload
/// @param fn   Function handle or operator name.
/// @param a    Left array.
/// @param b    Right array.
/// @param ctx  Plugin execution context for function-handle callbacks.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value bsxfun(const Value &fn, const Value &a, const Value &b, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

// ── Reductions, Scans, Grids & Random Generators ────────────────────────────

/// @brief Sum of array elements (`sum(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sum(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based reduction dimension (`0` for first non-singleton).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sum(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Trailing dimension/type/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sum(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Product of array elements (`prod(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value prod(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based reduction dimension.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value prod(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Trailing dimension/type/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value prod(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Arithmetic mean of array elements (`mean(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value mean(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based reduction dimension.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value mean(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Trailing dimension/type/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value mean(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Maximum element and 1-based index (`max(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> max(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based dimension.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> max(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);
/// @overload
/// @param a   First input array.
/// @param b   Second input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value max(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @overload
/// @param a     First input array.
/// @param opts  Comparison/dimension/nanflag options.
/// @param outs  Output slice `[M[, I]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void max(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a     First input array.
/// @param opts  Comparison/dimension/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value max(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::max(a, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref max returning `[M]` or `[M, I]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param a     Input array.
/// @param opts  Comparison/dimension/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> max(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::max(a, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Minimum element and 1-based index (`min(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> min(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based dimension.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> min(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);
/// @overload
/// @param a   First input array.
/// @param b   Second input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value min(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @overload
/// @param a     First input array.
/// @param opts  Comparison/dimension/nanflag options.
/// @param outs  Output slice `[M[, I]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void min(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param a     First input array.
/// @param opts  Comparison/dimension/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value min(const Value &a, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::min(a, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref min returning `[M]` or `[M, I]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param a     Input array.
/// @param opts  Comparison/dimension/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> min(const Value &a, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::min(a, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Minimum and maximum values simultaneously (`bounds(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> bounds(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based dimension.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> bounds(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Trailing dimension/nanflag options.
/// @param outs  Output slice `[S[, L]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void bounds(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Trailing dimension/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value bounds(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::bounds(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref bounds returning `[S]` or `[S, L]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param x     Input array.
/// @param opts  Trailing dimension/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> bounds(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::bounds(x, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Cumulative sum (`cumsum(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cumsum(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based dimension.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cumsum(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Trailing dimension/direction/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cumsum(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Cumulative product (`cumprod(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cumprod(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based dimension.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cumprod(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Trailing dimension/direction/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cumprod(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Cumulative maximum (`cummax(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cummax(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based dimension.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cummax(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Trailing dimension/direction/nanflag options.
/// @param outs  Output slice `[M[, I]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void cummax(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Trailing dimension/direction/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value cummax(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::cummax(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref cummax returning `[M]` or `[M, I]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param x     Input array.
/// @param opts  Trailing dimension/direction/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> cummax(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::cummax(x, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Cumulative minimum (`cummin(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cummin(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based dimension.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cummin(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Trailing dimension/direction/nanflag options.
/// @param outs  Output slice `[M[, I]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void cummin(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Trailing dimension/direction/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value cummin(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::cummin(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref cummin returning `[M]` or `[M, I]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param x     Input array.
/// @param opts  Trailing dimension/direction/nanflag options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> cummin(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::cummin(x, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief First-order discrete difference (`diff(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value diff(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param n    Difference order.
/// @param dim  1-based dimension (`0` for first non-singleton).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value diff(const Value &x, keel::i32 n, keel::i32 dim = 0, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Trailing `[n[, dim]]` options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value diff(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Test whether any elements are nonzero (`anyOf(x[, dim])`).
/// @param x    Input array.
/// @param dim  1-based dimension (`0` for first non-singleton).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value anyOf(const Value &x, keel::i32 dim = 0, keel::Allocator *mr = nullptr);
/// @brief Test whether all elements are nonzero (`allOf(x[, dim])`).
/// @param x    Input array.
/// @param dim  1-based dimension (`0` for first non-singleton).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value allOf(const Value &x, keel::i32 dim = 0, keel::Allocator *mr = nullptr);
/// @brief Options-aware `any(x[, dim])`.
/// @param x     Input array.
/// @param opts  Optional dimension or `"all"` option.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value any(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @brief Options-aware `all(x[, dim])`.
/// @param x     Input array.
/// @param opts  Optional dimension or `"all"` option.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value all(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Linearly spaced vector (`linspace(a, b[, n])`).
/// @param a   Start endpoint.
/// @param b   End endpoint.
/// @param n   Number of points (default `100`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value linspace(keel::f64 a, keel::f64 b, keel::usize n = 100u, keel::Allocator *mr = nullptr);
/// @overload
/// @param d1  Start endpoint Value.
/// @param d2  End endpoint Value.
/// @param n   Optional point count Value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value linspace(const Value &d1, const Value &d2, const Value &n = Value(), keel::Allocator *mr = nullptr);
/// @brief Logarithmically spaced vector (`logspace(a, b[, n])`).
/// @param a   Start base-10 exponent.
/// @param b   End base-10 exponent.
/// @param n   Number of points (default `50`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value logspace(keel::f64 a, keel::f64 b, keel::usize n = 50u, keel::Allocator *mr = nullptr);
/// @overload
/// @param d1  Start exponent Value.
/// @param d2  End exponent Value.
/// @param n   Optional point count Value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value logspace(const Value &d1, const Value &d2, const Value &n = Value(), keel::Allocator *mr = nullptr);

/// @brief 2D grid from single vector (`meshgrid(x)`).
/// @param x   Grid vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> meshgrid(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x   X-grid vector.
/// @param y   Y-grid vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> meshgrid(const Value &x, const Value &y, keel::Allocator *mr = nullptr);
/// @overload
/// @param x   X-grid vector.
/// @param y   Y-grid vector.
/// @param z   Z-grid vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value, Value> meshgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     X-grid vector.
/// @param y     Optional Y-grid vector.
/// @param z     Optional Z-grid vector.
/// @param outs  Output slice `[X[, Y[, Z]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void meshgrid(const Value &x, const Value &y, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     X-grid vector.
/// @param more  Optional `[y[, z]]` grid vectors.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value meshgrid(const Value &x, keel::ArrayRef<Value> more, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::meshgrid(x, more.size() >= 1u ? more[0] : Value(), more.size() >= 2u ? more[1] : Value(), keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref meshgrid returning `[X, Y]` or `[X, Y, Z]`.
/// @tparam N  Output arity in `[1, 3]`.
/// @param x   X-grid vector.
/// @param y   Optional Y-grid vector.
/// @param z   Optional Z-grid vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> meshgrid(const Value &x, const Value &y = Value(), const Value &z = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::meshgrid(x, y, z, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief 2D N-D grid (`ndgrid(x, y)`).
/// @param x   First coordinate vector.
/// @param y   Second coordinate vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> ndgrid(const Value &x, const Value &y, keel::Allocator *mr = nullptr);
/// @overload
/// @param x   First coordinate vector.
/// @param y   Second coordinate vector.
/// @param z   Third coordinate vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value, Value> ndgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr = nullptr);
/// @overload
/// @param x0    First grid vector.
/// @param more  Remaining grid vectors.
/// @param outs  Output slice `[X1, X2, ...]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void ndgrid(const Value &x0, keel::ArrayRef<Value> more, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x0    First grid vector.
/// @param more  Remaining grid vectors.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value ndgrid(const Value &x0, keel::ArrayRef<Value> more = {}, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::ndgrid(x0, more, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref ndgrid returning N-D grid arrays.
/// @tparam N    Output arity in `[1, 32]`.
/// @param x0    First grid vector.
/// @param more  Remaining grid vectors.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 32u)
[[nodiscard]] inline ValueOut<N> ndgrid(const Value &x0, keel::ArrayRef<Value> more = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::ndgrid(x0, more, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Uniform random matrix in `(0, 1)` (`rand(rng, rows, cols[, pages])`).
/// @param rng    RNG state context.
/// @param rows   Row count.
/// @param cols   Column count (default `1`).
/// @param pages  Page count (`0` for 2D).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value rand(RngContext &rng, keel::usize rows, keel::usize cols = 1u, keel::usize pages = 0u, keel::Allocator *mr = nullptr);
/// @overload
/// @param opts    Dimension and type/stream options.
/// @param rngCtx  RNG state context pointer (`nullptr` falls back to default).
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value rand(keel::ArrayRef<Value> opts, RngContext *rngCtx = nullptr, keel::Allocator *mr = nullptr);
/// @brief Uniform random N-D tensor (`randND(rng, dims)`).
/// @param rng   RNG state context.
/// @param dims  Extent array.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value randND(RngContext &rng, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr = nullptr);
/// @brief Standard normal random matrix (`randn(rng, rows, cols[, pages])`).
/// @param rng    RNG state context.
/// @param rows   Row count.
/// @param cols   Column count (default `1`).
/// @param pages  Page count (`0` for 2D).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value randn(RngContext &rng, keel::usize rows, keel::usize cols = 1u, keel::usize pages = 0u, keel::Allocator *mr = nullptr);
/// @overload
/// @param opts    Dimension and type/stream options.
/// @param rngCtx  RNG state context pointer.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value randn(keel::ArrayRef<Value> opts, RngContext *rngCtx = nullptr, keel::Allocator *mr = nullptr);
/// @brief Standard normal random N-D tensor (`randnND(rng, dims)`).
/// @param rng   RNG state context.
/// @param dims  Extent array.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value randnND(RngContext &rng, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr = nullptr);
/// @brief Uniform random scalar integer in `[1, imax]` (`randi(rng, imax)`).
/// @param rng   RNG state context.
/// @param imax  Inclusive upper bound.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value randi(RngContext &rng, keel::i64 imax, keel::Allocator *mr = nullptr);
/// @overload
/// @param rng    RNG state context.
/// @param imax   Inclusive upper bound.
/// @param rows   Row count.
/// @param cols   Column count.
/// @param pages  Page count (`0` for 2D).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value randi(RngContext &rng, keel::i64 imax, keel::usize rows, keel::usize cols, keel::usize pages = 0u, keel::Allocator *mr = nullptr);
/// @overload
/// @param rng    RNG state context.
/// @param imin   Inclusive lower bound.
/// @param imax   Inclusive upper bound.
/// @param rows   Row count.
/// @param cols   Column count.
/// @param pages  Page count (`0` for 2D).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value randi(RngContext &rng, keel::i64 imin, keel::i64 imax, keel::usize rows, keel::usize cols, keel::usize pages = 0u, keel::Allocator *mr = nullptr);
/// @overload
/// @param opts    Bounds, size, and class options.
/// @param rngCtx  RNG state context pointer.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value randi(keel::ArrayRef<Value> opts, RngContext *rngCtx = nullptr, keel::Allocator *mr = nullptr);
/// @brief Random permutation of `1:n` (`randperm(rng, n)`).
/// @param rng  RNG state context.
/// @param n    Upper bound integer.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value randperm(RngContext &rng, keel::usize n, keel::Allocator *mr = nullptr);
/// @overload
/// @param rng  RNG state context.
/// @param n    Upper bound integer.
/// @param k    Sample count (`k <= n`).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value randperm(RngContext &rng, keel::usize n, keel::usize k, keel::Allocator *mr = nullptr);
/// @overload
/// @param opts    Inputs `[n[, k]]`.
/// @param rngCtx  RNG state context pointer.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value randperm(keel::ArrayRef<Value> opts, RngContext *rngCtx = nullptr, keel::Allocator *mr = nullptr);
/// @brief Query or seed random number generator (`rng(...)`).
/// @param seedOrMode  Optional seed integer, `"default"`, `"shuffle"`, or state struct (`Value()` to query).
/// @param opts        Optional generator type option.
/// @param rngCtx      RNG state context pointer.
/// @param outs        Output slice `[previousState]`.
/// @param mr          Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void rng(const Value &seedOrMode, keel::ArrayRef<Value> opts, RngContext *rngCtx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param seedOrMode  Optional seed/mode Value.
/// @param opts        Optional generator type option.
/// @param rngCtx      RNG state context pointer.
/// @param mr          Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value rng(const Value &seedOrMode = Value(), keel::ArrayRef<Value> opts = {}, RngContext *rngCtx = nullptr, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::rng(seedOrMode, opts, rngCtx, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed single-output @ref rng returning `[state]`.
/// @tparam N          Output arity (`1`).
/// @param seedOrMode  Optional seed/mode Value.
/// @param opts        Optional generator type option.
/// @param rngCtx      RNG state context pointer.
/// @param mr          Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N == 1u)
[[nodiscard]] inline ValueOut<N> rng(const Value &seedOrMode = Value(), keel::ArrayRef<Value> opts = {}, RngContext *rngCtx = nullptr, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::rng(seedOrMode, opts, rngCtx, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}
/// @brief Uniform random numbers in `[-1, 1]` (`rands(...)`).
/// @param opts    Size arguments.
/// @param rngCtx  RNG state context pointer.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value rands(keel::ArrayRef<Value> opts, RngContext *rngCtx = nullptr, keel::Allocator *mr = nullptr);

// ── Datatypes, Predicates, Limits & Struct Fields ───────────────────────────

/// @brief Convert to double precision (`double(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value toDouble(const Value &x = Value{}, keel::Allocator *mr = nullptr);
/// @brief Convert to single precision (`single(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value single(const Value &x = Value{}, keel::Allocator *mr = nullptr);
/// @brief Convert to signed 8-bit integer (`int8(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value int8(const Value &x = Value{}, keel::Allocator *mr = nullptr);
/// @brief Convert to signed 16-bit integer (`int16(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value int16(const Value &x = Value{}, keel::Allocator *mr = nullptr);
/// @brief Convert to signed 32-bit integer (`int32(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value int32(const Value &x = Value{}, keel::Allocator *mr = nullptr);
/// @brief Convert to signed 64-bit integer (`int64(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value int64(const Value &x = Value{}, keel::Allocator *mr = nullptr);
/// @brief Convert to unsigned 8-bit integer (`uint8(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value uint8(const Value &x = Value{}, keel::Allocator *mr = nullptr);
/// @brief Convert to unsigned 16-bit integer (`uint16(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value uint16(const Value &x = Value{}, keel::Allocator *mr = nullptr);
/// @brief Convert to unsigned 32-bit integer (`uint32(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value uint32(const Value &x = Value{}, keel::Allocator *mr = nullptr);
/// @brief Convert to unsigned 64-bit integer (`uint64(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value uint64(const Value &x = Value{}, keel::Allocator *mr = nullptr);
/// @brief Convert to logical array (`logical(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value logical(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Convert to character array (`char(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value toChar(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Convert to string array (`string(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value toString(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Alias for @ref toString avoiding member name collision.
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value toStringValue(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Convert argument list to string scalar or string array (`string(...)`).
/// @param args  Input values.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value string(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @brief Convert inputs to character matrix (`char(x, ...)`).
/// @param x     Primary input.
/// @param opts  Additional rows.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value charArray(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);
/// @brief Vertically concatenate non-empty text arguments (`strvcat(...)`).
/// @param args  Input text arrays.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value strvcat(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @brief Cast value to named target class (`cast(v, targetType)`).
/// @param v           Input value.
/// @param targetType  Target class name.
/// @param mr          Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cast(const Value &v, keel::StringRef targetType, keel::Allocator *mr = nullptr);
/// @overload
/// @param v             Input value.
/// @param targetOrLike  Class name or `"like"` tag.
/// @param proto         Prototype value when using `"like"`.
/// @param mr            Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cast(const Value &v, const Value &targetOrLike, const Value &proto = Value{}, keel::Allocator *mr = nullptr);
/// @brief Reverse byte ordering of elements (`swapbytes(x)`).
/// @param x   Input numeric array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value swapbytes(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Reinterpret bit representation without changing bytes (`typecast(x, datatype)`).
/// @param x         Input numeric vector/scalar.
/// @param datatype  Target numeric class name.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value typecast(const Value &x, keel::StringRef datatype, keel::Allocator *mr = nullptr);
/// @overload
/// @param x         Input numeric vector/scalar.
/// @param datatype  Target class name Value.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value typecast(const Value &x, const Value &datatype, keel::Allocator *mr = nullptr);

/// @brief True if `v` is a cell array.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value iscell(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `v` is a struct array.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isstruct(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `v` is a numeric array.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isnumeric(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `v` is a floating-point array.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isfloat(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `v` is an integer-class array.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isinteger(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `v` is a logical array.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value islogical(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `v` is a char array.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ischar(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `v` is a string array.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isstring(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `x` is single precision.
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value issingle(const Value &x, keel::Allocator *mr = nullptr);
/// @brief True if `x` is a sparse matrix.
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value issparse(const Value &x, keel::Allocator *mr = nullptr);
/// @brief True if `v` is empty.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isempty(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `v` is a `1x1` scalar.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isscalar(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `v` is a 1D vector.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isvector(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `v` is a `1xN` row vector.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isrow(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `v` is an `Nx1` column vector.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value iscolumn(const Value &v, keel::Allocator *mr = nullptr);
/// @brief True if `v` is a 2D matrix.
/// @param v   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ismatrix(const Value &v, keel::Allocator *mr = nullptr);
/// @brief Elementwise NaN test (`isnan(v)`).
/// @param v   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isnan(const Value &v, keel::Allocator *mr = nullptr);
/// @brief Elementwise infinity test (`isinf(v)`).
/// @param v   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isinf(const Value &v, keel::Allocator *mr = nullptr);
/// @brief Elementwise finiteness test (`isfinite(v)`).
/// @param v   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isfinite(const Value &v, keel::Allocator *mr = nullptr);
/// @brief Scalar true if all elements are finite (`allfinite(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value allfinite(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Scalar true if any element is NaN (`anynan(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value anynan(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Elementwise missing-value mask (`ismissing(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ismissing(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input array.
/// @param indicator  Missing indicator values.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ismissing(const Value &x, const Value &indicator, keel::Allocator *mr = nullptr);
/// @brief Replace indicator entries with standard missing values (`standardizeMissing(x, indicator)`).
/// @param x          Input array.
/// @param indicator  Missing indicator values.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value standardizeMissing(const Value &x, const Value &indicator, keel::Allocator *mr = nullptr);
/// @brief Scalar true if any element is missing (`anymissing(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value anymissing(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Test whether array is sorted (`issorted(x[, mode])`).
/// @param x     Input array.
/// @param mode  Optional sort direction (`"ascend"`, `"descend"`, `"strictascend"`, `"monotonic"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value issorted(const Value &x, const Value &mode = Value::Empty, keel::Allocator *mr = nullptr);
/// @brief Test whether matrix rows are sorted (`issortedrows(x)`).
/// @param x   Input 2D matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value issortedrows(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Test whether elements are uniformly spaced (`[tf, step] = isuniform(x)`).
/// @param x     Input vector.
/// @param outs  Output slice receiving `[tf]` or `[tf, step]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void isuniform(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x   Input vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Logical scalar `true` when uniformly spaced.
[[nodiscard]] inline Value isuniform(const Value &x, keel::Allocator *mr = nullptr)
{ Value out; isuniform(x, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }
/// @brief Typed multi-output @ref isuniform returning `[tf]` or `[tf, step]`.
/// @tparam N  Output arity in `[1, 2]`.
/// @param x   Input vector.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Structured tuple `{tf[, step]}`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> isuniform(const Value &x, keel::Allocator *mr = nullptr)
{ Value buf[N]; isuniform(x, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf); }
/// @brief Return class name of value (`class(x)`).
/// @param x   Input value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value classOf(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Recursive structural value equality check (`valuesEqual(a, b[, nanEqual])`).
/// @param a         First value.
/// @param b         Second value.
/// @param nanEqual  True to treat matching NaNs as equal.
/// @param mr        Memory resource for scratch allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API bool valuesEqual(const Value &a, const Value &b, bool nanEqual = false, keel::Allocator *mr = nullptr);
/// @brief Equality predicate (`isequal(a, b)`).
/// @param a   First value.
/// @param b   Second value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isequal(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @overload
/// @param args  List of two or more values to compare.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isequal(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @brief NaN-equal equality predicate (`isequaln(a, b)`).
/// @param a   First value.
/// @param b   Second value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isequaln(const Value &a, const Value &b, keel::Allocator *mr = nullptr);
/// @overload
/// @param args  List of two or more values to compare.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isequaln(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// @brief Floating-point relative accuracy for `1.0` (`eps()`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value eps(keel::Allocator *mr = nullptr);
/// @overload
/// @param className  Floating-point class name (`"double"` or `"single"`).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value eps(keel::StringRef className, keel::Allocator *mr = nullptr);
/// @overload
/// @param x   Input numeric array or class name Value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value eps(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x      Option tag (`"like"`).
/// @param proto  Prototype array whose floating-point class matches the result.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value eps(const Value &x, const Value &proto, keel::Allocator *mr = nullptr);
/// @brief Smallest positive normalized floating-point value (`realmin([className])`).
/// @param className  Floating-point class name (default `"double"`).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value realmin(keel::StringRef className = "double", keel::Allocator *mr = nullptr);
/// @overload
/// @param t   Optional class name Value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value realmin(const Value &t, keel::Allocator *mr = nullptr);
/// @overload
/// @param t      Option tag (`"like"`).
/// @param proto  Prototype floating-point array.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value realmin(const Value &t, const Value &proto, keel::Allocator *mr = nullptr);
/// @brief Largest finite floating-point value (`realmax([className])`).
/// @param className  Floating-point class name (default `"double"`).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value realmax(keel::StringRef className = "double", keel::Allocator *mr = nullptr);
/// @overload
/// @param t   Optional class name Value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value realmax(const Value &t, keel::Allocator *mr = nullptr);
/// @overload
/// @param t      Option tag (`"like"`).
/// @param proto  Prototype floating-point array.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value realmax(const Value &t, const Value &proto, keel::Allocator *mr = nullptr);
/// @brief Smallest value of integer class (`intmin([className])`).
/// @param className  Integer class name (default `"int32"`).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value intmin(keel::StringRef className = "int32", keel::Allocator *mr = nullptr);
/// @overload
/// @param t   Optional integer class name Value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value intmin(const Value &t, keel::Allocator *mr = nullptr);
/// @overload
/// @param t      Option tag (`"like"`).
/// @param proto  Prototype integer array.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value intmin(const Value &t, const Value &proto, keel::Allocator *mr = nullptr);
/// @brief Largest value of integer class (`intmax([className])`).
/// @param className  Integer class name (default `"int32"`).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value intmax(keel::StringRef className = "int32", keel::Allocator *mr = nullptr);
/// @overload
/// @param t   Optional integer class name Value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value intmax(const Value &t, keel::Allocator *mr = nullptr);
/// @overload
/// @param t      Option tag (`"like"`).
/// @param proto  Prototype integer array.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value intmax(const Value &t, const Value &proto, keel::Allocator *mr = nullptr);
/// @brief Largest consecutive floating-point integer (`flintmax([className])`).
/// @param className  Floating-point class name (default `"double"`).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value flintmax(keel::StringRef className = "double", keel::Allocator *mr = nullptr);
/// @overload
/// @param t   Optional class name Value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value flintmax(const Value &t, keel::Allocator *mr = nullptr);
/// @overload
/// @param t      Option tag (`"like"`).
/// @param proto  Prototype floating-point array.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value flintmax(const Value &t, const Value &proto, keel::Allocator *mr = nullptr);

/// @brief Test whether structure contains field (`isfield(s, field)`).
/// @param s      Structure array.
/// @param field  Field name.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isfield(const Value &s, keel::StringRef field, keel::Allocator *mr = nullptr);
/// @overload
/// @param s      Structure array.
/// @param field  Field name or cellstr Value.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value isfield(const Value &s, const Value &field, keel::Allocator *mr = nullptr);
/// @brief Extract field from structure (`getfield(s, field)`).
/// @param s      Scalar structure.
/// @param field  Field name.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value getfield(const Value &s, keel::StringRef field, keel::Allocator *mr = nullptr);
/// @overload
/// @param s      Scalar structure.
/// @param field  Field name Value.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value getfield(const Value &s, const Value &field, keel::Allocator *mr = nullptr);
/// @brief Return copy of structure with field assigned (`setfield(s, field, val)`).
/// @param s      Input structure or empty.
/// @param field  Field name.
/// @param val    Value to store.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value setfield(const Value &s, keel::StringRef field, const Value &val, keel::Allocator *mr = nullptr);
/// @overload
/// @param s      Input structure or empty.
/// @param field  Field name Value.
/// @param val    Value to store.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value setfield(const Value &s, const Value &field, const Value &val, keel::Allocator *mr = nullptr);
/// @brief Remove field from structure (`rmfield(s, field)`).
/// @param s      Input structure array.
/// @param field  Field name.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value rmfield(const Value &s, keel::StringRef field, keel::Allocator *mr = nullptr);
/// @overload
/// @param s      Input structure array.
/// @param field  Field name or cellstr Value.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value rmfield(const Value &s, const Value &field, keel::Allocator *mr = nullptr);
/// @brief Validate array class and attributes (`validateattributes(val, classes, attrs, ...)`).
/// @param val      Input value to validate.
/// @param classes  Allowed class list.
/// @param attrs    Required attributes list.
/// @param arg4     Optional function name or argument position.
/// @param arg5     Optional variable name or function name.
/// @param arg6     Optional argument position.
/// @param mr       Memory resource for scratch allocation (`nullptr` for process default).
NUMKIT_MATH_API void validateattributes(const Value &val, const Value &classes, const Value &attrs,
                                        const Value &arg4 = Value{}, const Value &arg5 = Value{}, const Value &arg6 = Value{},
                                        keel::Allocator *mr = nullptr);

// ── Elementary Matrices, Shapes, Sorting, Find & Sparse Builders ────────────

/// @brief Create zero-filled matrix or 3D array (`zeros(rows, cols[, pages])`).
/// @param rows   Row count.
/// @param cols   Column count.
/// @param pages  Page count (`0` for 2D).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value zeros(keel::usize rows, keel::usize cols, keel::usize pages = 0u, keel::Allocator *mr = nullptr);
/// @brief Create zero-filled N-D tensor (`zerosND(dims, nDims)`).
/// @param dims   Extent array.
/// @param nDims  Rank.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value zerosND(const keel::usize *dims, keel::usize nDims, keel::Allocator *mr = nullptr);
/// @overload
/// @param args  Size and type/`"like"` arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value zeros(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// @brief Create one-filled matrix or 3D array (`ones(rows, cols[, pages])`).
/// @param rows   Row count.
/// @param cols   Column count.
/// @param pages  Page count (`0` for 2D).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ones(keel::usize rows, keel::usize cols, keel::usize pages = 0u, keel::Allocator *mr = nullptr);
/// @brief Create one-filled N-D tensor (`onesND(dims, nDims)`).
/// @param dims   Extent array.
/// @param nDims  Rank.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value onesND(const keel::usize *dims, keel::usize nDims, keel::Allocator *mr = nullptr);
/// @overload
/// @param args  Size and type/`"like"` arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ones(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// @brief Identity matrix (`eye(rows, cols)`).
/// @param rows  Row count.
/// @param cols  Column count.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value eye(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr);
/// @overload
/// @param args  Size and type/`"like"` arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value eye(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @brief Logical true array (`true(...)`).
/// @param args  Size and `"like"` arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value trueArray(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @brief Logical false array (`false(...)`).
/// @param args  Size and `"like"` arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value falseArray(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @brief NaN array (`NaN(...)`).
/// @param args  Size and type/`"like"` arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value nanArray(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @brief Infinity array (`Inf(...)`).
/// @param args  Size and type/`"like"` arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value infArray(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @brief Colon vector generator (`colon(j, [d,] k)`).
/// @param args  2 or 3 range arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value colon(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// @brief Array dimensions vector (`size(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value size(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based dimension.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value size(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param dim   Optional 1-based dimension scalar/vector (`Value()` for all).
/// @param outs  Output slice `[d1, d2, ...]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void size(const Value &x, const Value &dim, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based dimension scalar/vector.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value size(const Value &x, const Value &dim, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::size(x, dim, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref size returning `[d1, ..., dN]`.
/// @tparam N   Output arity in `[1, 32]`.
/// @param x    Input array.
/// @param dim  Optional 1-based dimension (`Value()` for all).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 32u)
[[nodiscard]] inline ValueOut<N> size(const Value &x, const Value &dim = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::size(x, dim, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}
/// @brief Two-element row/column extent pair (`sizePair(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> sizePair(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Largest array dimension length (`length(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value length(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Total number of elements (`numel(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value numel(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Number of array dimensions (`ndims(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ndims(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Reshape array (`reshape(x, rows, cols[, pages])`).
/// @param x      Input array.
/// @param rows   Target rows.
/// @param cols   Target columns.
/// @param pages  Target pages (`0` for 2D).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value reshape(const Value &x, keel::usize rows, keel::usize cols, keel::usize pages = 0u, keel::Allocator *mr = nullptr);
/// @brief Reshape array to N-D extents (`reshapeND(x, dims)`).
/// @param x     Input array.
/// @param dims  Target extents.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value reshapeND(const Value &x, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param dims  Target extents.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value reshape(const Value &x, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr = nullptr);
/// @overload
/// @param x         Input array.
/// @param dim1      First size or size vector.
/// @param moreDims  Additional dimension arguments or `[]` placeholder.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value reshape(const Value &x, const Value &dim1, keel::ArrayRef<Value> moreDims, keel::Allocator *mr = nullptr);
/// @brief Remove dimensions of length 1 (`squeeze(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value squeeze(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Shift array dimensions (`shiftdim(x[, n])`).
/// @param x   Input array.
/// @param n   Shift count (`0` removes leading singletons).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value shiftdim(const Value &x, keel::i32 n = 0, keel::Allocator *mr = nullptr);
/// @brief Remove leading singletons and return dropped count (`shiftdimAuto(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API ShiftDimAuto shiftdimAuto(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param n     Optional shift scalar (`Value()` removes leading singletons).
/// @param outs  Output slice `[B[, nshifts]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void shiftdim(const Value &x, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x   Input array.
/// @param n   Shift scalar Value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value shiftdim(const Value &x, const Value &n, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::shiftdim(x, n, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref shiftdim returning `[B]` or `[B, nshifts]`.
/// @tparam N  Output arity in `[1, 2]`.
/// @param x   Input array.
/// @param n   Optional shift scalar (`Value()` removes leading singletons).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> shiftdim(const Value &x, const Value &n = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::shiftdim(x, n, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Permute array dimensions (`permute(x, order)`).
/// @param x      Input array.
/// @param order  1-based permutation vector.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value permute(const Value &x, keel::ArrayRef<keel::i32> order, keel::Allocator *mr = nullptr);
/// @overload
/// @param x      Input array.
/// @param order  1-based permutation vector Value.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value permute(const Value &x, const Value &order, keel::Allocator *mr = nullptr);
/// @brief Inverse permute array dimensions (`ipermute(x, order)`).
/// @param x      Input array.
/// @param order  1-based inverse permutation vector.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ipermute(const Value &x, keel::ArrayRef<keel::i32> order, keel::Allocator *mr = nullptr);
/// @overload
/// @param x      Input array.
/// @param order  1-based inverse permutation vector Value.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ipermute(const Value &x, const Value &order, keel::Allocator *mr = nullptr);

/// @brief Horizontal concatenation (`horzcat(...)`).
/// @param values  Arrays to concatenate.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value horzcat(keel::ArrayRef<Value> values, keel::Allocator *mr = nullptr);
/// @brief Vertical concatenation (`vertcat(...)`).
/// @param values  Arrays to concatenate.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value vertcat(keel::ArrayRef<Value> values, keel::Allocator *mr = nullptr);
/// @brief Concatenation along dimension `dim` (`cat(dim, ...)`).
/// @param dim     1-based concatenation dimension.
/// @param values  Arrays to concatenate.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cat(keel::i32 dim, keel::ArrayRef<Value> values, keel::Allocator *mr = nullptr);
/// @overload
/// @param args  Leading dimension scalar followed by arrays.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value cat(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// @brief Convert N-D subscripts to linear indices (`sub2ind(siz, ...)`).
/// @param siz   Size vector.
/// @param subs  Subscript arrays `[I1, I2, ...]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sub2ind(const Value &siz, keel::ArrayRef<Value> subs, keel::Allocator *mr = nullptr);
/// @brief Convert linear indices to N-D subscript vector array (`ind2subArray(siz, ind[, nout])`).
/// @param siz   Size vector.
/// @param ind   Linear index array.
/// @param nout  Number of subscript arrays (`0` uses `siz.numel()`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Array<Value> ind2subArray(const Value &siz, const Value &ind, keel::usize nout = 0u, keel::Allocator *mr = nullptr);
/// @brief Convert linear indices to N-D subscripts (`ind2sub(siz, ind)`).
/// @param siz   Size vector.
/// @param ind   Linear index array.
/// @param outs  Output slice `[I1, I2, ...]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void ind2sub(const Value &siz, const Value &ind, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param siz  Size vector.
/// @param ind  Linear index array.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value ind2sub(const Value &siz, const Value &ind, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::ind2sub(siz, ind, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref ind2sub returning `[I1, ..., IN]`.
/// @tparam N   Output arity in `[1, 32]`.
/// @param siz  Size vector.
/// @param ind  Linear index array.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 32u)
[[nodiscard]] inline ValueOut<N> ind2sub(const Value &siz, const Value &ind, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::ind2sub(siz, ind, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Find indices of nonzero elements (`find(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value find(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x         Input array.
/// @param k         Maximum match count (`0` for all).
/// @param fromLast  True to scan from the end.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value find(const Value &x, keel::usize k, bool fromLast = false, keel::Allocator *mr = nullptr);
/// @overload
/// @param x         Input array.
/// @param k         Maximum match count (`0` for all).
/// @param fromLast  True to scan from the end.
/// @param outs      Output slice `[idx]` or `[row, col[, val]]`.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void find(const Value &x, keel::usize k, bool fromLast, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param k     Optional count Value.
/// @param dir   Optional `"first"` or `"last"` direction.
/// @param outs  Output slice `[idx]` or `[row, col[, val]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void find(const Value &x, const Value &k, const Value &dir, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @brief Typed multi-output @ref find returning `[idx]` or `[row, col[, val]]`.
/// @tparam N        Output arity in `[1, 3]`.
/// @param x         Input array.
/// @param k         Maximum match count (`0` for all).
/// @param fromLast  True to scan from the end.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> find(const Value &x, keel::usize k = 0u, bool fromLast = false, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::find(x, k, fromLast, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}
/// @brief Count nonzero matrix elements (`nnz(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value nnz(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Extract nonzero elements as column vector (`nonzeros(x)`).
/// @param x   Input array.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value nonzeros(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Top rows of array (`head(x[, k])`).
/// @param x   Input array.
/// @param k   Row count (default `8`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value head(const Value &x, keel::usize k = 8u, keel::Allocator *mr = nullptr);
/// @overload
/// @param x   Input array.
/// @param k   Row count scalar Value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value head(const Value &x, const Value &k, keel::Allocator *mr = nullptr);
/// @brief Bottom rows of array (`tail(x[, k])`).
/// @param x   Input array.
/// @param k   Row count (default `8`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value tail(const Value &x, keel::usize k = 8u, keel::Allocator *mr = nullptr);
/// @overload
/// @param x   Input array.
/// @param k   Row count scalar Value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value tail(const Value &x, const Value &k, keel::Allocator *mr = nullptr);
/// @brief Pad array to target length (`paddata(v, n)`).
/// @param v   Input array.
/// @param n   Target length.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value paddata(const Value &v, keel::usize n, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param len   Target length.
/// @param dim   1-based dimension.
/// @param side  Padding side (`"right"`, `"left"`, `"both"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value paddata(const Value &x, keel::usize len, keel::i32 dim, keel::StringRef side = "right", keel::Allocator *mr = nullptr);
/// @overload
/// @param v          Input array.
/// @param n          Target length.
/// @param dim        1-based dimension.
/// @param side       Padding side.
/// @param fillValue  Scalar fill value.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value paddata(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::f64 fillValue, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param len   Target length Value.
/// @param opts  Trailing dimension and name-value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value paddata(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
/// @brief Trim array to target length (`trimdata(v, n)`).
/// @param v   Input array.
/// @param n   Target length.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value trimdata(const Value &v, keel::usize n, keel::Allocator *mr = nullptr);
/// @overload
/// @param v     Input array.
/// @param n     Target length.
/// @param dim   1-based dimension.
/// @param side  Trimming side (`"right"`, `"left"`, `"both"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value trimdata(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side = "right", keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param len   Target length Value.
/// @param opts  Trailing dimension and name-value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value trimdata(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
/// @brief Resize array by padding or trimming (`resize(v, n)`).
/// @param v   Input array.
/// @param n   Target length.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value resize(const Value &v, keel::usize n, keel::Allocator *mr = nullptr);
/// @overload
/// @param v          Input array.
/// @param n          Target length.
/// @param dim        1-based dimension.
/// @param side       Resize side.
/// @param fillValue  Scalar fill value when growing.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value resize(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::f64 fillValue = 0.0, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param len   Target length Value.
/// @param opts  Trailing dimension and name-value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value resize(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Sort array elements without index output (`sortValues(x[, dim, ...])`).
/// @param x         Input array.
/// @param dim       1-based dimension (`0` for first non-singleton).
/// @param descend   True for descending order.
/// @param nanPlace  Placement of NaN elements.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sortValues(const Value &x, keel::i32 dim = 0, bool descend = false, NanPlace nanPlace = NanPlace::Auto, keel::Allocator *mr = nullptr);
/// @brief Sort array elements and return permutation indices (`sort(x[, dim, ...])`).
/// @param x         Input array.
/// @param dim       1-based dimension (`0` for first non-singleton).
/// @param descend   True for descending order.
/// @param nanPlace  Placement of NaN elements.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> sort(const Value &x, keel::i32 dim = 0, bool descend = false, NanPlace nanPlace = NanPlace::Auto, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Dimension, direction, and comparison options.
/// @param outs  Output slice `[B[, I]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void sort(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param opts  Dimension, direction, and comparison options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value sort(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::sort(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref sort returning `[B]` or `[B, I]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param x     Input array.
/// @param opts  Dimension, direction, and comparison options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> sort(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::sort(x, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Sort matrix rows in ascending order (`sortrows(x)`).
/// @param x   Input 2D matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> sortrows(const Value &x, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input 2D matrix.
/// @param cols  Signed column key indices.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> sortrows(const Value &x, keel::ArrayRef<keel::i32> cols, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input 2D matrix.
/// @param opts  Column, direction, and comparison options.
/// @param outs  Output slice `[B[, idx]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void sortrows(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input 2D matrix.
/// @param opts  Column, direction, and comparison options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value sortrows(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::sortrows(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref sortrows returning `[B]` or `[B, idx]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param x     Input 2D matrix.
/// @param opts  Column, direction, and comparison options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> sortrows(const Value &x, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::sortrows(x, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Top `k` sorted rows with indices (`topkrows(x, k[, cols, desc])`).
/// @param x     Input 2D matrix.
/// @param k     Number of rows.
/// @param cols  1-based column indices.
/// @param desc  Per-column descending flags.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> topkrows(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols = {}, keel::ArrayRef<bool> desc = {}, keel::Allocator *mr = nullptr);
/// @overload
/// @param x                 Input 2D matrix.
/// @param k                 Number of rows.
/// @param cols              1-based column indices.
/// @param desc              Per-column descending flags.
/// @param comparisonMethod  Comparison method (`"auto"`, `"real"`, `"abs"`).
/// @param mr                Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> topkrows(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols, keel::ArrayRef<bool> desc, keel::StringRef comparisonMethod, keel::Allocator *mr = nullptr);
/// @brief Top `k` sorted rows values only (`topkrowsValues(...)`).
/// @param x                 Input 2D matrix.
/// @param k                 Number of rows.
/// @param cols              1-based column indices.
/// @param desc              Per-column descending flags.
/// @param comparisonMethod  Comparison method.
/// @param mr                Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value topkrowsValues(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols = {}, keel::ArrayRef<bool> desc = {}, keel::StringRef comparisonMethod = "auto", keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input 2D matrix.
/// @param k     Number of rows scalar Value.
/// @param opts  Trailing columns/direction/comparison options.
/// @param outs  Output slice `[B[, idx]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void topkrows(const Value &x, const Value &k, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input 2D matrix.
/// @param k     Number of rows scalar Value.
/// @param opts  Trailing columns/direction/comparison options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value topkrows(const Value &x, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::topkrows(x, k, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref topkrows returning `[B]` or `[B, idx]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param x     Input 2D matrix.
/// @param k     Number of rows scalar Value.
/// @param opts  Trailing columns/direction/comparison options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> topkrows(const Value &x, const Value &k, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::topkrows(x, k, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Flip elements along specified dimension (`flip(x[, dim1Based])`).
/// @param x          Input array.
/// @param dim1Based  1-based axis (`0` for first non-singleton).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value flip(const Value &x, keel::i32 dim1Based = 0, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param dim  1-based axis scalar Value.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value flip(const Value &x, const Value &dim, keel::Allocator *mr = nullptr);
/// @brief Flip matrix columns left-to-right (`fliplr(x)`).
/// @param x   Input matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value fliplr(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Flip matrix rows up-to-down (`flipud(x)`).
/// @param x   Input matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value flipud(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Rotate 2D matrix counterclockwise by `k * 90` degrees (`rot90(x[, k])`).
/// @param x   Input 2D array.
/// @param k   Quarter-turn count (default `1`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value rot90(const Value &x, keel::i32 k = 1, keel::Allocator *mr = nullptr);
/// @overload
/// @param x   Input 2D array.
/// @param k   Quarter-turn count scalar Value.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value rot90(const Value &x, const Value &k, keel::Allocator *mr = nullptr);
/// @brief Replicate and tile 2D/3D array (`repmat(x, m, n[, p])`).
/// @param x   Input array.
/// @param m   Row repetitions.
/// @param n   Column repetitions.
/// @param p   Page repetitions (`1` for 2D tiling).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value repmat(const Value &x, keel::usize m, keel::usize n, keel::usize p = 1u, keel::Allocator *mr = nullptr);
/// @brief Replicate array with N-D tile counts (`repmatND(x, tiles)`).
/// @param x      Input array.
/// @param tiles  Repetition count per axis.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value repmatND(const Value &x, keel::ArrayRef<keel::usize> tiles, keel::Allocator *mr = nullptr);
/// @overload
/// @param x          Input array.
/// @param reps       Repetition vector or row repetitions.
/// @param extraReps  Optional additional dimension repetition scalars.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value repmat(const Value &x, const Value &reps, keel::ArrayRef<Value> extraReps, keel::Allocator *mr = nullptr);
/// @brief Repeat elements of vector (`repelem(x, n)`).
/// @param x   Input vector.
/// @param n   Repeat count per element.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value repelem(const Value &x, keel::usize n, keel::Allocator *mr = nullptr);
/// @overload
/// @param x   Input matrix.
/// @param m   Row repeat count.
/// @param n   Column repeat count.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value repelem(const Value &x, keel::usize m, keel::usize n, keel::Allocator *mr = nullptr);
/// @overload
/// @param x       Input array.
/// @param counts  Per-element or uniform repeat counts.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value repelem(const Value &x, const Value &counts, keel::Allocator *mr = nullptr);
/// @overload
/// @param x        Input matrix.
/// @param rCounts  Row repeat counts.
/// @param cCounts  Column repeat counts.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value repelem(const Value &x, const Value &rCounts, const Value &cCounts, keel::Allocator *mr = nullptr);

/// @brief Circularly shift array elements (`circshift(x, k)`).
/// @param x   Input array.
/// @param k   Shift amount along first non-singleton dimension.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value circshift(const Value &x, keel::i64 k, keel::Allocator *mr = nullptr);
/// @overload
/// @param x     Input array.
/// @param kRow  Row shift amount.
/// @param kCol  Column shift amount.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value circshift(const Value &x, keel::i64 kRow, keel::i64 kCol, keel::Allocator *mr = nullptr);
/// @brief Circularly shift N-D array along each axis (`circshiftND(x, shifts)`).
/// @param x       Input array.
/// @param shifts  Shift count per axis.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value circshiftND(const Value &x, keel::ArrayRef<keel::i64> shifts, keel::Allocator *mr = nullptr);
/// @overload
/// @param x    Input array.
/// @param k    Scalar or vector shift amounts.
/// @param dim  Optional 1-based dimension scalar (`Value()` if unset).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value circshift(const Value &x, const Value &k, const Value &dim = Value(), keel::Allocator *mr = nullptr);

/// @brief Construct sparse matrix (`sparse(...)`).
/// @param args  Dense matrix or `[i, j, v[, m, n[, nzmax]]]` arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value sparse(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @brief Convert sparse matrix to full dense matrix (`full(x)`).
/// @param x   Input matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value full(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Incomplete Cholesky factorization (`ichol(A[, opts])`).
/// @param A     Symmetric positive definite sparse/dense matrix.
/// @param opts  Optional options struct.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value ichol(const Value &A, const Value &opts = Value(), keel::Allocator *mr = nullptr);
/// @brief Identity sparse matrix (`speye(n)` or `speye(m, n)`).
/// @param args  Size scalar `n`, `[m, n]` vector, or `{m, n}`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value speye(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
/// @brief Replace nonzero sparse entries with ones (`spones(S)`).
/// @param x   Input sparse or dense matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value spones(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Sparse matrix from `[i, j, re(, im)]` matrix (`spconvert(D)`).
/// @param d   Sparse matrix or 3/4-column dense triplet table.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value spconvert(const Value &d, keel::Allocator *mr = nullptr);
/// @brief Allocate space for sparse matrix (`spalloc(m, n, nzmax)`).
/// @param m      Row count.
/// @param n      Column count.
/// @param nzmax  Reserved nonzero capacity.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value spalloc(keel::usize m, keel::usize n, keel::usize nzmax, keel::Allocator *mr = nullptr);
/// @overload
/// @param m      Row count Value.
/// @param n      Column count Value.
/// @param nzmax  Reserved nonzero capacity Value.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value spalloc(const Value &m, const Value &n, const Value &nzmax, keel::Allocator *mr = nullptr);
/// @brief Allocated storage capacity for sparse nonzeros (`nzmax(S)`).
/// @param x   Input sparse or dense matrix.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value nzmax(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Apply function to nonzero elements of sparse matrix (`spfun(fun, S)`).
/// @param fn   Function handle or name.
/// @param S    Input matrix.
/// @param ctx  Plugin execution context for function-handle callbacks.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value spfun(const Value &fn, const Value &S, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);
/// @brief Extract or create sparse band diagonals (`spdiags(b, ...)`).
/// @param b     Matrix argument (input matrix `A` or diagonal columns `B`).
/// @param opts  Optional diagonal indices `d` and size/target matrix arguments.
/// @param outs  Output slice `[res[, d]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void spdiags(const Value &b, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param b     Matrix argument.
/// @param opts  Optional diagonal indices and size/target arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value spdiags(const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value out; numkit::math::spdiags(b, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref spdiags returning `[B]` or `[B, d]`.
/// @tparam N    Output arity in `[1, 2]`.
/// @param b     Matrix argument.
/// @param opts  Optional diagonal indices and size/target arguments.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> spdiags(const Value &b, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) {
    Value buf[N]; numkit::math::spdiags(b, opts, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

// ── Test Surfaces & Frequency Grids ─────────────────────────────────────────

/// @brief 3D coordinate triple `(X, Y, Z)` returned by surface generators.
struct Surface3 { Value X; Value Y; Value Z; };

/// @brief Peaks test surface (`peaks([n])`).
/// @param n   Grid side length.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value peaks(keel::usize n, keel::Allocator *mr = nullptr);
/// @overload
/// @param nOpt  Optional grid side length (`Value()` defaults to `49`).
/// @param outs  Output slice `[Z]` or `[X, Y, Z]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void peaks(const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param nOpt  Optional grid side length (`Value()` defaults to `49`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value peaks(const Value &nOpt = Value(), keel::Allocator *mr = nullptr) {
    Value out; peaks(nOpt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref peaks returning `[Z]` or `[X, Y, Z]`.
/// @tparam N    Output arity in `[1, 3]`.
/// @param nOpt  Optional grid side length.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> peaks(const Value &nOpt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; peaks(nOpt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Unit sphere surface grid (`sphere(n)`).
/// @param n   Number of faces per direction.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Surface3 sphere(keel::usize n, keel::Allocator *mr = nullptr);
/// @overload
/// @param nOpt  Optional face count (`Value()` defaults to `20`).
/// @param outs  Output slice `[X[, Y[, Z]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void sphere(const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param nOpt  Optional face count (`Value()` defaults to `20`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value sphere(const Value &nOpt = Value(), keel::Allocator *mr = nullptr) {
    Value out; sphere(nOpt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref sphere returning `[X, Y, Z]`.
/// @tparam N    Output arity in `[1, 3]`.
/// @param nOpt  Optional face count.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> sphere(const Value &nOpt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; sphere(nOpt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Cylinder surface grid (`cylinder(r, n)`).
/// @param r   Profile radii vector.
/// @param n   Number of circumferential segments.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Surface3 cylinder(const Value &r, keel::usize n, keel::Allocator *mr = nullptr);
/// @overload
/// @param rOrN  Profile radii vector or scalar segment count (`Value()` for unit cylinder).
/// @param nOpt  Optional segment count (`Value()` defaults to `20`).
/// @param outs  Output slice `[X[, Y[, Z]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void cylinder(const Value &rOrN, const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param rOrN  Profile radii vector or scalar segment count.
/// @param nOpt  Optional segment count.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value cylinder(const Value &rOrN = Value(), const Value &nOpt = Value(), keel::Allocator *mr = nullptr) {
    Value out; cylinder(rOrN, nOpt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref cylinder returning `[X, Y, Z]`.
/// @tparam N    Output arity in `[1, 3]`.
/// @param rOrN  Profile radii vector or scalar segment count.
/// @param nOpt  Optional segment count.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> cylinder(const Value &rOrN = Value(), const Value &nOpt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; cylinder(rOrN, nOpt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief Ellipsoid surface grid (`ellipsoid(xc, yc, zc, xr, yr, zr[, n])`).
/// @param xc  Center x-coordinate.
/// @param yc  Center y-coordinate.
/// @param zc  Center z-coordinate.
/// @param xr  Semi-axis along x.
/// @param yr  Semi-axis along y.
/// @param zr  Semi-axis along z.
/// @param n   Number of faces per direction (default `20`).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Surface3 ellipsoid(keel::f64 xc, keel::f64 yc, keel::f64 zc, keel::f64 xr, keel::f64 yr, keel::f64 zr, keel::usize n = 20u, keel::Allocator *mr = nullptr);
/// @overload
/// @param xc    Center x-coordinate Value.
/// @param yc    Center y-coordinate Value.
/// @param zc    Center z-coordinate Value.
/// @param xr    Semi-axis x Value.
/// @param yr    Semi-axis y Value.
/// @param zr    Semi-axis z Value.
/// @param nOpt  Optional face count (`Value()` defaults to `20`).
/// @param outs  Output slice `[X[, Y[, Z]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void ellipsoid(const Value &xc, const Value &yc, const Value &zc, const Value &xr, const Value &yr, const Value &zr, const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param xc    Center x-coordinate Value.
/// @param yc    Center y-coordinate Value.
/// @param zc    Center z-coordinate Value.
/// @param xr    Semi-axis x Value.
/// @param yr    Semi-axis y Value.
/// @param zr    Semi-axis z Value.
/// @param nOpt  Optional face count.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value ellipsoid(const Value &xc, const Value &yc, const Value &zc, const Value &xr, const Value &yr, const Value &zr, const Value &nOpt = Value(), keel::Allocator *mr = nullptr) {
    Value out; ellipsoid(xc, yc, zc, xr, yr, zr, nOpt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref ellipsoid returning `[X, Y, Z]`.
/// @tparam N    Output arity in `[1, 3]`.
/// @param xc    Center x-coordinate Value.
/// @param yc    Center y-coordinate Value.
/// @param zc    Center z-coordinate Value.
/// @param xr    Semi-axis x Value.
/// @param yr    Semi-axis y Value.
/// @param zr    Semi-axis z Value.
/// @param nOpt  Optional face count.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> ellipsoid(const Value &xc, const Value &yc, const Value &zc, const Value &xr, const Value &yr, const Value &zr, const Value &nOpt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; ellipsoid(xc, yc, zc, xr, yr, zr, nOpt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @brief 1D frequency spacing vector (`freqspace(n[, whole])`).
/// @param n      Grid length.
/// @param whole  True for `[0, 2)` spacing, false for half-spectrum `[0, 1]`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API Value freqspace(keel::usize n, bool whole = false, keel::Allocator *mr = nullptr);
/// @brief 2D centered frequency grid (`freqspaceGrid(rows, cols)`).
/// @param rows  Vertical point count.
/// @param cols  Horizontal point count.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] NUMKIT_MATH_API keel::Tuple<Value, Value> freqspaceGrid(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr);
/// @overload
/// @param n         Scalar point count or `[rows, cols]` 2-element vector.
/// @param wholeOpt  Optional `"whole"` selector.
/// @param outs      Output slice `[f]` or `[f1, f2]`.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
NUMKIT_MATH_API void freqspace(const Value &n, const Value &wholeOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
/// @overload
/// @param n         Scalar point count.
/// @param wholeOpt  Optional `"whole"` selector.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
[[nodiscard]] inline Value freqspace(const Value &n, const Value &wholeOpt = Value(), keel::Allocator *mr = nullptr) {
    Value out; freqspace(n, wholeOpt, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}
/// @brief Typed multi-output @ref freqspace returning `[f]` or `[f1, f2]`.
/// @tparam N        Output arity in `[1, 2]`.
/// @param n         Scalar point count or `[rows, cols]` 2-element vector.
/// @param wholeOpt  Optional `"whole"` selector.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> freqspace(const Value &n, const Value &wholeOpt = Value(), keel::Allocator *mr = nullptr) {
    Value buf[N]; freqspace(n, wholeOpt, keel::MutArrayRef<Value>(buf, N), mr); return moveValueOut<N>(buf);
}

/// @}

} // namespace numkit::math
