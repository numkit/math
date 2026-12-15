// Polynomial operations and conversions for numkit::math.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <stem/poly.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>

#include "math_poly_internal.hpp"

namespace numkit::math {

Value poly(const Value &r, keel::Allocator *mr)
{
    if (r.dims().ndim() == 2 && r.dims().dim(0) == r.dims().dim(1) && r.dims().dim(0) > 1u)
        return detail::mp_polyOfMatrix(r, mr);

    if (r.isEmpty())
        return Value::matrix(1u, 0u, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> cv = detail::mp_readVecComplex(r, "poly", "r", 1, scratch);
    const bool wantSingle = (r.type() == ValueType::SINGLE || r.type() == ValueType::COMPLEX_SINGLE);

    if (r.isComplex()) {
        const auto coeffs = stem::poly::from_roots_c64(cv, scratch.allocator());
        return numkit::coerce::narrowComplex(
            numkit::coerce::narrowDoubleToSingleIf(fromRow(coeffs.as_ref(), mr), wantSingle, mr), mr);
    }

    const auto coeffs = stem::poly::from_roots(cv, scratch.allocator());
    return numkit::coerce::narrowDoubleToSingleIf(fromRow(coeffs.as_ref(), mr), wantSingle, mr);
}

Value roots(const Value &p, keel::Allocator *mr)
{
    if (!p.dims().isVector() && !p.isScalar() && !p.isEmpty()) {
        throw Error("roots: argument must be a vector",
                    0, 0, "roots", "", "numkit:roots:notVector");
    }
    argcheck::require(p, "roots", "p", 1, argcheck::kNumericLogicalChar,
                      argcheck::Attr::None, {});

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> rs(scratch.allocator());

    if (p.isComplex()) {
        auto rsRes = stem::poly::roots(coerce::viewComplex(p, scratch), scratch.allocator());
        if (!rsRes.is_ok()) {
            if (rsRes.error().code == keel::ErrorCode::NotConverged) {
                throw Error("roots: root-finding iteration did not converge",
                            0, 0, "roots", "", "numkit:roots:notConverged");
            }
            throw Error("roots: input must not contain NaN or Inf",
                        0, 0, "roots", "", "numkit:roots:nonFinite");
        }
        rs = keel::move(*rsRes);
    } else {
        auto rsRes = stem::poly::roots(coerce::viewDouble(p, scratch), scratch.allocator());
        if (!rsRes.is_ok()) {
            if (rsRes.error().code == keel::ErrorCode::NotConverged) {
                throw Error("roots: root-finding iteration did not converge",
                            0, 0, "roots", "", "numkit:roots:notConverged");
            }
            throw Error("roots: input must not contain NaN or Inf",
                        0, 0, "roots", "", "numkit:roots:nonFinite");
        }
        rs = keel::move(*rsRes);
    }

    const bool wantSingle = (p.type() == ValueType::SINGLE || p.type() == ValueType::COMPLEX_SINGLE);
    return detail::mp_packComplexOrRealCol(rs.as_ref(), 1e-12, p.isComplex(), wantSingle, mr);
}

void polyder(const Value &b, const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> bv = detail::mp_readRealPoly(b, "polyder", "p", 1, scratch);

    if (a.isUnset()) {
        if (outs.size() > 1u) {
            throw Error("polyder: 2 outputs require 2 input polynomials",
                        0, 0, "polyder", "", "numkit:polyder:tooManyOutputs");
        }
        const auto d = stem::poly::deriv(bv, scratch.allocator());
        if (!outs.empty()) outs[0] = fromRow(d.as_ref(), mr);
        return;
    }

    const keel::ArrayRef<keel::f64> av = detail::mp_readRealPoly(a, "polyder", "a", 2, scratch);
    if (outs.size() <= 1u) {
        const auto d = stem::poly::deriv_product(bv, av, scratch.allocator());
        if (!outs.empty()) outs[0] = fromRow(d.as_ref(), mr);
        return;
    }

    auto res = stem::poly::deriv_ratio(bv, av, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("polyder: denominator polynomial must be non-zero",
                    0, 0, "polyder", "", "numkit:polyder:zeroDenom");
    }
    outs[0] = fromRow(res->num.as_ref(), mr);
    outs[1] = fromRow(res->den.as_ref(), mr);
}

Value polyint(const Value &p, const Value &k, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> pv = detail::mp_readRealPoly(p, "polyint", "p", 1, scratch);
    const keel::f64 kv = k.isUnset() ? 0.0 : argcheck::expectedReal(k, 2, "k", "polyint");
    const auto res = stem::poly::integ(pv, kv, scratch.allocator());
    return fromRow(res.as_ref(), mr);
}

void polyval(const Value &p, const Value &x, const Value &S, const Value &mu,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!p.dims().isVector() && !p.isScalar() && !p.isEmpty()) {
        throw Error("polyval: input 1 (p) must be a vector",
                    0, 0, "polyval", "", "numkit:polyval:notVector");
    }
    argcheck::require(p, "polyval", "p", 1, argcheck::kNumericLogicalChar, argcheck::Attr::None, {});
    argcheck::require(x, "polyval", "x", 2, argcheck::kNumericLogicalChar, argcheck::Attr::None, {});

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const bool hasS = (!S.isUnset() && S.type() == ValueType::STRUCT);
    const bool hasMu = (!mu.isUnset() && !mu.isEmpty());

    Value xUsed = x;
    if (hasMu) {
        if (mu.numel() < 2u || mu.isComplex()) {
            throw Error("polyval: centering vector mu must be a real 2-element vector",
                        0, 0, "polyval", "", "numkit:polyval:badMu");
        }
        const keel::ArrayRef<keel::f64> md = coerce::viewDouble(mu, scratch);
        xUsed = createLikeUninit(x, ValueType::DOUBLE, mr);
        keel::discard(stem::poly::polyval_center(
            coerce::viewDouble(x, scratch), md[0], md[1],
            keel::MutArrayRef<keel::f64>(xUsed.dataMut<keel::f64>(), xUsed.numel())));
    }

    Value yOut;
    if (p.isComplex() || xUsed.isComplex()) {
        yOut = createLikeUninit(xUsed, ValueType::COMPLEX, mr);
        const keel::ArrayRef<keel::c64> pv = coerce::viewComplex(p, scratch);
        const keel::ArrayRef<keel::c64> xv = coerce::viewComplex(xUsed, scratch);
        keel::discard(stem::poly::polyval_batch(
            pv, xv, keel::MutArrayRef<keel::c64>(yOut.dataMut<keel::c64>(), yOut.numel())));
    } else {
        yOut = createLikeUninit(xUsed, ValueType::DOUBLE, mr);
        const keel::ArrayRef<keel::f64> pv = coerce::viewDouble(p, scratch);
        const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(xUsed, scratch);
        keel::discard(stem::poly::polyval_batch(
            pv, xv, keel::MutArrayRef<keel::f64>(yOut.dataMut<keel::f64>(), yOut.numel())));
    }

    if (!outs.empty()) outs[0] = keel::move(yOut);
    if (outs.size() <= 1u) return;

    if (!hasS) {
        throw Error("polyval: the error-estimate output requires the S structure",
                    0, 0, "polyval", "", "numkit:polyval:noStruct");
    }

    const keel::f64 normr = structs::field(S, "normr").toScalar();
    const keel::f64 df = structs::field(S, "df").toScalar();
    const Value &Rm = structs::field(S, "R");
    const keel::usize np = p.numel();
    if (Rm.dims().rows() != np || Rm.dims().cols() != np || np == 0u) {
        throw Error("polyval: S.R dimensions must match length(p)",
                    0, 0, "polyval", "", "numkit:polyval:badStruct");
    }

    Value delta = createLikeUninit(xUsed, ValueType::DOUBLE, mr);
    const keel::ArrayRef<keel::f64> rRef = coerce::viewDouble(Rm, scratch);
    const keel::ArrayRef<keel::f64> xRef = coerce::viewDouble(xUsed, scratch);
    keel::discard(stem::poly::polyval_delta(
        xRef, keel::MatRef<keel::f64>(rRef, np, np), df, normr,
        keel::MutArrayRef<keel::f64>(delta.dataMut<keel::f64>(), xUsed.numel()), sa));
    outs[1] = keel::move(delta);
}

Value polyvalm(const Value &p, const Value &A, keel::Allocator *mr)
{
    auto checkFloat = [](const Value &v) {
        if (isIntegerType(v.type())) {
            throw Error(keel::format("polyvalm: inputs must be floats, namely single or double (got a {} array).",
                                     mtypeName(v.type())),
                        0, 0, "polyvalm", "", "numkit:polyvalm:superiorfloat");
        }
    };
    checkFloat(p);
    checkFloat(A);
    argcheck::require(p, "polyvalm", "p", 1, argcheck::kNumeric, argcheck::Attr::None, {});
    argcheck::require(A, "polyvalm", "A", 2, argcheck::kNumeric, argcheck::Attr::None, {});

    if (!p.dims().isVector() && !p.isScalar() && !p.isEmpty()) {
        throw Error("polyvalm: input 1 (p) must be a vector",
                    0, 0, "polyvalm", "", "numkit:polyvalm:notVector");
    }
    if (A.dims().ndim() > 2 || A.dims().rows() != A.dims().cols()) {
        throw Error("polyvalm: matrix must be square.",
                    0, 0, "polyvalm", "", "numkit:polyvalm:NonSquareMatrix");
    }

    const keel::usize n = A.dims().rows();
    const keel::usize k = p.numel();
    const bool wantSingle = (p.type() == ValueType::SINGLE || p.type() == ValueType::COMPLEX_SINGLE ||
                             A.type() == ValueType::SINGLE || A.type() == ValueType::COMPLEX_SINGLE);

    if (k == 0u) {
        return Value::matrix(n, n, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    }
    if (n == 0u) {
        if (p.isComplex() || A.isComplex()) {
            return Value::matrix(0u, 0u, wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX, mr);
        }
        return Value::matrix(0u, 0u, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> pView = coerce::viewComplex(p, scratch);
    const keel::ArrayRef<keel::c64> aView = coerce::viewComplex(A, scratch);
    auto res = stem::poly::polyvalm(pView, keel::MatRef<keel::c64>(aView, n, n), scratch.allocator());
    if (!res.is_ok()) {
        throw Error("polyvalm: evaluation failed", 0, 0, "polyvalm", "", "numkit:polyvalm:failed");
    }
    const auto &result = *res;

    if (!keel::vmath::all_imag_zero(result.data(), n * n)) {
        if (wantSingle) {
            Value out = Value::matrixUninit(n, n, ValueType::COMPLEX_SINGLE, mr);
            keel::vmath::narrow_c64_to_c32(result.data(), out.dataMut<keel::c32>(), n * n);
            return out;
        }
        Value out = createComplexMatrixUninit(n, n, mr);
        keel::copy(result.begin(), result.end(), out.dataMut<keel::c64>());
        return out;
    }
    if (wantSingle) {
        auto re64 = scratch.alloc_slice<keel::f64>(n * n);
        keel::vmath::real(result.data(), re64.data(), n * n);
        Value s = Value::matrixUninit(n, n, ValueType::SINGLE, mr);
        keel::vmath::convert<keel::f64, keel::f32>(re64.data(), s.dataMut<keel::f32>(), n * n);
        return s;
    }
    Value out = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::vmath::real(result.data(), out.dataMut<keel::f64>(), n * n);
    return out;
}

void polyfit(const Value &x, const Value &y, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 dv = argcheck::expectedReal(n, 3, "degree", "polyfit");
    const keel::i32 deg = argcheck::expectedInteger(dv, 3, "degree", "polyfit");
    argcheck::expectedNonNegative(dv, 3, "degree", "polyfit");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = detail::mp_readRealPoly(x, "polyfit", "x", 1, scratch);
    const keel::ArrayRef<keel::f64> yv = detail::mp_readRealPoly(y, "polyfit", "y", 2, scratch);

    const keel::usize m = xv.size();
    if (m != yv.size()) {
        throw Error("polyfit: x and y must have the same number of elements",
                    0, 0, "polyfit", "", "numkit:polyfit:xySizeMismatch");
    }
    if (m == 0u) {
        throw Error("polyfit: not enough data points",
                    0, 0, "polyfit", "", "numkit:polyfit:tooFewPoints");
    }

    if (outs.size() <= 1u) {
        auto res = stem::poly::polyfit(xv, yv, deg, scratch.allocator());
        if (!res.is_ok()) {
            throw Error("polyfit: polynomial fit failed",
                        0, 0, "polyfit", "", "numkit:polyfit:failed");
        }
        if (!outs.empty()) outs[0] = fromRow(res->as_ref(), mr);
        return;
    }

    const bool center = (outs.size() >= 3u);
    auto res = stem::poly::polyfit_with_stats(xv, yv, deg, center, scratch.allocator());
    if (!res.is_ok()) {
        if (res.error().code == keel::ErrorCode::Singular) {
            throw Error("polyfit: singular matrix",
                        0, 0, "polyfit", "", "numkit:polyfit:singular");
        }
        throw Error("polyfit: polynomial fit failed",
                    0, 0, "polyfit", "", "numkit:polyfit:failed");
    }

    outs[0] = fromRow(res->coeffs.as_ref(), mr);

    const keel::usize np = keel::as<keel::usize>(deg) + 1u;
    Value S = structs::create(mr);
    Value Rmat = Value::matrixUninit(np, np, ValueType::DOUBLE, mr);
    keel::copy_n(res->r.data(), np * np, Rmat.dataMut<keel::f64>());
    structs::setFieldAll(S, "R", Rmat);
    structs::setFieldAll(S, "df", Value::scalar(res->df, mr));
    structs::setFieldAll(S, "normr", Value::scalar(res->normr, mr));
    structs::setFieldAll(S, "rsquared", Value::scalar(res->rsquared, mr));
    outs[1] = keel::move(S);

    if (outs.size() >= 3u) {
        Value mu = Value::matrix(2u, 1u, ValueType::DOUBLE, mr);
        mu.dataMut<keel::f64>()[0] = res->mu0;
        mu.dataMut<keel::f64>()[1] = res->mu1;
        outs[2] = keel::move(mu);
    }
}

void polydiv(const Value &b, const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (a.isEmpty() || a.numel() == 0u) {
        throw Error("polydiv: divisor must be non-empty",
                    0, 0, "polydiv", "", "numkit:polydiv:emptyA");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> bv = detail::mp_readRealPoly(b, "polydiv", "b", 1, scratch);
    const keel::ArrayRef<keel::f64> av = detail::mp_readRealPoly(a, "polydiv", "a", 2, scratch);

    auto res = stem::poly::div(bv, av, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("polydiv: divisor is zero",
                    0, 0, "polydiv", "", "numkit:polydiv:zeroDivisor");
    }
    if (!outs.empty()) outs[0] = fromRow(res->q.as_ref(), mr);
    if (outs.size() > 1u) {
        outs[1] = b.isEmpty() ? b : fromRow(res->r.as_ref(), mr);
    }
}

void residue(const Value &bOrR, const Value &aOrP, const Value &kOpt, const Value &tolOpt,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!kOpt.isUnset()) {
        if (outs.size() > 2u) {
            throw Error("residue: too many output arguments for inverse residue",
                        0, 0, "residue", "", "numkit:residue:tooManyOutputs");
        }
        const keel::ArrayRef<keel::c64> rv = detail::mp_readVecComplex(bOrR, "residue", "r", 1, scratch);
        const keel::ArrayRef<keel::c64> pv = detail::mp_readVecComplex(aOrP, "residue", "p", 2, scratch);
        const keel::ArrayRef<keel::c64> kv = detail::mp_readVecComplex(kOpt, "residue", "k", 3, scratch);
        keel::f64 tolVal = 0.0;
        if (!tolOpt.isUnset()) {
            tolVal = argcheck::expectedReal(tolOpt, 4, "tol", "residue");
            argcheck::expectedNonNegative(tolVal, 4, "tol", "residue");
        }
        auto res = stem::poly::inv_residue(rv, pv, kv, scratch.allocator(), tolVal);
        if (!res.is_ok()) {
            throw Error("residue: invalid inputs for inverse partial fraction expansion",
                        0, 0, "residue", "", "numkit:residue:badInput");
        }
        const bool inputsCx = bOrR.isComplex() || aOrP.isComplex() || kOpt.isComplex();
        const keel::f64 imagTol = inputsCx ? 1e-14 : 1e-10;
        if (!outs.empty()) {
            const bool bCx = stem::poly::has_significant_imag(res->b.as_ref(), imagTol);
            outs[0] = detail::mp_makeComplexOrRealRow(res->b.as_ref(), bCx, mr);
        }
        if (outs.size() > 1u) {
            const bool aCx = stem::poly::has_significant_imag(res->a.as_ref(), imagTol);
            outs[1] = detail::mp_makeComplexOrRealRow(res->a.as_ref(), aCx, mr);
        }
        return;
    }
    const keel::ArrayRef<keel::f64> bv = detail::mp_readRealPoly(bOrR, "residue", "b", 1, scratch);
    const keel::ArrayRef<keel::f64> av = detail::mp_readRealPoly(aOrP, "residue", "a", 2, scratch);

    auto res = stem::poly::residue(bv, av, scratch.allocator());
    if (!res.is_ok()) {
        if (res.error().code == keel::ErrorCode::Singular ||
            res.error().code == keel::ErrorCode::InvalidArgument) {
            throw Error("residue: denominator must be non-zero",
                        0, 0, "residue", "", "numkit:residue:zeroDenom");
        }
        throw Error("residue: derivative vanishes at a pole — likely repeated pole undetected by tolerance",
                    0, 0, "residue", "", "numkit:residue:denomZero");
    }
    if (!outs.empty()) outs[0] = detail::mp_packComplexOrRealCol(res->r.as_ref(), 1e-10, false, false, mr);
    if (outs.size() > 1u) outs[1] = detail::mp_packComplexOrRealCol(res->p.as_ref(), 1e-10, false, false, mr);
    if (outs.size() > 2u) outs[2] = detail::mp_packDirectTerm(res->k.as_ref(), mr);
}

void residuez(const Value &bOrR, const Value &aOrP, const Value &kOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!kOpt.isUnset()) {
        if (outs.size() > 2u) {
            throw Error("residuez: too many output arguments for inverse residuez",
                        0, 0, "residuez", "", "numkit:residuez:tooManyOutputs");
        }
        const keel::ArrayRef<keel::c64> rv = detail::mp_readVecComplex(bOrR, "residuez", "r", 1, scratch);
        const keel::ArrayRef<keel::c64> pv = detail::mp_readVecComplex(aOrP, "residuez", "p", 2, scratch);
        const keel::ArrayRef<keel::c64> kv = detail::mp_readVecComplex(kOpt, "residuez", "k", 3, scratch);
        auto res = stem::poly::inv_residuez(rv, pv, kv, scratch.allocator());
        if (!res.is_ok()) {
            throw Error("residuez: invalid inputs for inverse z-domain partial fraction expansion",
                        0, 0, "residuez", "", "numkit:residuez:badInput");
        }
        const bool inputsCx = bOrR.isComplex() || aOrP.isComplex() || kOpt.isComplex();
        const keel::f64 imagTol = inputsCx ? 1e-14 : 1e-10;
        if (!outs.empty()) {
            const bool bCx = stem::poly::has_significant_imag(res->b.as_ref(), imagTol);
            outs[0] = detail::mp_makeComplexOrRealRow(res->b.as_ref(), bCx, mr);
        }
        if (outs.size() > 1u) {
            const bool aCx = stem::poly::has_significant_imag(res->a.as_ref(), imagTol);
            outs[1] = detail::mp_makeComplexOrRealRow(res->a.as_ref(), aCx, mr);
        }
        return;
    }
    const keel::ArrayRef<keel::f64> bv = detail::mp_readRealPoly(bOrR, "residuez", "b", 1, scratch);
    const keel::ArrayRef<keel::f64> av = detail::mp_readRealPoly(aOrP, "residuez", "a", 2, scratch);

    auto res = stem::poly::residuez(bv, av, scratch.allocator());
    if (!res.is_ok()) {
        if (res.error().code == keel::ErrorCode::Singular ||
            res.error().code == keel::ErrorCode::InvalidArgument) {
            throw Error("residuez: denominator a[0] must be non-zero",
                        0, 0, "residuez", "", "numkit:residuez:zeroDenom");
        }
        throw Error("residuez: cover-up denominator vanishes",
                    0, 0, "residuez", "", "numkit:residuez:denomZero");
    }
    if (!outs.empty()) outs[0] = detail::mp_packComplexOrRealCol(res->r.as_ref(), 1e-10, false, false, mr);
    if (outs.size() > 1u) outs[1] = detail::mp_packComplexOrRealCol(res->p.as_ref(), 1e-10, false, false, mr);
    if (outs.size() > 2u) outs[2] = detail::mp_packDirectTerm(res->k.as_ref(), mr);
}

void tf2zp(const Value &b, const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> bv = detail::mp_readRealPoly(b, "tf2zp", "b", 1, scratch);
    const keel::ArrayRef<keel::f64> av = detail::mp_readRealPoly(a, "tf2zp", "a", 2, scratch);

    auto res = stem::poly::tf2zp(bv, av, scratch.allocator());
    if (!res.is_ok()) {
        if (res.error().code == keel::ErrorCode::InvalidArgument) {
            throw Error("tf2zp: leading denominator coefficient must be non-zero",
                        0, 0, "tf2zp", "", "numkit:tf2zp:badDen");
        }
        throw Error("tf2zp: inputs must not contain NaN or Inf",
                    0, 0, "tf2zp", "", "numkit:tf2zp:nonFinite");
    }
    if (!outs.empty()) {
        outs[0] = res->z.empty()
            ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr)
            : detail::mp_packComplexOrRealCol(res->z.as_ref(), 1e-12, false, false, mr);
    }
    if (outs.size() > 1u) outs[1] = detail::mp_packComplexOrRealCol(res->p.as_ref(), 1e-12, false, false, mr);
    if (outs.size() > 2u) outs[2] = Value::scalar(res->k, mr);
}

void zp2tf(const Value &z, const Value &p, const Value &k, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> zv = detail::mp_readVecComplex(z, "zp2tf", "z", 1, scratch);
    const keel::ArrayRef<keel::c64> pv = detail::mp_readVecComplex(p, "zp2tf", "p", 2, scratch);
    const keel::f64 kv = argcheck::expectedReal(k, 3, "k", "zp2tf");

    const auto res = stem::poly::zp2tf(zv, pv, kv, scratch.allocator());
    if (!outs.empty()) outs[0] = fromRow(res.num.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = fromRow(res.den.as_ref(), mr);
}

void padecoef(const Value &T, const Value &N, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 tv = argcheck::expectedReal(T, 1, "T", "padecoef");
    const keel::i32 order = N.isUnset() ? 1 : keel::as<keel::i32>(argcheck::roundLength(N, 2, "N", "padecoef"));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::poly::pade_delay(tv, order, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("padecoef: invalid parameters", 0, 0, "padecoef", "", "numkit:padecoef:failed");
    }
    if (!outs.empty()) outs[0] = fromRow(res->num.as_ref(), mr);
    if (outs.size() > 1u) outs[1] = fromRow(res->den.as_ref(), mr);
}

void latc2tf(const Value &k, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool hasSecond = !opt.isUnset();
    const bool secondIsText = hasSecond && opt.isText();
    const bool hasLadder = hasSecond && !secondIsText;
    const stem::poly::LatticeMode mode = secondIsText
        ? detail::mp_parseLatticeMode(opt)
        : stem::poly::LatticeMode::Fir;

    if (k.numel() == 0u && (!hasLadder || opt.numel() == 0u)) {
        if (!outs.empty()) outs[0] = Value::Empty;
        if (outs.size() > 1u) outs[1] = Value::Empty;
        return;
    }

    const bool isCx = k.isComplex() || (hasLadder && opt.isComplex());
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> kv = detail::mp_readVecComplex(k, "latc2tf", "k", 1, scratch);
    const keel::ArrayRef<keel::c64> vv = hasLadder
        ? detail::mp_readVecComplex(opt, "latc2tf", "v", 2, scratch)
        : keel::ArrayRef<keel::c64>{};

    auto res = hasLadder
        ? stem::poly::latc2tf_ladder(kv, vv, scratch.allocator())
        : stem::poly::latc2tf(kv, mode, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("latc2tf: failed to convert lattice coefficients",
                    0, 0, "latc2tf", "", "numkit:latc2tf:failed");
    }

    if (!outs.empty()) outs[0] = detail::mp_makeComplexOrRealRow(res->num.as_ref(), isCx, mr);
    if (outs.size() > 1u) {
        outs[1] = res->den_is_unity
            ? Value::scalar(1.0, mr)
            : detail::mp_makeComplexOrRealRow(res->den.as_ref(), isCx, mr);
    }
}

} // namespace numkit::math
