// src/math_specfun_internal.hpp
//
// Private internal Value-marshaling and broadcast helpers for math specfun & combinatorics TUs.
#pragma once

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <stem/specfun.h>

namespace numkit::math::detail {

inline void msValidateReal(const Value &v, keel::StringRef fn, keel::StringRef argName, keel::i32 argNum)
{
    argcheck::require(v, fn, argName, argNum, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
}

inline void msValidateNumericAllowComplex(const Value &v, keel::StringRef fn, keel::StringRef argName, keel::i32 argNum)
{
    argcheck::require(v, fn, argName, argNum, argcheck::kNumericLogicalChar, argcheck::Attr::None);
}

inline void msRequireNonNegative(const Value &v, keel::StringRef fn, keel::StringRef argName, keel::i32 argNum)
{
    msValidateReal(v, fn, argName, argNum);
    if (v.isEmpty()) return;
    keel::ArenaTemp scratch = keel::get_scratch();
    const auto dv = numkit::coerce::viewDouble(v, scratch);
    for (keel::usize i = 0u; i < dv.size(); ++i) {
        if (dv[i] < 0.0) {
            throw Error(keel::format("{}: input {} ({}) must contain non-negative values.", fn, argNum, argName),
                        0, 0, fn, "", keel::format("numkit:{}:domain", fn));
        }
    }
}

inline void msRequireUnitInterval(const Value &v, keel::StringRef fn, keel::StringRef argName, keel::i32 argNum)
{
    msValidateReal(v, fn, argName, argNum);
    if (v.isEmpty()) return;
    keel::ArenaTemp scratch = keel::get_scratch();
    const auto dv = numkit::coerce::viewDouble(v, scratch);
    for (keel::usize i = 0u; i < dv.size(); ++i) {
        if (dv[i] < 0.0 || dv[i] > 1.0) {
            throw Error(keel::format("{}: input {} ({}) must contain values in [0, 1].", fn, argNum, argName),
                        0, 0, fn, "", keel::format("numkit:{}:domain", fn));
        }
    }
}

inline bool msHasNegativeReal(const Value &v)
{
    if (v.isEmpty() || v.isComplex()) return false;
    keel::ArenaTemp scratch = keel::get_scratch();
    const auto dv = numkit::coerce::viewDouble(v, scratch);
    for (keel::usize i = 0u; i < dv.size(); ++i) {
        if (dv[i] < 0.0) return true;
    }
    return false;
}

inline bool msParseScaleFlag(const Value &scale, keel::i32 argNum, keel::StringRef fn)
{
    if (scale.isUnset()) return false;
    const keel::f64 sv = argcheck::expectedReal(scale, argNum, "scale", fn);
    argcheck::expectedFlag01(sv, argNum, "scale", fn);
    return sv == 1.0;
}

inline keel::usize msParseTail(const Value &tail, keel::i32 argNum, keel::StringRef fn, bool allowScaled)
{
    if (tail.isUnset()) return 0u;
    if (allowScaled)
        return argcheck::expectedChoice(tail, {"lower", "upper", "scaledlower", "scaledupper"}, argNum, "tail", fn);
    return argcheck::expectedChoice(tail, {"lower", "upper"}, argNum, "tail", fn);
}

inline keel::f64 msParseTol(const Value &tol, keel::i32 argNum, keel::StringRef fn)
{
    if (tol.isUnset()) return 1e-15;
    const keel::f64 t = argcheck::expectedReal(tol, argNum, "tol", fn);
    argcheck::expectedPositive(t, argNum, "tol", fn);
    return t;
}

template <typename F32Fn, typename F64Fn, typename ScalarFn>
inline Value msDispatchSimdUnary(const Value &x, keel::StringRef fnName,
                                 F32Fn f32Fn, F64Fn f64Fn, ScalarFn s64Fn, keel::Allocator *mr)
{
    msValidateReal(x, fnName, "X", 1);
    const bool wantSingle = (x.type() == ValueType::SINGLE);
    if (x.isEmpty()) return Value::forDims(x.dims(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    if (wantSingle) {
        Value out = Value::forDimsUninit(x.dims(), ValueType::SINGLE, mr);
        f32Fn(x.data<keel::f32>(), out.dataMut<keel::f32>(), x.numel());
        return out;
    }
    if (x.isScalar()) return Value::scalar(s64Fn(x.toScalar()), mr);
    Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    if (x.type() == ValueType::DOUBLE) f64Fn(x.data<keel::f64>(), out.dataMut<keel::f64>(), x.numel());
    else { numkit::coerce::copyAsDouble(x, out.dataMut<keel::f64>()); f64Fn(out.data<keel::f64>(), out.dataMut<keel::f64>(), out.numel()); }
    return out;
}

template <typename ScalarFn>
inline Value msMapRealUnary(const Value &x, keel::StringRef fnName, ScalarFn fn, keel::Allocator *mr)
{
    msValidateReal(x, fnName, "X", 1);
    return numkit::mapUnaryDouble(x, fn, mr, true);
}

inline void msBroadcastShape(const Dims &a, const Dims &b, Dims &out, keel::StringRef fnName)
{
    const keel::i32 na = a.ndim();
    const keel::i32 nb = b.ndim();
    const keel::i32 nOut = keel::max(na, nb);
    keel::usize buf[Dims::kMaxRank]{};
    for (keel::i32 i = 0; i < nOut; ++i) {
        const keel::usize da = (i < na) ? a.dim(i) : 1u;
        const keel::usize db = (i < nb) ? b.dim(i) : 1u;
        if (da != db && da != 1u && db != 1u) {
            throw Error(keel::format("{}: input dimensions must broadcast compatibly.", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:size", fnName));
        }
        buf[i] = (da == 1u) ? db : da;
    }
    out = Dims(buf, nOut);
}

template <bool IsComplex = false, typename BinFn>
inline Value msBroadcastBinary(const Value &a, const Value &b, keel::StringRef fnName,
                               keel::StringRef nameA, keel::StringRef nameB,
                               BinFn fn, keel::Allocator *mr)
{
    msValidateReal(a, fnName, nameA, 1);
    msValidateReal(b, fnName, nameB, 2);
    const bool wantSingle = (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE);
    Dims outD;
    msBroadcastShape(a.dims(), b.dims(), outD, fnName);
    if (outD.numel() == 0u) {
        const ValueType vt = IsComplex
            ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
            : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return Value::forDims(outD, vt, mr);
    }
    if (outD.numel() == 1u) {
        if constexpr (IsComplex) {
            return numkit::coerce::narrowDoubleToSingleIf(Value::complexScalar(fn(a.toScalar(), b.toScalar()), mr), wantSingle, mr);
        } else {
            return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(fn(a.toScalar(), b.toScalar()), mr), wantSingle, mr);
        }
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto av = numkit::coerce::viewDouble(a, scratch);
    const auto bv = numkit::coerce::viewDouble(b, scratch);
    if constexpr (IsComplex) {
        Value out = Value::forDimsUninit(outD, ValueType::COMPLEX, mr);
        numkit::runValueBroadcast(av.data(), a.dims(), bv.data(), b.dims(), out.dataMut<keel::c64>(), outD, fn);
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    } else {
        Value out = Value::forDimsUninit(outD, ValueType::DOUBLE, mr);
        numkit::runValueBroadcast(av.data(), a.dims(), bv.data(), b.dims(), out.dataMut<keel::f64>(), outD, fn);
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }
}

template <typename BinC64Fn>
inline Value msBroadcastRealNuComplexZ(const Value &nu, const Value &z, keel::StringRef fnName,
                                       bool allowRealDemotion, BinC64Fn fn, keel::Allocator *mr)
{
    msValidateReal(nu, fnName, "nu", 1);
    msValidateNumericAllowComplex(z, fnName, "Z", 2);
    const bool wantSingle = (nu.type() == ValueType::SINGLE || nu.type() == ValueType::COMPLEX_SINGLE ||
                             z.type() == ValueType::SINGLE || z.type() == ValueType::COMPLEX_SINGLE);
    Dims outD;
    msBroadcastShape(nu.dims(), z.dims(), outD, fnName);
    if (outD.numel() == 0u) {
        return Value::forDims(outD, wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX, mr);
    }
    if (outD.numel() == 1u) {
        Value out = Value::complexScalar(fn(nu.toScalar(), z.toComplexScalar()), mr);
        out = numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
        return (allowRealDemotion && !z.isComplex()) ? numkit::coerce::narrowComplex(out, mr) : out;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto nuv = numkit::coerce::viewDouble(nu, scratch);
    const auto zv = numkit::coerce::viewComplex(z, scratch);
    Value out = Value::forDimsUninit(outD, ValueType::COMPLEX, mr);
    numkit::runValueBroadcast(nuv.data(), nu.dims(), zv.data(), z.dims(), out.dataMut<keel::c64>(), outD, fn);
    out = numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    return (allowRealDemotion && !z.isComplex()) ? numkit::coerce::narrowComplex(out, mr) : out;
}

inline Value msEvalExpint(const Value &x, keel::Allocator *mr)
{
    msValidateNumericAllowComplex(x, "expint", "X", 1);
    const bool wantSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    if (x.isEmpty()) {
        const ValueType vt = x.isComplex()
            ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
            : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return Value::forDims(x.dims(), vt, mr);
    }
    if (!x.isComplex() && !msHasNegativeReal(x)) {
        return numkit::mapUnaryDouble(x, [](keel::f64 v) { return stem::specfun::expint(v); }, mr, true);
    }
    if (x.isScalar()) {
        Value out = Value::complexScalar(stem::specfun::expint_c64(x.toComplexScalar()), mr);
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto zv = numkit::coerce::viewComplex(x, scratch);
    Value out = Value::forDimsUninit(x.dims(), ValueType::COMPLEX, mr);
    keel::c64 *dst = out.dataMut<keel::c64>();
    for (keel::usize i = 0u; i < zv.size(); ++i) dst[i] = stem::specfun::expint_c64(zv[i]);
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

template <typename TernFn>
inline Value msBroadcastTernary(const Value &a, const Value &b, const Value &c, keel::StringRef fnName,
                                keel::StringRef nameA, keel::StringRef nameB, keel::StringRef nameC,
                                TernFn fn, keel::Allocator *mr)
{
    msValidateReal(a, fnName, nameA, 1);
    msValidateReal(b, fnName, nameB, 2);
    msValidateReal(c, fnName, nameC, 3);
    const bool wantSingle = (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE || c.type() == ValueType::SINGLE);
    Dims abD, outD;
    msBroadcastShape(a.dims(), b.dims(), abD, fnName);
    msBroadcastShape(abD, c.dims(), outD, fnName);
    const keel::usize nOut = outD.numel();
    if (nOut == 0u) return Value::forDims(outD, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    if (nOut == 1u) return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(fn(a.toScalar(), b.toScalar(), c.toScalar()), mr), wantSingle, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *pa = numkit::coerce::viewDouble(a, scratch).data();
    const keel::f64 *pb = numkit::coerce::viewDouble(b, scratch).data();
    const keel::f64 *pc = numkit::coerce::viewDouble(c, scratch).data();
    const keel::i32 nd = outD.ndim();
    keel::usize sa[Dims::kMaxRank]{}, sb[Dims::kMaxRank]{}, sc[Dims::kMaxRank]{}, coords[Dims::kMaxRank]{};
    keel::usize ra = 1u, rb = 1u, rc = 1u;
    for (keel::i32 d = 0; d < nd; ++d) {
        const keel::usize da = (d < a.dims().ndim()) ? a.dims().dim(d) : 1u;
        const keel::usize db = (d < b.dims().ndim()) ? b.dims().dim(d) : 1u;
        const keel::usize dc = (d < c.dims().ndim()) ? c.dims().dim(d) : 1u;
        sa[d] = (da == 1u) ? 0u : ra; sb[d] = (db == 1u) ? 0u : rb; sc[d] = (dc == 1u) ? 0u : rc;
        ra *= da; rb *= db; rc *= dc;
    }
    Value out = Value::forDimsUninit(outD, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.dataMut<keel::f64>();
    keel::usize oa = 0u, ob = 0u, oc = 0u;
    for (keel::usize i = 0u; i < nOut; ++i) {
        dst[i] = fn(pa[oa], pb[ob], pc[oc]);
        for (keel::i32 d = 0; d < nd; ++d) {
            ++coords[d]; oa += sa[d]; ob += sb[d]; oc += sc[d];
            if (coords[d] < outD.dim(d)) break;
            oa -= coords[d] * sa[d]; ob -= coords[d] * sb[d]; oc -= coords[d] * sc[d];
            coords[d] = 0u;
        }
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

inline Value msEvalCosint(const Value &x, keel::Allocator *mr)
{
    msValidateReal(x, "cosint", "X", 1);
    const bool wantSingle = (x.type() == ValueType::SINGLE);
    if (x.isEmpty()) return Value::forDims(x.dims(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = numkit::coerce::viewDouble(x, scratch);
    if (stem::specfun::cosint_has_negative(xv)) {
        Value out = Value::forDimsUninit(x.dims(), ValueType::COMPLEX, mr);
        stem::specfun::cosint_c64_batch(xv, keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), out.numel()));
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }
    if (x.isScalar()) return numkit::coerce::narrowDoubleToSingleIf(Value::scalar(stem::specfun::cosint_real(xv[0]), mr), wantSingle, mr);
    Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    stem::specfun::cosint_real_batch(xv, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel()));
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

inline Value msEvalAiry(const Value &z, keel::i32 k, bool scale, keel::Allocator *mr)
{
    msValidateNumericAllowComplex(z, "airy", "Z", 1);
    const auto ak = keel::from_underlying<stem::specfun::AiryKind>(keel::as<keel::u8>(k));
    const bool wantSingle = (z.type() == ValueType::SINGLE || z.type() == ValueType::COMPLEX_SINGLE);
    if (z.isEmpty()) {
        const ValueType vt = z.isComplex()
            ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
            : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return Value::forDims(z.dims(), vt, mr);
    }
    if (z.isComplex()) {
        if (z.isScalar()) {
            return numkit::coerce::narrowDoubleToSingleIf(
                Value::complexScalar(stem::specfun::airy_c64(z.toComplexScalar(), ak, scale), mr),
                wantSingle, mr);
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto zv = numkit::coerce::viewComplex(z, scratch);
        Value out = Value::forDimsUninit(z.dims(), ValueType::COMPLEX, mr);
        keel::c64 *dst = out.dataMut<keel::c64>();
        for (keel::usize i = 0u; i < zv.size(); ++i) dst[i] = stem::specfun::airy_c64(zv[i], ak, scale);
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }
    bool needCx = false;
    if (scale && (k == 0 || k == 1)) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto zv = numkit::coerce::viewDouble(z, scratch);
        for (keel::usize i = 0u; i < zv.size(); ++i) { if (zv[i] < 0.0) { needCx = true; break; } }
    }
    if (!needCx) return numkit::mapUnaryDouble(z, [ak, scale](keel::f64 v) { return stem::specfun::airy(v, ak, scale); }, mr, true);
    if (z.isScalar()) {
        return numkit::coerce::narrowDoubleToSingleIf(Value::complexScalar(stem::specfun::airy_c64(z.toScalar(), ak, true), mr), wantSingle, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto zv = numkit::coerce::viewDouble(z, scratch);
    Value out = Value::forDimsUninit(z.dims(), ValueType::COMPLEX, mr);
    keel::c64 *dst = out.dataMut<keel::c64>();
    for (keel::usize i = 0u; i < zv.size(); ++i) dst[i] = stem::specfun::airy_c64(zv[i], ak, true);
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

inline Value msEvalLegendre(keel::i32 n, const Value &x, stem::specfun::LegendreNorm norm, keel::Allocator *mr)
{
    msValidateReal(x, "legendre", "X", 2);
    const bool wantSingle = (x.type() == ValueType::SINGLE);
    const keel::usize rows = keel::as<keel::usize>(n + 1), L = x.numel();
    Dims outD(rows, L);
    if (!x.dims().isVector() && L > 0u) outD = x.dims().withLeadingDims({rows});
    if (L == 0u) return Value::forDims(outD, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    Value out = Value::forDimsUninit(outD, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.dataMut<keel::f64>();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = numkit::coerce::viewDouble(x, scratch);
    for (keel::usize k = 0u; k < L; ++k) {
        if (!stem::specfun::legendre(n, xv[k], norm, keel::MutArrayRef<keel::f64>(dst + k * rows, rows)).is_ok()) {
            throw Error("legendre: input X must contain finite real values in [-1, 1].", 0, 0, "legendre", "", "numkit:legendre:domain");
        }
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

} // namespace numkit::math::detail
