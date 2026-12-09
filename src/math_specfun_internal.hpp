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

inline keel::f64 msIerrF64(keel::f64 v) noexcept { return keel::is_nan(v) ? 5.0 : (keel::is_inf(v) ? 2.0 : 0.0); }
inline keel::f64 msIerrC64(keel::c64 v) noexcept { return (keel::is_nan(v.real()) || keel::is_nan(v.imag())) ? 5.0 : ((keel::is_inf(v.real()) || keel::is_inf(v.imag())) ? 2.0 : 0.0); }

inline Value msComputeIerr(const Value &w, keel::Allocator *mr)
{
    const keel::usize n = w.numel();
    if (n == 0u) return Value::forDims(w.dims(), ValueType::DOUBLE, mr);
    if (w.isScalar()) return Value::scalar(w.isComplex() ? msIerrC64(w.toComplexScalar()) : msIerrF64(w.toScalar()), mr);
    Value out = Value::forDimsUninit(w.dims(), ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    if (w.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto wv = w.viewComplex(scratch);
        for (keel::usize i = 0u; i < n; ++i) dst[i] = msIerrC64(wv[i]);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto wv = w.viewDouble(scratch);
        for (keel::usize i = 0u; i < n; ++i) dst[i] = msIerrF64(wv[i]);
    }
    return out;
}

inline void msEmitWithIerr(Value &&w, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    outs[0] = keel::move(w);
    if (outs.size() >= 2u) outs[1] = msComputeIerr(outs[0], mr);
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
        f32Fn(x.singleData(), out.singleDataMut(), x.numel());
        return out;
    }
    if (x.isScalar()) return Value::scalar(s64Fn(x.toScalar()), mr);
    Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    if (x.type() == ValueType::DOUBLE) f64Fn(x.doubleData(), out.doubleDataMut(), x.numel());
    else { x.copyAsDouble(out.doubleDataMut()); f64Fn(out.doubleData(), out.doubleDataMut(), out.numel()); }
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
            return numkit::narrowDoubleToSingleIf(Value::complexScalar(fn(a.toScalar(), b.toScalar()), mr), wantSingle, mr);
        } else {
            return numkit::narrowDoubleToSingleIf(Value::scalar(fn(a.toScalar(), b.toScalar()), mr), wantSingle, mr);
        }
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto av = a.viewDouble(scratch);
    const auto bv = b.viewDouble(scratch);
    if constexpr (IsComplex) {
        Value out = Value::forDimsUninit(outD, ValueType::COMPLEX, mr);
        numkit::runValueBroadcast(av.data(), a.dims(), bv.data(), b.dims(), out.complexDataMut(), outD, fn);
        return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
    } else {
        Value out = Value::forDimsUninit(outD, ValueType::DOUBLE, mr);
        numkit::runValueBroadcast(av.data(), a.dims(), bv.data(), b.dims(), out.doubleDataMut(), outD, fn);
        return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
    }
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
    if (nOut == 1u) return numkit::narrowDoubleToSingleIf(Value::scalar(fn(a.toScalar(), b.toScalar(), c.toScalar()), mr), wantSingle, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *pa = a.viewDouble(scratch).data();
    const keel::f64 *pb = b.viewDouble(scratch).data();
    const keel::f64 *pc = c.viewDouble(scratch).data();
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
    keel::f64 *dst = out.doubleDataMut();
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
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
}

inline Value msEvalCosint(const Value &x, keel::Allocator *mr)
{
    msValidateReal(x, "cosint", "X", 1);
    const bool wantSingle = (x.type() == ValueType::SINGLE);
    if (x.isEmpty()) return Value::forDims(x.dims(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    if (stem::specfun::cosint_has_negative(xv)) {
        Value out = Value::forDimsUninit(x.dims(), ValueType::COMPLEX, mr);
        stem::specfun::cosint_c64_batch(xv, keel::MutArrayRef<keel::c64>(out.complexDataMut(), out.numel()));
        return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
    }
    if (x.isScalar()) return numkit::narrowDoubleToSingleIf(Value::scalar(stem::specfun::cosint_real(xv[0]), mr), wantSingle, mr);
    Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    stem::specfun::cosint_real_batch(xv, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel()));
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
}

inline Value msEvalAiry(const Value &z, keel::i32 k, bool scale, keel::Allocator *mr)
{
    msValidateReal(z, "airy", "Z", 1);
    const auto ak = keel::from_underlying<stem::specfun::AiryKind>(keel::as<keel::u8>(k));
    const bool wantSingle = (z.type() == ValueType::SINGLE);
    if (z.isEmpty()) return Value::forDims(z.dims(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    bool needCx = false;
    if (scale && (k == 0 || k == 1)) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto zv = z.viewDouble(scratch);
        for (keel::usize i = 0u; i < zv.size(); ++i) { if (zv[i] < 0.0) { needCx = true; break; } }
    }
    if (!needCx) return numkit::mapUnaryDouble(z, [ak, scale](keel::f64 v) { return stem::specfun::airy(v, ak, scale); }, mr, true);
    if (z.isScalar()) {
        return numkit::narrowDoubleToSingleIf(Value::complexScalar(stem::specfun::airy_c64(z.toScalar(), ak, true), mr), wantSingle, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto zv = z.viewDouble(scratch);
    Value out = Value::forDimsUninit(z.dims(), ValueType::COMPLEX, mr);
    keel::c64 *dst = out.complexDataMut();
    for (keel::usize i = 0u; i < zv.size(); ++i) dst[i] = stem::specfun::airy_c64(zv[i], ak, true);
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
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
    keel::f64 *dst = out.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    for (keel::usize k = 0u; k < L; ++k) {
        if (!stem::specfun::legendre(n, xv[k], norm, keel::MutArrayRef<keel::f64>(dst + k * rows, rows)).is_ok()) {
            throw Error("legendre: input X must contain finite real values in [-1, 1].", 0, 0, "legendre", "", "numkit:legendre:domain");
        }
    }
    return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
}

inline ValueType msPickIntMathType(const Value &a, const Value &b, keel::StringRef fn)
{
    msValidateReal(a, fn, "A", 1);
    msValidateReal(b, fn, "B", 2);
    const ValueType t0 = a.type(), t1 = b.type();
    const bool int0 = isIntegerType(t0), int1 = isIntegerType(t1);
    if (!int0 && !int1) return ValueType::DOUBLE;
    if (int0 && int1) {
        if (t0 != t1) throw Error(keel::format("{}: integer inputs must have the same class.", fn), 0, 0, fn, "", keel::format("numkit:{}:mixedInt", fn));
        return t0;
    }
    if (int0 && (t1 != ValueType::DOUBLE || !b.isScalar()))
        throw Error(keel::format("{}: integer array may only combine with a scalar double.", fn), 0, 0, fn, "", keel::format("numkit:{}:badMix", fn));
    if (int1 && (t0 != ValueType::DOUBLE || !a.isScalar()))
        throw Error(keel::format("{}: integer array may only combine with a scalar double.", fn), 0, 0, fn, "", keel::format("numkit:{}:badMix", fn));
    return int0 ? t0 : t1;
}

template <typename T>
inline T msScalarToInt(const Value &v, keel::StringRef fn)
{
    const keel::f64 d = v.toScalar();
    if (!keel::is_finite(d) || d != keel::floor(d))
        throw Error(keel::format("{}: inputs must be real integers.", fn), 0, 0, fn, "", keel::format("numkit:{}:notInteger", fn));
    if (d <= keel::as<keel::f64>(keel::Limits<T>::kMin)) return keel::Limits<T>::kMin;
    if (d >= keel::as<keel::f64>(keel::Limits<T>::kMax)) return keel::Limits<T>::kMax;
    return keel::as<T>(d);
}

template <typename Fn>
inline auto msDispatchIntType(ValueType vt, Fn &&fn)
{
    switch (vt) {
    case ValueType::INT8: return fn(keel::i8{});   case ValueType::INT16: return fn(keel::i16{});
    case ValueType::INT32: return fn(keel::i32{}); case ValueType::INT64: return fn(keel::i64{});
    case ValueType::UINT8: return fn(keel::u8{});  case ValueType::UINT16: return fn(keel::u16{});
    case ValueType::UINT32: return fn(keel::u32{}); case ValueType::UINT64: return fn(keel::u64{});
    default: throw Error("internal: expected integer ValueType");
    }
}

template <typename T>
struct MsIntPairSetup {
    T aScalar{}, bScalar{};
    const T *pa = nullptr, *pb = nullptr;
    keel::usize daBuf[Dims::kMaxRank]{}, dbBuf[Dims::kMaxRank]{}, doBuf[Dims::kMaxRank]{};
    keel::usize nda = 0u, ndb = 0u, ndo = 0u;
    void init(const Value &a, const Value &b, ValueType rt, const Dims &outD, keel::StringRef fn, keel::ArenaTemp &scratch) {
        auto fill = [](const Dims &d, keel::usize (&buf)[Dims::kMaxRank], keel::usize &nd) {
            nd = keel::as<keel::usize>(d.ndim());
            for (keel::usize i = 0u; i < nd; ++i) buf[i] = d.dim(keel::as<keel::i32>(i));
        };
        fill(a.dims(), daBuf, nda); fill(b.dims(), dbBuf, ndb); fill(outD, doBuf, ndo);
        if constexpr (keel::IsSame<T, keel::f64>) {
            pa = a.viewDouble(scratch).data(); pb = b.viewDouble(scratch).data();
        } else {
            pa = (a.type() == rt) ? a.data<T>() : (aScalar = msScalarToInt<T>(a, fn), &aScalar);
            pb = (b.type() == rt) ? b.data<T>() : (bScalar = msScalarToInt<T>(b, fn), &bScalar);
        }
    }
};

template <typename T>
inline Value msRunIntGcdOrLcm(const Value &a, const Value &b, ValueType rt, const Dims &outD,
                              bool isLcm, keel::StringRef fn, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    MsIntPairSetup<T> s;
    s.init(a, b, rt, outD, fn, scratch);
    Value out = Value::forDimsUninit(outD, rt, mr);
    const keel::Error err = isLcm
        ? stem::specfun::lcm_broadcast<T>(s.pa, {s.daBuf, s.nda}, s.pb, {s.dbBuf, s.ndb}, out.dataMut<T>(), {s.doBuf, s.ndo})
        : stem::specfun::gcd_broadcast<T>(s.pa, {s.daBuf, s.nda}, s.pb, {s.dbBuf, s.ndb}, out.dataMut<T>(), {s.doBuf, s.ndo});
    if (!err.is_ok()) throw Error(keel::format("{}: inputs must be real integers.", fn), 0, 0, fn, "", keel::format("numkit:{}:notInteger", fn));
    return out;
}

template <typename T>
inline void msRunExtGcd(const Value &a, const Value &b, ValueType rt, const Dims &outD,
                        keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    MsIntPairSetup<T> s;
    s.init(a, b, rt, outD, "gcd", scratch);
    const bool wantV = outs.size() >= 3u;
    Value gOut = Value::forDimsUninit(outD, rt, mr), uOut = Value::forDimsUninit(outD, rt, mr);
    Value vOut = wantV ? Value::forDimsUninit(outD, rt, mr) : Value();
    if (!stem::specfun::ext_gcd_broadcast<T>(s.pa, {s.daBuf, s.nda}, s.pb, {s.dbBuf, s.ndb},
            gOut.dataMut<T>(), uOut.dataMut<T>(), wantV ? vOut.dataMut<T>() : nullptr, {s.doBuf, s.ndo}).is_ok()) {
        throw Error("gcd: inputs must be real integers.", 0, 0, "gcd", "", "numkit:gcd:notInteger");
    }
    outs[0] = keel::move(gOut); outs[1] = keel::move(uOut);
    if (wantV) outs[2] = keel::move(vOut);
}

} // namespace numkit::math::detail
