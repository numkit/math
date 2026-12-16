// PRIVATE (src-level) helpers for combinatorics and number theory in numkit::math.
#pragma once

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <stem/specfun.h>

namespace numkit::math::detail {

inline ValueType mcPickIntMathType(const Value &a, const Value &b, keel::StringRef fn)
{
    argcheck::require(a, fn, "A", 1, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    argcheck::require(b, fn, "B", 2, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    const ValueType t0 = a.type(), t1 = b.type();
    const bool int0 = isIntegerType(t0), int1 = isIntegerType(t1);
    if (!int0 && !int1) return ValueType::DOUBLE;
    if (int0 && int1) {
        if (t0 != t1) {
            throw Error(keel::format("{}: integer inputs must have the same class.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:mixedInt", fn));
        }
        return t0;
    }
    if (int0 && (t1 != ValueType::DOUBLE || !b.isScalar())) {
        throw Error(keel::format("{}: integer array may only combine with a scalar double.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badMix", fn));
    }
    if (int1 && (t0 != ValueType::DOUBLE || !a.isScalar())) {
        throw Error(keel::format("{}: integer array may only combine with a scalar double.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badMix", fn));
    }
    return int0 ? t0 : t1;
}

template <typename T>
inline T mcScalarToInt(const Value &v, keel::StringRef fn)
{
    const keel::f64 d = v.toScalar();
    if (!keel::is_finite(d) || d != keel::floor(d)) {
        throw Error(keel::format("{}: inputs must be real integers.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notInteger", fn));
    }
    if (d <= keel::as<keel::f64>(keel::Limits<T>::kMin)) return keel::Limits<T>::kMin;
    if (d >= keel::as<keel::f64>(keel::Limits<T>::kMax)) return keel::Limits<T>::kMax;
    return keel::as<T>(d);
}

template <typename Fn>
inline auto mcDispatchIntType(ValueType vt, Fn &&fn)
{
    switch (vt) {
    case ValueType::INT8: return fn(keel::i8{});
    case ValueType::INT16: return fn(keel::i16{});
    case ValueType::INT32: return fn(keel::i32{});
    case ValueType::INT64: return fn(keel::i64{});
    case ValueType::UINT8: return fn(keel::u8{});
    case ValueType::UINT16: return fn(keel::u16{});
    case ValueType::UINT32: return fn(keel::u32{});
    case ValueType::UINT64: return fn(keel::u64{});
    default: throw Error("internal: expected integer ValueType");
    }
}

template <typename T>
struct McIntPairSetup {
    T aScalar{}, bScalar{};
    const T *pa = nullptr, *pb = nullptr;
    keel::usize daBuf[Dims::kMaxRank]{}, dbBuf[Dims::kMaxRank]{}, doBuf[Dims::kMaxRank]{};
    keel::usize nda = 0u, ndb = 0u, ndo = 0u;

    void init(const Value &a, const Value &b, ValueType rt, const Dims &outD,
              keel::StringRef fn, keel::ArenaTemp &scratch)
    {
        auto fill = [](const Dims &d, keel::usize (&buf)[Dims::kMaxRank], keel::usize &nd) {
            nd = keel::as<keel::usize>(d.ndim());
            for (keel::usize i = 0u; i < nd; ++i) buf[i] = d.dim(keel::as<keel::i32>(i));
        };
        fill(a.dims(), daBuf, nda);
        fill(b.dims(), dbBuf, ndb);
        fill(outD, doBuf, ndo);
        if constexpr (keel::IsSame<T, keel::f64>) {
            pa = numkit::coerce::viewDouble(a, scratch).data();
            pb = numkit::coerce::viewDouble(b, scratch).data();
        } else {
            pa = (a.type() == rt) ? a.data<T>() : (aScalar = mcScalarToInt<T>(a, fn), &aScalar);
            pb = (b.type() == rt) ? b.data<T>() : (bScalar = mcScalarToInt<T>(b, fn), &bScalar);
        }
    }
};

template <typename T>
inline void mcRequirePositiveArray(const T *ptr, keel::usize n, keel::StringRef fn)
{
    for (keel::usize i = 0u; i < n; ++i) {
        if (!(ptr[i] > T(0))) {
            throw Error(keel::format("{}: inputs must contain positive integers.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:notPositive", fn));
        }
    }
}

template <typename T>
inline Value mcRunIntGcdOrLcm(const Value &a, const Value &b, ValueType rt, const Dims &outD,
                              bool isLcm, keel::StringRef fn, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    McIntPairSetup<T> s;
    s.init(a, b, rt, outD, fn, scratch);
    if (isLcm) {
        mcRequirePositiveArray(s.pa, (a.type() == rt) ? a.numel() : 1u, fn);
        mcRequirePositiveArray(s.pb, (b.type() == rt) ? b.numel() : 1u, fn);
    }
    Value out = Value::forDimsUninit(outD, rt, mr);
    const keel::Error err = isLcm
        ? stem::specfun::lcm_broadcast<T>(s.pa, {s.daBuf, s.nda}, s.pb, {s.dbBuf, s.ndb},
                                          out.dataMut<T>(), {s.doBuf, s.ndo})
        : stem::specfun::gcd_broadcast<T>(s.pa, {s.daBuf, s.nda}, s.pb, {s.dbBuf, s.ndb},
                                          out.dataMut<T>(), {s.doBuf, s.ndo});
    if (!err.is_ok()) {
        throw Error(keel::format("{}: inputs must be real integers.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notInteger", fn));
    }
    return out;
}

template <typename T>
inline void mcRunExtGcd(const Value &a, const Value &b, ValueType rt, const Dims &outD,
                        keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    McIntPairSetup<T> s;
    s.init(a, b, rt, outD, "gcd", scratch);
    const bool wantV = outs.size() >= 3u;
    Value gOut = Value::forDimsUninit(outD, rt, mr), uOut = Value::forDimsUninit(outD, rt, mr);
    Value vOut = wantV ? Value::forDimsUninit(outD, rt, mr) : Value();
    if (!stem::specfun::ext_gcd_broadcast<T>(s.pa, {s.daBuf, s.nda}, s.pb, {s.dbBuf, s.ndb},
            gOut.dataMut<T>(), uOut.dataMut<T>(), wantV ? vOut.dataMut<T>() : nullptr, {s.doBuf, s.ndo}).is_ok()) {
        throw Error("gcd: inputs must be real integers.", 0, 0, "gcd", "", "numkit:gcd:notInteger");
    }
    outs[0] = keel::move(gOut);
    outs[1] = keel::move(uOut);
    if (wantV) outs[2] = keel::move(vOut);
}

inline Value mcGatherTypedRows(const Value &v, keel::MatRef<keel::usize> idxMat,
                               keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    const ValueType vt = v.type();
    if (cols == 0u) {
        const ValueType emptyVt = (vt == ValueType::EMPTY) ? ValueType::DOUBLE : vt;
        return Value::matrix(1u, 0u, emptyVt, mr);
    }
    if (vt == ValueType::CHAR) {
        Value out = Value::matrixUninit(rows, cols, ValueType::CHAR, mr);
        const keel::ArrayRef<char> src = v.span<char>();
        char *dst = out.dataMut<char>();
        for (keel::usize c = 0u; c < cols; ++c) {
            for (keel::usize r = 0u; r < rows; ++r) dst[c * rows + r] = src[idxMat(r, c)];
        }
        return out;
    }
    if (vt == ValueType::SINGLE) {
        Value out = Value::matrixUninit(rows, cols, ValueType::SINGLE, mr);
        const keel::f32 *src = v.data<keel::f32>();
        keel::f32 *dst = out.dataMut<keel::f32>();
        for (keel::usize c = 0u; c < cols; ++c) {
            for (keel::usize r = 0u; r < rows; ++r) dst[c * rows + r] = src[idxMat(r, c)];
        }
        return out;
    }
    if (vt == ValueType::LOGICAL) {
        Value out = Value::matrixUninit(rows, cols, ValueType::LOGICAL, mr);
        const keel::u8 *src = v.logicalSpan().data();
        keel::u8 *dst = out.logicalSpanMut().data();
        for (keel::usize c = 0u; c < cols; ++c) {
            for (keel::usize r = 0u; r < rows; ++r) dst[c * rows + r] = src[idxMat(r, c)];
        }
        return out;
    }
    if (isIntegerType(vt)) {
        return mcDispatchIntType(vt, [&](auto tag) {
            using T = decltype(tag);
            Value out = Value::matrixUninit(rows, cols, vt, mr);
            const T *src = v.data<T>();
            T *dst = out.dataMut<T>();
            for (keel::usize c = 0u; c < cols; ++c) {
                for (keel::usize r = 0u; r < rows; ++r) dst[c * rows + r] = src[idxMat(r, c)];
            }
            return out;
        });
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto src = numkit::coerce::viewDouble(v, scratch);
    Value out = Value::matrixUninit(rows, cols, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.dataMut<keel::f64>();
    for (keel::usize c = 0u; c < cols; ++c) {
        for (keel::usize r = 0u; r < rows; ++r) dst[c * rows + r] = src[idxMat(r, c)];
    }
    return out;
}

inline Value mcCastOutputClass(const Value &vDouble, ValueType targetType, keel::Allocator *mr)
{
    if (targetType == ValueType::SINGLE) return numkit::coerce::narrowDoubleToSingleIf(vDouble, true, mr);
    if (!isIntegerType(targetType)) return vDouble;
    return mcDispatchIntType(targetType, [&](auto tag) {
        using T = decltype(tag);
        Value out = Value::forDimsUninit(vDouble.dims(), targetType, mr);
        const keel::f64 *src = vDouble.data<keel::f64>();
        T *dst = out.dataMut<T>();
        for (keel::usize i = 0u; i < vDouble.numel(); ++i) {
            const keel::f64 dv = src[i];
            if (dv >= keel::as<keel::f64>(keel::Limits<T>::kMax)) dst[i] = keel::Limits<T>::kMax;
            else if (dv <= keel::as<keel::f64>(keel::Limits<T>::kMin)) dst[i] = keel::Limits<T>::kMin;
            else dst[i] = keel::as<T>(dv);
        }
        return out;
    });
}

inline void mcValidateNonNegIntArray(const Value &x, keel::StringRef fn, keel::ArenaTemp &scratch)
{
    if (x.isScalar()) {
        const keel::f64 v = x.toScalar();
        if (!keel::is_finite(v) || v < 0.0 || v != keel::floor(v)) {
            throw Error(keel::format("{}: entries of X must be real non-negative integers.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedNonnegativeInteger", fn));
        }
        return;
    }
    const auto xv = numkit::coerce::viewDouble(x, scratch);
    for (keel::usize i = 0u; i < xv.size(); ++i) {
        const keel::f64 v = xv[i];
        if (!keel::is_finite(v) || v < 0.0 || v != keel::floor(v)) {
            throw Error(keel::format("{}: entries of X must be real non-negative integers.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedNonnegativeInteger", fn));
        }
    }
}

} // namespace numkit::math::detail
