// PRIVATE (src-level) internal helpers for bitwise operations.
// Never part of the public <numkit/math.hpp> API.
#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/bits.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::math::detail {

inline ValueType parseAssumedIntType(const Value &assumedType, const char *fn)
{
    if (!assumedType.isText())
        throw Error(keel::format("{}: assumedtype must be an integer class name.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badAssumedType", fn));
    const keel::String s = assumedType.toString();
    const keel::StringRef sr(s);
    if (sr.equals_ignore_ascii_case("uint8"))  return ValueType::UINT8;
    if (sr.equals_ignore_ascii_case("uint16")) return ValueType::UINT16;
    if (sr.equals_ignore_ascii_case("uint32")) return ValueType::UINT32;
    if (sr.equals_ignore_ascii_case("uint64")) return ValueType::UINT64;
    if (sr.equals_ignore_ascii_case("int8"))   return ValueType::INT8;
    if (sr.equals_ignore_ascii_case("int16"))  return ValueType::INT16;
    if (sr.equals_ignore_ascii_case("int32"))  return ValueType::INT32;
    if (sr.equals_ignore_ascii_case("int64"))  return ValueType::INT64;
    throw Error(keel::format("{}: unrecognized assumedtype '{}'.", fn, s.as_ref()),
                0, 0, fn, "", keel::format("numkit:{}:badAssumedType", fn));
}

template <typename T>
inline T checkAndCastToInt(keel::f64 xv, const char *fn)
{
    if (!keel::is_finite(xv) || keel::trunc(xv) != xv)
        throw Error(keel::format("{}: double inputs must be finite integers.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:nonIntDouble", fn));
    bool inRange = false;
    if constexpr (keel::IsSame<T, keel::u64>) {
        inRange = (xv >= 0.0 && xv < 18446744073709551616.0);
    } else if constexpr (keel::IsSame<T, keel::i64>) {
        inRange = (xv >= -9223372036854775808.0 && xv < 9223372036854775808.0);
    } else {
        inRange = (xv >= keel::as<keel::f64>(keel::Limits<T>::kMin) &&
                   xv <= keel::as<keel::f64>(keel::Limits<T>::kMax));
    }
    if (!inRange)
        throw Error(keel::format("{}: double value is out of range for assumed integer type.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:outOfRange", fn));
    return keel::as<T>(xv);
}

inline void resolveBitwiseTypes(const Value &a, const Value *bOpt, const Value &assumedType,
                                const char *fn, ValueType &opIntType, ValueType &outType)
{
    argcheck::require(a, fn, "A", 1, argcheck::kRealNumeric, argcheck::Attr::Real);
    if (a.type() == ValueType::SINGLE || a.isSparse())
        throw Error(keel::format("{}: unsupported input type '{}'.", fn, mtypeName(a.type())),
                    0, 0, fn, "", keel::format("numkit:{}:unsupportedType", fn));
    if (bOpt) {
        argcheck::require(*bOpt, fn, "B", 2, argcheck::kRealNumeric, argcheck::Attr::Real);
        if (bOpt->type() == ValueType::SINGLE || bOpt->isSparse())
            throw Error(keel::format("{}: unsupported input type '{}'.", fn, mtypeName(bOpt->type())),
                        0, 0, fn, "", keel::format("numkit:{}:unsupportedType", fn));
    }

    const ValueType ta = a.type();
    const bool intA = isIntegerType(ta);
    const ValueType tb = bOpt ? bOpt->type() : ValueType::EMPTY;
    const bool intB = bOpt && isIntegerType(tb);

    if (intA && intB && ta != tb)
        throw Error(keel::format("{}: integer inputs must be the same class.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:mixedInt", fn));
    if (intA && bOpt && !intB && (tb != ValueType::DOUBLE || !bOpt->isScalar()))
        throw Error(keel::format("{}: integer + non-scalar-double mix.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badMix", fn));
    if (intB && !intA && (ta != ValueType::DOUBLE || !a.isScalar()))
        throw Error(keel::format("{}: integer + non-scalar-double mix.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badMix", fn));

    const bool hasInt = intA || intB;
    const ValueType intClass = intA ? ta : tb;
    if (!assumedType.isUnset() && !assumedType.isEmpty()) {
        const ValueType reqType = parseAssumedIntType(assumedType, fn);
        if (hasInt && reqType != intClass)
            throw Error(keel::format("{}: assumedtype conflicts with integer input class.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:assumedTypeConflict", fn));
        opIntType = reqType;
    } else {
        opIntType = hasInt ? intClass : ValueType::UINT64;
    }
    outType = hasInt ? intClass : ValueType::DOUBLE;
}

template <typename IntT>
inline Value extractTypedOrCheckedDouble(const Value &v, ValueType targetIntType, const char *fn,
                                       keel::Allocator *mr)
{
    if (v.type() == targetIntType)
        return v;
    Value r = createLikeUninit(v, targetIntType, mr);
    if (v.isEmpty())
        return r;
    const keel::f64 *src = v.doubleData();
    IntT *dst = r.dataMut<IntT>();
    const keel::usize n = v.numel();
    for (keel::usize i = 0u; i < n; ++i)
        dst[i] = checkAndCastToInt<IntT>(src[i], fn);
    return r;
}

inline void validateBitwiseScalarInput(const Value &v, ValueType opIntType, const char *fn,
                                       keel::Allocator *mr)
{
    if (v.isEmpty() || v.type() != ValueType::DOUBLE)
        return;
    dispatchIntegerType(opIntType, [&](auto tag) {
        using IntT = decltype(tag);
        (void)extractTypedOrCheckedDouble<IntT>(v, opIntType, fn, mr);
    });
}

template <typename IntT>
inline Value castIntArrayToDouble(const Value &v, keel::Allocator *mr)
{
    if (v.isScalar())
        return Value::scalar(keel::as<keel::f64>(v.data<IntT>()[0]), mr);
    Value r = createLikeUninit(v, ValueType::DOUBLE, mr);
    const keel::usize n = v.numel();
    if (n > 0u) {
        const IntT *src = v.data<IntT>();
        keel::f64 *dst = r.doubleDataMut();
        for (keel::usize i = 0u; i < n; ++i)
            dst[i] = keel::as<keel::f64>(src[i]);
    }
    return r;
}

inline keel::i32 checkShiftInt(keel::f64 kv)
{
    if (!keel::is_finite(kv) || keel::trunc(kv) != kv)
        throw Error("bitshift: K must contain finite integers.",
                    0, 0, "bitshift", "", "numkit:bitshift:nonIntK");
    if (kv >= 65.0) return 65;
    if (kv <= -65.0) return -65;
    return keel::as<keel::i32>(kv);
}

inline keel::i32 checkBitPos(keel::f64 bv, keel::i32 maxBits, const char *fn)
{
    if (!keel::is_finite(bv) || keel::trunc(bv) != bv || bv < 1.0 || bv > keel::as<keel::f64>(maxBits))
        throw Error(keel::format("{}: BIT must be an integer between 1 and {}.", fn, maxBits),
                    0, 0, fn, "", keel::format("numkit:{}:bitOutOfRange", fn));
    return keel::as<keel::i32>(bv);
}

inline keel::u8 checkBitVal(keel::f64 vv)
{
    if (keel::is_nan(vv) || !keel::is_finite(vv) || (vv != 0.0 && vv != 1.0))
        throw Error("bitset: V must be 0, 1, or logical.",
                    0, 0, "bitset", "", "numkit:bitset:badVal");
    return vv != 0.0 ? keel::u8{1} : keel::u8{0};
}

template <typename IntT>
inline Value bitset3WayTyped(const Value &a, const Value &nVal, const Value &vVal,
                             ValueType opIntType, ValueType outType, keel::Allocator *mr)
{
    if (a.isEmpty() || nVal.isEmpty() || vVal.isEmpty()) {
        Dims d12, outD;
        if (!broadcastDimsND(a.dims(), nVal.dims(), d12) ||
            !broadcastDimsND(d12, vVal.dims(), outD)) {
            throw Error("bitset: matrix dimensions must agree.",
                        0, 0, "bitset", "", "numkit:bitset:dimagree");
        }
        return createForDims(outD, outType, mr);
    }

    Value aTyped = extractTypedOrCheckedDouble<IntT>(a, opIntType, "bitset", mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto nv = nVal.viewDouble(scratch);
    const auto vv = vVal.viewDouble(scratch);

    const keel::i32 maxBits = keel::Limits<IntT>::kBits;
    for (keel::usize i = 0u; i < nv.size(); ++i)
        (void)checkBitPos(nv[i], maxBits, "bitset");
    for (keel::usize i = 0u; i < vv.size(); ++i)
        (void)checkBitVal(vv[i]);

    Dims d12, outD;
    validateBroadcastDimsOrThrow(aTyped, nVal, d12, "bitset");
    if (!broadcastDimsND(d12, vVal.dims(), outD)) {
        throw Error("bitset: matrix dimensions must agree.",
                    0, 0, "bitset", "", "numkit:bitset:dimagree");
    }

    Value resInt = createForDimsUninit(outD, opIntType, mr);
    const IntT *ap = aTyped.data<IntT>();
    IntT *dst = resInt.dataMut<IntT>();

    const keel::i32 rank = outD.ndim();
    keel::usize sA[Dims::kMaxRank] = {}, sN[Dims::kMaxRank] = {}, sV[Dims::kMaxRank] = {};
    keel::usize stA = 1u, stN = 1u, stV = 1u;
    for (keel::i32 ax = 0; ax < rank; ++ax) {
        const keel::usize da = aTyped.dims().dim(ax);
        const keel::usize dn = nVal.dims().dim(ax);
        const keel::usize dv = vVal.dims().dim(ax);
        sA[ax] = (da <= 1u) ? 0u : stA; stA *= da;
        sN[ax] = (dn <= 1u) ? 0u : stN; stN *= dn;
        sV[ax] = (dv <= 1u) ? 0u : stV; stV *= dv;
    }

    const keel::usize total = outD.numel();
    for (keel::usize lin = 0u; lin < total; ++lin) {
        keel::usize rem = lin;
        keel::usize offA = 0u, offN = 0u, offV = 0u;
        for (keel::i32 ax = 0; ax < rank; ++ax) {
            const keel::usize ext = outD.dim(ax);
            const keel::usize c = rem % ext;
            rem /= ext;
            offA += c * sA[ax];
            offN += c * sN[ax];
            offV += c * sV[ax];
        }
        const keel::i32 bit = keel::as<keel::i32>(keel::trunc(nv[offN]));
        const keel::u64 mask = keel::u64{1} << (bit - 1);
        const keel::u64 ux = keel::as<keel::u64>(ap[offA]);
        dst[lin] = keel::as<IntT>((vv[offV] != 0.0) ? (ux | mask) : (ux & ~mask));
    }
    return (outType == ValueType::DOUBLE) ? castIntArrayToDouble<IntT>(resInt, mr) : resInt;
}

} // namespace numkit::math::detail
