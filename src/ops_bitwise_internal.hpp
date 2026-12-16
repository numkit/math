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
#include <keel/vmath.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::math::detail {

inline ValueType parseAssumedIntType(const Value &assumedType, keel::StringRef fn)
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

[[noreturn]] inline void throwBitwiseCheckStatus(keel::vmath::BitwiseCheckStatus st, keel::StringRef fn)
{
    if (st == keel::vmath::BitwiseCheckStatus::OutOfRange) {
        throw Error(keel::format("{}: double value is out of range for assumed integer type.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:outOfRange", fn));
    }
    throw Error(keel::format("{}: double inputs must be finite integers.", fn),
                0, 0, fn, "", keel::format("numkit:{}:nonIntDouble", fn));
}

inline keel::ArrayRef<keel::usize> fillPaddedDims(const Dims &d, keel::usize (&buf)[Dims::kMaxRank]) noexcept
{
    const keel::usize n = keel::as<keel::usize>(d.ndim());
    d.toPaddedArray(keel::MutArrayRef<keel::usize>(buf, n), 1u);
    return keel::ArrayRef<keel::usize>(buf, n);
}

inline void resolveBitwiseTypes(const Value &a, const Value *bOpt, const Value &assumedType,
                                keel::StringRef fn, ValueType &opIntType, ValueType &outType)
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
inline Value extractTypedOrCheckedDouble(const Value &v, ValueType targetIntType, keel::StringRef fn,
                                       keel::Allocator *mr)
{
    if (v.type() == targetIntType)
        return v;
    Value r = createLikeUninit(v, targetIntType, mr);
    if (v.isEmpty())
        return r;
    const auto st = keel::vmath::try_double_to_int_checked<IntT>(
        v.data<keel::f64>(), r.dataMut<IntT>(), v.numel());
    if (st != keel::vmath::BitwiseCheckStatus::Ok)
        throwBitwiseCheckStatus(st, fn);
    return r;
}

inline void validateBitwiseScalarInput(const Value &v, ValueType opIntType, keel::StringRef fn,
                                       keel::Allocator *)
{
    if (v.isEmpty() || v.type() != ValueType::DOUBLE)
        return;
    dispatchIntegerType(opIntType, [&](auto tag) {
        using IntT = decltype(tag);
        const auto st = keel::vmath::try_double_to_int_checked<IntT>(
            v.data<keel::f64>(), nullptr, v.numel());
        if (st != keel::vmath::BitwiseCheckStatus::Ok)
            throwBitwiseCheckStatus(st, fn);
    });
}

template <typename IntT>
inline Value castIntArrayToDouble(const Value &v, keel::Allocator *mr)
{
    if (v.isScalar())
        return Value::scalar(keel::as<keel::f64>(v.data<IntT>()[0]), mr);
    Value r = createLikeUninit(v, ValueType::DOUBLE, mr);
    if (v.numel() > 0u)
        keel::vmath::convert<IntT, keel::f64>(v.data<IntT>(), r.dataMut<keel::f64>(), v.numel());
    return r;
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
    Dims d12, outD;
    validateBroadcastDimsOrThrow(aTyped, nVal, d12, "bitset");
    if (!broadcastDimsND(d12, vVal.dims(), outD)) {
        throw Error("bitset: matrix dimensions must agree.",
                    0, 0, "bitset", "", "numkit:bitset:dimagree");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto nv = numkit::coerce::viewDouble(nVal, scratch);
    const auto vv = numkit::coerce::viewDouble(vVal, scratch);
    Value resInt = createForDimsUninit(outD, opIntType, mr);

    keel::usize bufA[Dims::kMaxRank], bufN[Dims::kMaxRank], bufV[Dims::kMaxRank], bufOut[Dims::kMaxRank];
    const auto st = keel::vmath::bitset_broadcast_nd<IntT>(
        aTyped.data<IntT>(), fillPaddedDims(aTyped.dims(), bufA),
        nv.data(), fillPaddedDims(nVal.dims(), bufN),
        vv.data(), fillPaddedDims(vVal.dims(), bufV),
        resInt.dataMut<IntT>(), fillPaddedDims(outD, bufOut));
    if (st == keel::vmath::BitsetStatus::BitOutOfRange) {
        constexpr keel::i32 maxBits = keel::Limits<IntT>::kBits;
        throw Error(keel::format("bitset: BIT must be an integer between 1 and {}.", maxBits),
                    0, 0, "bitset", "", "numkit:bitset:bitOutOfRange");
    }
    if (st == keel::vmath::BitsetStatus::BadBitVal) {
        throw Error("bitset: V must be 0, 1, or logical.",
                    0, 0, "bitset", "", "numkit:bitset:badVal");
    }
    return (outType == ValueType::DOUBLE) ? castIntArrayToDouble<IntT>(resInt, mr) : resInt;
}

} // namespace numkit::math::detail
