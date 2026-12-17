// src/ops_bitwise.cpp
//
// Bitwise operations (bitand, bitor, bitxor, bitshift, bitcmp, bitset, bitget).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/bits.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>

#include "ops_bitwise_internal.hpp"

namespace numkit::math {
namespace {

Dims resolveBinaryBroadcastDims(const Value &a, const Value &b, keel::StringRef fn)
{
    if (a.isScalar()) return b.dims();
    if (b.isScalar() || a.dims() == b.dims()) return a.dims();
    Dims outD;
    validateBroadcastDimsOrThrow(a, b, outD, fn);
    return outD;
}

Value runBinaryBitwise(const Value &a, const Value &b, const Value &assumedType,
                       keel::StringRef fn, keel::vmath::BitwiseBinaryOp op, keel::Allocator *mr)
{
    ValueType opIntType = ValueType::UINT64;
    ValueType outType = ValueType::DOUBLE;
    detail::resolveBitwiseTypes(a, &b, assumedType, fn, opIntType, outType);
    return dispatchIntegerType(opIntType, [&](auto tag) {
        using IntT = decltype(tag);
        if (a.isEmpty() || b.isEmpty()) {
            detail::validateBitwiseScalarInput(a, opIntType, fn, mr);
            detail::validateBitwiseScalarInput(b, opIntType, fn, mr);
            return emptyResultForBinary(a, b, outType, mr);
        }
        Value aTyped = detail::extractTypedOrCheckedDouble<IntT>(a, opIntType, fn, mr);
        Value bTyped = detail::extractTypedOrCheckedDouble<IntT>(b, opIntType, fn, mr);
        const Dims outD = resolveBinaryBroadcastDims(aTyped, bTyped, fn);
        Value resInt = createForDimsUninit(outD, opIntType, mr);
        keel::usize bufA[Dims::kMaxRank], bufB[Dims::kMaxRank], bufOut[Dims::kMaxRank];
        keel::vmath::bit_binary_nd<IntT>(
            op,
            aTyped.data<IntT>(), detail::fillPaddedDims(aTyped.dims(), bufA),
            bTyped.data<IntT>(), detail::fillPaddedDims(bTyped.dims(), bufB),
            resInt.dataMut<IntT>(), detail::fillPaddedDims(outD, bufOut));
        return (outType == ValueType::DOUBLE) ? detail::castIntArrayToDouble<IntT>(resInt, mr) : resInt;
    });
}

} // namespace

Value bitand_(const Value &a, const Value &b, keel::Allocator *mr)
{
    return bitand_(a, b, Value(), mr);
}

Value bitand_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr)
{
    return runBinaryBitwise(a, b, assumedType, "bitand", keel::vmath::BitwiseBinaryOp::And, mr);
}

Value bitor_(const Value &a, const Value &b, keel::Allocator *mr)
{
    return bitor_(a, b, Value(), mr);
}

Value bitor_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr)
{
    return runBinaryBitwise(a, b, assumedType, "bitor", keel::vmath::BitwiseBinaryOp::Or, mr);
}

Value bitxor_(const Value &a, const Value &b, keel::Allocator *mr)
{
    return bitxor_(a, b, Value(), mr);
}

Value bitxor_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr)
{
    return runBinaryBitwise(a, b, assumedType, "bitxor", keel::vmath::BitwiseBinaryOp::Xor, mr);
}

Value bitshift(const Value &a, const Value &k, keel::Allocator *mr)
{
    return bitshift(a, k, Value(), mr);
}

Value bitshift(const Value &a, const Value &k, const Value &assumedType, keel::Allocator *mr)
{
    argcheck::require(k, "bitshift", "K", 2, argcheck::kRealNumeric, argcheck::Attr::Real);
    ValueType opIntType = ValueType::UINT64;
    ValueType outType = ValueType::DOUBLE;
    detail::resolveBitwiseTypes(a, nullptr, assumedType, "bitshift", opIntType, outType);
    return dispatchIntegerType(opIntType, [&](auto tag) {
        using IntT = decltype(tag);
        if (a.isEmpty() || k.isEmpty())
            return emptyResultForBinary(a, k, outType, mr);
        Value aTyped = detail::extractTypedOrCheckedDouble<IntT>(a, opIntType, "bitshift", mr);
        const Dims outD = resolveBinaryBroadcastDims(aTyped, k, "bitshift");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> kv = coerce::viewDouble(k, scratch);
        Value resInt = createForDimsUninit(outD, opIntType, mr);
        keel::usize bufA[Dims::kMaxRank], bufK[Dims::kMaxRank], bufOut[Dims::kMaxRank];
        if (!keel::vmath::bitshift_broadcast_nd<IntT>(
                aTyped.data<IntT>(), detail::fillPaddedDims(aTyped.dims(), bufA),
                kv.data(), detail::fillPaddedDims(k.dims(), bufK),
                resInt.dataMut<IntT>(), detail::fillPaddedDims(outD, bufOut))) {
            throw Error("bitshift: K must contain finite integers.",
                        0, 0, "bitshift", "", "numkit:bitshift:nonIntK");
        }
        return (outType == ValueType::DOUBLE) ? detail::castIntArrayToDouble<IntT>(resInt, mr) : resInt;
    });
}

Value bitcmp(const Value &a, keel::i32 width, keel::Allocator *mr)
{
    if (width < 1 || width > 64)
        throw Error("bitcmp: width must be between 1 and 64",
                    0, 0, "bitcmp", "", "numkit:bitcmp:badWidth");
    argcheck::require(a, "bitcmp", "A", 1, argcheck::kRealNumeric, argcheck::Attr::Real);
    if (isIntegerType(a.type())) {
        if (a.isEmpty())
            return createLike(a, a.type(), mr);
        return dispatchIntegerType(a.type(), [&](auto tag) {
            using T = decltype(tag);
            Value r = createLikeUninit(a, a.type(), mr);
            keel::vmath::bit_cmp_width_n<T>(a.data<T>(), r.dataMut<T>(), a.numel(), width);
            return r;
        });
    }
    if (a.type() == ValueType::DOUBLE) {
        if (a.isEmpty())
            return createLike(a, ValueType::DOUBLE, mr);
        if (a.isScalar()) {
            const keel::f64 xv = a.toScalar();
            keel::f64 out = 0.0;
            const auto st = keel::vmath::try_bit_cmp_width_f64(&xv, &out, 1u, width);
            if (st != keel::vmath::BitwiseCheckStatus::Ok)
                detail::throwBitwiseCheckStatus(st, "bitcmp");
            return Value::scalar(out, mr);
        }
        Value r = createLikeUninit(a, ValueType::DOUBLE, mr);
        const auto st = keel::vmath::try_bit_cmp_width_f64(a.data<keel::f64>(), r.dataMut<keel::f64>(), a.numel(), width);
        if (st != keel::vmath::BitwiseCheckStatus::Ok)
            detail::throwBitwiseCheckStatus(st, "bitcmp");
        return r;
    }
    if (a.isEmpty())
        return createLike(a, ValueType::SINGLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto dv = coerce::viewDouble(a, scratch);
    Value r = createLikeUninit(a, ValueType::DOUBLE, scratch.allocator());
    const auto st = keel::vmath::try_bit_cmp_width_f64(dv.data(), r.dataMut<keel::f64>(), dv.size(), width);
    if (st != keel::vmath::BitwiseCheckStatus::Ok)
        detail::throwBitwiseCheckStatus(st, "bitcmp");
    return numkit::coerce::narrowDoubleToSingle(r, mr);
}

Value bitcmp(const Value &a, const Value &assumedTypeOrWidth, keel::Allocator *mr)
{
    if (!assumedTypeOrWidth.isUnset() && !assumedTypeOrWidth.isEmpty() && !assumedTypeOrWidth.isText()) {
        const keel::f64 wv = argcheck::expectedReal(assumedTypeOrWidth, 2u, "width", "bitcmp");
        keel::discard(argcheck::expectedInteger(wv, 2u, "width", "bitcmp"));
        argcheck::expectedBetween(wv, 1.0, 64.0, 2u, "width", "bitcmp");
        return bitcmp(a, keel::as<keel::i32>(wv), mr);
    }
    ValueType opIntType = ValueType::UINT64;
    ValueType outType = ValueType::DOUBLE;
    detail::resolveBitwiseTypes(a, nullptr, assumedTypeOrWidth, "bitcmp", opIntType, outType);
    return dispatchIntegerType(opIntType, [&](auto tag) {
        using IntT = decltype(tag);
        if (a.isEmpty())
            return createLike(a, outType, mr);
        Value aTyped = detail::extractTypedOrCheckedDouble<IntT>(a, opIntType, "bitcmp", mr);
        Value resInt = createLikeUninit(aTyped, opIntType, mr);
        keel::vmath::bit_not_n<IntT>(aTyped.data<IntT>(), resInt.dataMut<IntT>(), aTyped.numel());
        return (outType == ValueType::DOUBLE) ? detail::castIntArrayToDouble<IntT>(resInt, mr) : resInt;
    });
}

Value bitset(const Value &a, const Value &n, const Value &val, const Value &assumedType, keel::Allocator *mr)
{
    Value vArg = val;
    Value typeArg = assumedType;
    if (!val.isUnset() && val.isText() && assumedType.isUnset()) {
        typeArg = val;
        vArg = Value::scalar(1.0, mr);
    } else if (vArg.isUnset()) {
        vArg = Value::scalar(1.0, mr);
    }
    argcheck::require(n, "bitset", "bit", 2, argcheck::kRealNumeric, argcheck::Attr::Real);
    argcheck::require(vArg, "bitset", "V", 3, argcheck::kNumericLogicalChar, argcheck::Attr::Real);

    ValueType opIntType = ValueType::UINT64;
    ValueType outType = ValueType::DOUBLE;
    detail::resolveBitwiseTypes(a, nullptr, typeArg, "bitset", opIntType, outType);
    return dispatchIntegerType(opIntType, [&](auto tag) {
        using IntT = decltype(tag);
        return detail::bitset3WayTyped<IntT>(a, n, vArg, opIntType, outType, mr);
    });
}

Value bitset(const Value &a, const Value &n, const Value &val, keel::Allocator *mr)
{
    return bitset(a, n, val, Value(), mr);
}

Value bitget(const Value &a, const Value &n, const Value &assumedType, keel::Allocator *mr)
{
    argcheck::require(n, "bitget", "bit", 2, argcheck::kRealNumeric, argcheck::Attr::Real);
    ValueType opIntType = ValueType::UINT64;
    ValueType outType = ValueType::DOUBLE;
    detail::resolveBitwiseTypes(a, nullptr, assumedType, "bitget", opIntType, outType);
    return dispatchIntegerType(opIntType, [&](auto tag) {
        using IntT = decltype(tag);
        if (a.isEmpty() || n.isEmpty())
            return emptyResultForBinary(a, n, outType, mr);
        Value aTyped = detail::extractTypedOrCheckedDouble<IntT>(a, opIntType, "bitget", mr);
        const Dims outD = resolveBinaryBroadcastDims(aTyped, n, "bitget");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> nv = coerce::viewDouble(n, scratch);
        Value resInt = createForDimsUninit(outD, opIntType, mr);
        keel::usize bufA[Dims::kMaxRank], bufN[Dims::kMaxRank], bufOut[Dims::kMaxRank];
        if (!keel::vmath::bitget_broadcast_nd<IntT>(
                aTyped.data<IntT>(), detail::fillPaddedDims(aTyped.dims(), bufA),
                nv.data(), detail::fillPaddedDims(n.dims(), bufN),
                resInt.dataMut<IntT>(), detail::fillPaddedDims(outD, bufOut))) {
            constexpr keel::i32 maxBits = keel::Limits<IntT>::kBits;
            throw Error(keel::format("bitget: BIT must be an integer between 1 and {}.", maxBits),
                        0, 0, "bitget", "", "numkit:bitget:bitOutOfRange");
        }
        return (outType == ValueType::DOUBLE) ? detail::castIntArrayToDouble<IntT>(resInt, mr) : resInt;
    });
}

Value bitget(const Value &a, const Value &n, keel::Allocator *mr)
{
    return bitget(a, n, Value(), mr);
}

} // namespace numkit::math
