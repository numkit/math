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

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>

#include "ops_bitwise_internal.hpp"

namespace numkit::math {
namespace {

template <typename T>
Value makeTypedScalar(ValueType vt, T val, keel::Allocator *mr)
{
    if constexpr (keel::IsSame<T, keel::f64>) {
        return Value::scalar(val, mr);
    } else {
        auto r = Value::matrixUninit(1u, 1u, vt, mr);
        r.dataMut<T>()[0] = val;
        return r;
    }
}

template <typename IntT, typename IndexCheck, typename Op>
Value applyTypedAndIndex(const Value &a, const Value &idx, ValueType opIntType, ValueType outType,
                         const char *fn, IndexCheck idxCheck, Op op, keel::Allocator *mr)
{
    if (a.isEmpty() || idx.isEmpty())
        return emptyResultForBinary(a, idx, outType, mr);

    Value aTyped = detail::extractTypedOrCheckedDouble<IntT>(a, opIntType, fn, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> idxv = idx.viewDouble(scratch);
    const IntT *ap = aTyped.data<IntT>();

    if (aTyped.isScalar() && idx.isScalar()) {
        const keel::i32 ii = idxCheck(idxv[0]);
        const IntT res = op(ap[0], ii);
        return (outType == ValueType::DOUBLE)
            ? Value::scalar(keel::as<keel::f64>(res), mr)
            : makeTypedScalar<IntT>(outType, res, mr);
    }

    Value resInt;
    if (aTyped.isScalar()) {
        resInt = createLikeUninit(idx, opIntType, mr);
        const IntT sa = ap[0];
        keel::transform(idxv, [&](keel::f64 iv) -> IntT { return op(sa, idxCheck(iv)); },
                        keel::MutArrayRef<IntT>(resInt.dataMut<IntT>(), idx.numel()));
    } else if (idx.isScalar()) {
        resInt = createLikeUninit(aTyped, opIntType, mr);
        const keel::i32 si = idxCheck(idxv[0]);
        const keel::usize n = aTyped.numel();
        keel::transform(keel::ArrayRef<IntT>(ap, n), [&](IntT xv) -> IntT { return op(xv, si); },
                        keel::MutArrayRef<IntT>(resInt.dataMut<IntT>(), n));
    } else {
        Dims outD;
        validateBroadcastDimsOrThrow(aTyped, idx, outD, fn);
        resInt = createForDimsUninit(outD, opIntType, mr);
        IntT *dst = resInt.dataMut<IntT>();
        forEachNDPair(aTyped.dims(), idx.dims(), outD, [&](keel::usize outIdx, keel::usize aOff, keel::usize bOff) {
            dst[outIdx] = op(ap[aOff], idxCheck(idxv[bOff]));
        });
    }
    return (outType == ValueType::DOUBLE) ? detail::castIntArrayToDouble<IntT>(resInt, mr) : resInt;
}

template <typename IntOp>
Value runBinaryBitwise(const Value &a, const Value &b, const Value &assumedType,
                       const char *fn, IntOp intOp, keel::Allocator *mr)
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
        Value resInt = elementwiseTyped<IntT>(aTyped, bTyped, opIntType,
                                              [&](IntT x, IntT y) -> IntT { return intOp(x, y); }, mr);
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
    return runBinaryBitwise(
        a, b, assumedType, "bitand",
        []<typename T>(T x, T y) -> T { return keel::as<T>(x & y); }, mr);
}

Value bitor_(const Value &a, const Value &b, keel::Allocator *mr)
{
    return bitor_(a, b, Value(), mr);
}

Value bitor_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr)
{
    return runBinaryBitwise(
        a, b, assumedType, "bitor",
        []<typename T>(T x, T y) -> T { return keel::as<T>(x | y); }, mr);
}

Value bitxor_(const Value &a, const Value &b, keel::Allocator *mr)
{
    return bitxor_(a, b, Value(), mr);
}

Value bitxor_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr)
{
    return runBinaryBitwise(
        a, b, assumedType, "bitxor",
        []<typename T>(T x, T y) -> T { return keel::as<T>(x ^ y); }, mr);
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
        return applyTypedAndIndex<IntT>(
            a, k, opIntType, outType, "bitshift",
            [](keel::f64 kv) { return detail::checkShiftInt(kv); },
            [](IntT x, keel::i32 shift) -> IntT { return keel::bit_shift<IntT>(x, shift); }, mr);
    });
}

Value bitcmp(const Value &a, keel::i32 width, keel::Allocator *mr)
{
    if (width < 1 || width > 64)
        throw Error("bitcmp: width must be between 1 and 64",
                    0, 0, "bitcmp", "", "numkit:bitcmp:badWidth");
    argcheck::require(a, "bitcmp", "A", 1, argcheck::kRealNumeric, argcheck::Attr::Real);
    const keel::u64 mask = keel::low_bits_mask<keel::u64>(keel::as<keel::u32>(width));
    if (isIntegerType(a.type())) {
        return dispatchIntegerType(a.type(), [&](auto tag) {
            using T = decltype(tag);
            return unaryTyped<T>(a, a.type(), [mask](T v) -> T {
                return keel::as<T>((~keel::as<keel::u64>(v)) & mask);
            }, mr);
        });
    }
    return unaryDouble(a, [mask](keel::f64 xv) {
        const keel::u64 v = detail::checkAndCastToInt<keel::u64>(xv, "bitcmp");
        return keel::as<keel::f64>((~v) & mask);
    }, mr);
}

Value bitcmp(const Value &a, const Value &assumedTypeOrWidth, keel::Allocator *mr)
{
    if (!assumedTypeOrWidth.isUnset() && !assumedTypeOrWidth.isEmpty() && !assumedTypeOrWidth.isText()) {
        const keel::f64 wv = argcheck::expectedReal(assumedTypeOrWidth, 2u, "width", "bitcmp");
        argcheck::expectedInteger(wv, 2u, "width", "bitcmp");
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
        Value resInt = unaryTyped<IntT>(aTyped, opIntType, [](IntT v) -> IntT { return keel::as<IntT>(~v); }, mr);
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
        constexpr keel::i32 maxBits = keel::Limits<IntT>::kBits;
        return applyTypedAndIndex<IntT>(
            a, n, opIntType, outType, "bitget",
            [maxBits](keel::f64 bv) { return detail::checkBitPos(bv, maxBits, "bitget"); },
            [](IntT x, keel::i32 bit) -> IntT {
                return keel::as<IntT>((keel::as<keel::u64>(x) >> (bit - 1)) & 1ULL);
            }, mr);
    });
}

Value bitget(const Value &a, const Value &n, keel::Allocator *mr)
{
    return bitget(a, n, Value(), mr);
}

} // namespace numkit::math
