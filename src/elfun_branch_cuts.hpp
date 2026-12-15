// src/elfun_branch_cuts.hpp
//
// Principal branch-cut helpers and vmath broadcast helpers for elfun TUs.
#pragma once

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>

#include <numkit/value/broadcast.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

#include "elfun_dispatch.hpp"

namespace numkit::math::elfun_detail {

inline constexpr keel::usize kVmathBroadcastTile = 256u;
inline constexpr keel::usize kVmathBroadcastParThreshold = 8192u;

template <typename T, typename BinFn>
inline void runVmathSpan(BinFn binFn,
                         const T *pa, keel::usize stA,
                         const T *pb, keel::usize stB,
                         T *dst, keel::usize n)
{
    if (n == 0u) return;
    if (stA != 0u && stB != 0u) {
        binFn(pa, pb, dst, n);
        return;
    }
    if (stA == 0u && stB == 0u) {
        const T a0 = pa[0];
        const T b0 = pb[0];
        T out0{};
        binFn(&a0, &b0, &out0, 1u);
        for (keel::usize i = 0u; i < n; ++i) dst[i] = out0;
        return;
    }
    alignas(64) T sBuf[kVmathBroadcastTile];
    const keel::usize fillN = keel::min(n, kVmathBroadcastTile);
    if (stB == 0u) {
        const T sb = pb[0];
        for (keel::usize i = 0u; i < fillN; ++i) sBuf[i] = sb;
        for (keel::usize k = 0u; k < n; k += kVmathBroadcastTile) {
            const keel::usize len = keel::min(kVmathBroadcastTile, n - k);
            binFn(pa + k, sBuf, dst + k, len);
        }
    } else {
        const T sa = pa[0];
        for (keel::usize i = 0u; i < fillN; ++i) sBuf[i] = sa;
        for (keel::usize k = 0u; k < n; k += kVmathBroadcastTile) {
            const keel::usize len = keel::min(kVmathBroadcastTile, n - k);
            binFn(sBuf, pb + k, dst + k, len);
        }
    }
}

template <typename T, typename BinFn>
inline Value runVmathBroadcastTyped(const Value &aShape, const T *pa,
                                    const Value &bShape, const T *pb,
                                    ValueType outVT, BinFn binFn, keel::Allocator *mr)
{
    if (!aShape.isScalar() && !bShape.isScalar() && aShape.dims() == bShape.dims()) {
        if (aShape.numel() == 0u)
            return createLike(aShape, outVT, mr);
        Value r = createLikeUninit(aShape, outVT, mr);
        binFn(pa, pb, r.dataMut<T>(), aShape.numel());
        return r;
    }
    if (aShape.isEmpty() || bShape.isEmpty())
        return emptyResultForBinary(aShape, bShape, outVT, mr);

    Dims outD;
    validateBroadcastDimsOrThrow(aShape, bShape, outD, "vmathBroadcast");
    Value r = createForDimsUninit(outD, outVT, mr);
    T *dst = r.dataMut<T>();
    keel::usize bufA[Dims::kMaxRank];
    keel::usize bufB[Dims::kMaxRank];
    keel::usize bufOut[Dims::kMaxRank];
    const keel::usize nA = keel::as<keel::usize>(aShape.dims().ndim());
    const keel::usize nB = keel::as<keel::usize>(bShape.dims().ndim());
    const keel::usize nO = keel::as<keel::usize>(outD.ndim());
    aShape.dims().toPaddedArray(keel::MutArrayRef<keel::usize>(bufA, nA), 1u);
    bShape.dims().toPaddedArray(keel::MutArrayRef<keel::usize>(bufB, nB), 1u);
    outD.toPaddedArray(keel::MutArrayRef<keel::usize>(bufOut, nO), 1u);
    keel::usize parThresh = kVmathBroadcastParThreshold;
#if !defined(NUMKIT_WITH_THREADS)
    parThresh = keel::Limits<keel::usize>::kMax;
#endif
    keel::vmath::broadcast_spans_nd(
        pa, keel::ArrayRef<keel::usize>(bufA, nA),
        pb, keel::ArrayRef<keel::usize>(bufB, nB),
        dst, keel::ArrayRef<keel::usize>(bufOut, nO),
        [binFn](const T *aPtr, keel::usize sA0, const T *bPtr, keel::usize sB0, T *outPtr, keel::usize n) {
            runVmathSpan<T>(binFn, aPtr, sA0, bPtr, sB0, outPtr, n);
        },
        parThresh);
    return r;
}

template <typename F32BinFn, typename F64BinFn, typename ScalarBinFn>
inline Value dispatchRealBinarySameOrBroadcast(const Value &a, const Value &b,
                                               F32BinFn f32Bin, F64BinFn f64Bin,
                                               ScalarBinFn scalarBin, keel::Allocator *mr)
{
    if (!a.isComplex() && !b.isComplex()) {
        if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
            if (a.isScalar() && b.isScalar())
                return Value::scalar(scalarBin(a.toScalar(), b.toScalar()), mr);
            return runVmathBroadcastTyped<keel::f64>(
                a, a.data<keel::f64>(), b, b.data<keel::f64>(), ValueType::DOUBLE, f64Bin, mr);
        }
        const bool aSng = (a.type() == ValueType::SINGLE);
        const bool bSng = (b.type() == ValueType::SINGLE);
        if ((aSng && bSng) ||
            (aSng && b.type() == ValueType::DOUBLE && b.isScalar()) ||
            (bSng && a.type() == ValueType::DOUBLE && a.isScalar())) {
            if (a.isScalar() && b.isScalar()) {
                Value sr = Value::matrixUninit(1u, 1u, ValueType::SINGLE, mr);
                const keel::f32 af = keel::as<keel::f32>(a.toScalar());
                const keel::f32 bf = keel::as<keel::f32>(b.toScalar());
                f32Bin(&af, &bf, sr.dataMut<keel::f32>(), 1u);
                return sr;
            }
            const keel::f32 saTmp = (!aSng) ? keel::as<keel::f32>(a.toScalar()) : 0.0f;
            const keel::f32 sbTmp = (!bSng) ? keel::as<keel::f32>(b.toScalar()) : 0.0f;
            const keel::f32 *pa = aSng ? a.data<keel::f32>() : &saTmp;
            const keel::f32 *pb = bSng ? b.data<keel::f32>() : &sbTmp;
            return runVmathBroadcastTyped<keel::f32>(
                a, pa, b, pb, ValueType::SINGLE, f32Bin, mr);
        }
    }
    return elementwiseDouble(a, b, scalarBin, mr);
}

template <typename BatchFn>
inline keel::c64 evalVmathCx1(BatchFn batchFn, const keel::c64 &c) noexcept
{
    keel::c64 out{};
    batchFn(&c, &out, 1u);
    return out;
}

template <typename R2CF32Fn, typename R2CF64Fn>
inline Value promoteRealArrayToComplexBatch(const Value &x, R2CF32Fn r2cF32, R2CF64Fn r2cF64,
                                            keel::Allocator *mr)
{
    if (x.type() == ValueType::SINGLE) {
        Value cx = createLikeUninit(x, ValueType::COMPLEX_SINGLE, mr);
        if (cx.numel() > 0u)
            r2cF32(x.data<keel::f32>(), cx.dataMut<keel::c32>(), cx.numel());
        return cx;
    }
    Value cx = createLikeUninit(x, ValueType::COMPLEX, mr);
    const keel::usize n = cx.numel();
    if (n == 0u)
        return cx;
    if (x.type() == ValueType::DOUBLE) {
        r2cF64(x.data<keel::f64>(), cx.dataMut<keel::c64>(), n);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> xv = numkit::coerce::viewDouble(x, scratch);
        r2cF64(xv.data(), cx.dataMut<keel::c64>(), n);
    }
    return cx;
}

template <typename TryF32Fn, typename TryF64Fn, typename CxBatchFn,
          typename R2CF32Fn, typename R2CF64Fn, typename CxScalarFn>
inline Value dispatchTryDomainBatch(const Value &x, Value *hint,
                                    TryF32Fn tryF32, TryF64Fn tryF64,
                                    CxBatchFn cxBatch,
                                    R2CF32Fn r2cF32, R2CF64Fn r2cF64,
                                    CxScalarFn cxScalar,
                                    keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexBatch(x, hint, cxBatch, cxScalar, mr);
    if (isIntegerType(x.type()) ||
        (x.type() != ValueType::DOUBLE && x.type() != ValueType::SINGLE &&
         x.type() != ValueType::LOGICAL && x.type() != ValueType::CHAR)) {
        throw Error("Elementary math function is not defined for integer or non-numeric inputs.");
    }

    if (x.type() == ValueType::SINGLE) {
        if (x.numel() == 0u)
            return createLike(x, ValueType::SINGLE, mr);
        Value r = allocOrSteal(x, ValueType::SINGLE, hint, mr);
        if (tryF32(x.data<keel::f32>(), r.dataMut<keel::f32>(), r.numel()))
            return r;
        return promoteRealArrayToComplexBatch(x, r2cF32, r2cF64, mr);
    }

    if (x.isScalar()) {
        const keel::f64 v = x.toScalar();
        keel::f64 out = 0.0;
        if (tryF64(&v, &out, 1u))
            return Value::scalar(out, mr);
        keel::c64 cxOut{};
        r2cF64(&v, &cxOut, 1u);
        return Value::complexScalar(cxOut, mr);
    }

    const keel::usize n = x.numel();
    if (n == 0u)
        return createLike(x, ValueType::DOUBLE, mr);
    Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    keel::f64 *dst = r.dataMut<keel::f64>();
    if (x.type() == ValueType::DOUBLE) {
        if (tryF64(x.data<keel::f64>(), dst, n))
            return r;
    } else {
        numkit::coerce::copyAsDouble(x, dst);
        if (tryF64(dst, dst, n))
            return r;
    }
    return promoteRealArrayToComplexBatch(x, r2cF32, r2cF64, mr);
}

} // namespace numkit::math::elfun_detail
