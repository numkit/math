// src/elfun_dispatch.hpp
//
// Shared Value <-> keel::vmath unary dispatch helpers for elfun TUs.
#pragma once

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/vmath.h>

#include <numkit/value/broadcast.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::math::elfun_detail {

inline constexpr keel::usize kCxParallelThreshold = 4096u;

inline bool canStealHint(const Value &x, ValueType outType, const Value *hint) noexcept
{
    if (!hint || hint == &x)
        return false;
    if (!hint->isUniquelyOwnedDense(outType) || hint->dims() != x.dims())
        return false;
    if (hint->sharesStorageWith(x))
        return false;
    return true;
}

inline Value allocOrSteal(const Value &x, ValueType outType, Value *hint,
                          keel::Allocator *mr)
{
    if (x.numel() == 0u)
        return createLike(x, outType, mr);
    if (canStealHint(x, outType, hint))
        return keel::move(*hint);
    return createLikeUninit(x, outType, mr);
}

inline Value finishComplexResult(Value &&r, keel::Allocator *mr)
{
    const keel::usize n = r.numel();
    if (n == 0u)
        return keel::move(r);
    if (r.type() == ValueType::COMPLEX_SINGLE) {
        if (!keel::vmath::all_imag_zero(r.data<keel::c32>(), n))
            return keel::move(r);
        return numkit::coerce::narrowComplex(keel::move(r), mr);
    }
    if (!keel::vmath::all_imag_zero(r.data<keel::c64>(), n))
        return keel::move(r);
    return numkit::coerce::narrowComplex(keel::move(r), mr);
}

template <typename ComplexScalarFn>
inline Value dispatchComplexScalarLoop(const Value &x, Value *hint,
                                       ComplexScalarFn cxScalarFn, keel::Allocator *mr)
{
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        if (x.isScalar()) {
            const keel::c64 w = cxScalarFn(numkit::coerce::toComplex(x));
            return numkit::coerce::narrowComplex(
                Value::complexSingleScalar(keel::as<keel::f32>(w.real()),
                                           keel::as<keel::f32>(w.imag()), mr),
                mr);
        }
        Value r = allocOrSteal(x, ValueType::COMPLEX_SINGLE, hint, mr);
        const keel::usize n = r.numel();
        if (n == 0u)
            return r;
        runValueUnaryMap(
            x.data<keel::c32>(), r.dataMut<keel::c32>(), n,
            [cxScalarFn](const keel::c32 &z) -> keel::c32 {
                const keel::c64 w = cxScalarFn(
                    keel::c64(keel::as<keel::f64>(z.real()), keel::as<keel::f64>(z.imag())));
                return keel::c32(keel::as<keel::f32>(w.real()), keel::as<keel::f32>(w.imag()));
            },
            kCxParallelThreshold);
        return finishComplexResult(keel::move(r), mr);
    }
    if (x.isScalar())
        return numkit::coerce::narrowComplex(Value::complexScalar(cxScalarFn(numkit::coerce::toComplex(x)), mr), mr);

    Value r = allocOrSteal(x, ValueType::COMPLEX, hint, mr);
    const keel::usize n = r.numel();
    if (n == 0u)
        return r;
    runValueUnaryMap(x.data<keel::c64>(), r.dataMut<keel::c64>(), n, cxScalarFn, kCxParallelThreshold);
    return finishComplexResult(keel::move(r), mr);
}

template <typename ComplexBatchFn, typename ComplexScalarFn>
inline Value dispatchComplexBatch(const Value &x, Value *hint,
                                  ComplexBatchFn cxBatchFn, ComplexScalarFn cxScalarFn,
                                  keel::Allocator *mr)
{
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        Value r = allocOrSteal(x, ValueType::COMPLEX_SINGLE, hint, mr);
        const keel::usize n = r.numel();
        if (n == 0u)
            return r;
        cxBatchFn(x.data<keel::c32>(), r.dataMut<keel::c32>(), n);
        return finishComplexResult(keel::move(r), mr);
    }
    if (x.isScalar())
        return numkit::coerce::narrowComplex(Value::complexScalar(cxScalarFn(numkit::coerce::toComplex(x)), mr), mr);

    Value r = allocOrSteal(x, ValueType::COMPLEX, hint, mr);
    const keel::usize n = r.numel();
    if (n == 0u)
        return r;
    cxBatchFn(x.data<keel::c64>(), r.dataMut<keel::c64>(), n);
    return finishComplexResult(keel::move(r), mr);
}

template <typename F32BatchFn, typename F64BatchFn, typename ScalarF64Fn>
inline Value dispatchRealOnlyUnary(const Value &x, Value *hint,
                                   F32BatchFn f32Fn, F64BatchFn f64Fn,
                                   ScalarF64Fn s64Fn, keel::Allocator *mr)
{
    if (isIntegerType(x.type()) ||
        (x.type() != ValueType::DOUBLE && x.type() != ValueType::SINGLE &&
         x.type() != ValueType::LOGICAL && x.type() != ValueType::CHAR && !x.isComplex())) {
        throw Error("Elementary math function is not defined for integer or non-numeric inputs.");
    }
    if (x.type() == ValueType::SINGLE) {
        Value r = allocOrSteal(x, ValueType::SINGLE, hint, mr);
        if (r.numel() > 0u)
            f32Fn(x.data<keel::f32>(), r.dataMut<keel::f32>(), r.numel());
        return r;
    }
    if (x.type() == ValueType::DOUBLE) {
        if (x.isScalar())
            return Value::scalar(s64Fn(x.toScalar()), mr);
        Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        if (r.numel() > 0u)
            f64Fn(x.data<keel::f64>(), r.dataMut<keel::f64>(), r.numel());
        return r;
    }
    if (x.isScalar())
        return Value::scalar(s64Fn(x.toScalar()), mr);
    Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    const keel::usize n = r.numel();
    if (n == 0u)
        return r;
    keel::f64 *dst = r.dataMut<keel::f64>();
    numkit::coerce::copyAsDouble(x, dst);
    f64Fn(dst, dst, n);
    return r;
}

template <typename F32BatchFn, typename F64BatchFn, typename ScalarF64Fn, typename ComplexScalarFn>
inline Value dispatchTotalUnary(const Value &x, Value *hint,
                                F32BatchFn f32Fn, F64BatchFn f64Fn,
                                ScalarF64Fn s64Fn, ComplexScalarFn cxScalarFn,
                                keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexScalarLoop(x, hint, cxScalarFn, mr);
    return dispatchRealOnlyUnary(x, hint, f32Fn, f64Fn, s64Fn, mr);
}

template <typename F32BatchFn, typename F64BatchFn, typename ComplexBatchFn,
          typename ScalarF64Fn, typename ComplexScalarFn>
inline Value dispatchTotalSimdCxUnary(const Value &x, Value *hint,
                                      F32BatchFn f32Fn, F64BatchFn f64Fn,
                                      ComplexBatchFn cxBatchFn,
                                      ScalarF64Fn s64Fn, ComplexScalarFn cxScalarFn,
                                      keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexBatch(x, hint, cxBatchFn, cxScalarFn, mr);
    return dispatchRealOnlyUnary(x, hint, f32Fn, f64Fn, s64Fn, mr);
}

template <typename RealToCxFn>
inline Value promoteRealArrayToComplex(const Value &x, RealToCxFn realToCxFn, keel::Allocator *mr)
{
    if (x.type() == ValueType::SINGLE) {
        Value cx = createLikeUninit(x, ValueType::COMPLEX_SINGLE, mr);
        const keel::usize n = cx.numel();
        if (n == 0u)
            return cx;
        runValueUnaryMap(
            x.data<keel::f32>(), cx.dataMut<keel::c32>(), n,
            [realToCxFn](keel::f32 v) -> keel::c32 {
                const keel::c64 w = realToCxFn(keel::as<keel::f64>(v));
                return keel::c32(keel::as<keel::f32>(w.real()), keel::as<keel::f32>(w.imag()));
            },
            kCxParallelThreshold);
        return cx;
    }
    if (x.isScalar())
        return Value::complexScalar(realToCxFn(x.toScalar()), mr);

    Value cx = createLikeUninit(x, ValueType::COMPLEX, mr);
    const keel::usize n = cx.numel();
    if (n == 0u)
        return cx;

    keel::c64 *dst = cx.dataMut<keel::c64>();
    if (x.type() == ValueType::DOUBLE) {
        runValueUnaryMap(x.data<keel::f64>(), dst, n, realToCxFn, kCxParallelThreshold);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> xv = numkit::coerce::viewDouble(x, scratch);
        runValueUnaryMap(xv.data(), dst, n, realToCxFn, kCxParallelThreshold);
    }
    return cx;
}

template <typename TryF32Fn, typename TryF64Fn, typename InDomFn,
          typename ScalarF64Fn, typename RealToCxFn, typename ComplexScalarFn>
inline Value dispatchTryDomainUnary(const Value &x, Value *hint,
                                    TryF32Fn tryF32, TryF64Fn tryF64,
                                    InDomFn inDomScalar, ScalarF64Fn s64Fn,
                                    RealToCxFn realToCxFn, ComplexScalarFn cxScalarFn,
                                    keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexScalarLoop(x, hint, cxScalarFn, mr);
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
        return promoteRealArrayToComplex(x, realToCxFn, mr);
    }

    if (x.type() == ValueType::DOUBLE) {
        if (x.isScalar()) {
            const keel::f64 v = x.toScalar();
            if (!inDomScalar(v))
                return Value::complexScalar(realToCxFn(v), mr);
            return Value::scalar(s64Fn(v), mr);
        }
        if (x.numel() == 0u)
            return createLike(x, ValueType::DOUBLE, mr);
        Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        if (tryF64(x.data<keel::f64>(), r.dataMut<keel::f64>(), r.numel()))
            return r;
        return promoteRealArrayToComplex(x, realToCxFn, mr);
    }

    if (x.isScalar()) {
        const keel::f64 v = x.toScalar();
        if (!inDomScalar(v))
            return Value::complexScalar(realToCxFn(v), mr);
        return Value::scalar(s64Fn(v), mr);
    }
    const keel::usize n = x.numel();
    if (n == 0u)
        return createLike(x, ValueType::DOUBLE, mr);
    Value r = allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    keel::f64 *dst = r.dataMut<keel::f64>();
    numkit::coerce::copyAsDouble(x, dst);
    if (tryF64(dst, dst, n))
        return r;
    return promoteRealArrayToComplex(x, realToCxFn, mr);
}

template <typename TryF32Fn, typename TryF64Fn, typename ComplexBatchFn, typename InDomFn,
          typename ScalarF64Fn, typename RealToCxFn, typename ComplexScalarFn>
inline Value dispatchTryDomainSimdCxUnary(const Value &x, Value *hint,
                                          TryF32Fn tryF32, TryF64Fn tryF64,
                                          ComplexBatchFn cxBatchFn,
                                          InDomFn inDomScalar, ScalarF64Fn s64Fn,
                                          RealToCxFn realToCxFn, ComplexScalarFn cxScalarFn,
                                          keel::Allocator *mr)
{
    if (x.isComplex())
        return dispatchComplexBatch(x, hint, cxBatchFn, cxScalarFn, mr);
    return dispatchTryDomainUnary(x, hint, tryF32, tryF64, inDomScalar, s64Fn, realToCxFn, cxScalarFn, mr);
}

} // namespace numkit::math::elfun_detail
