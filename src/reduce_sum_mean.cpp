// src/reduce_sum_mean.cpp
//
// Core single-return and dim-based reductions: sum, prod, mean.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

#include "reduce_detail.hpp"

namespace numkit::math {
namespace {

inline Value allocReducedDoubleUninit(const Value &x, keel::i32 d, keel::Allocator *mr)
{
    if (x.dims().ndim() >= 4 && d >= 1 && d <= x.dims().ndim()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto shape = outShapeForDimND(x, d, scratch.allocator());
        return Value::matrixNDUninit(shape.data(), keel::as<keel::i32>(shape.size()), ValueType::DOUBLE, mr);
    }
    return createMatrixUninit(outShapeForDim(x, d), ValueType::DOUBLE, mr);
}

template <typename Op>
Value reduceBasic(const Value &x, Op op, keel::f64 init, keel::Allocator *mr, bool meanMode = false)
{
    if (x.dims().ndim() == 2 && x.dims().rows() == 0u && x.dims().cols() == 0u)
        return Value::scalar(meanMode ? keel::kNaN : init, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);

    if (x.dims().isVector() || x.isScalar()) {
        const keel::f64 res = keel::vmath::reduce_1d_op(
            xv.data(), xv.size(),
            [init]() noexcept { return init; },
            op,
            [meanMode](keel::f64 acc, keel::usize n) noexcept {
                return meanMode ? (acc / keel::as<keel::f64>(n)) : acc;
            });
        return Value::scalar(res, mr);
    }

    const keel::i32 redDim = firstNonSingletonDim(x);
    const auto ext = bnoExtentForDim(x.dims(), redDim);
    Value r = allocReducedDoubleUninit(x, redDim, mr);
    keel::vmath::reduce_bno_op<keel::f64, keel::f64>(
        xv.data(), ext.B, ext.N, ext.O, r.dataMut<keel::f64>(), keel::usize{32768u},
        [init]() noexcept { return init; },
        op,
        [meanMode, n = ext.N](keel::f64 acc) noexcept {
            return meanMode ? (acc / keel::as<keel::f64>(n)) : acc;
        },
        reduce_detail::reductionWorkers());
    return r;
}

Value tryFastSumMeanAlongDimND(const Value &x, keel::i32 d, bool isMean, keel::Allocator *mr)
{
    if (x.isEmpty())
        return emptyReductionResult(x, 0, ValueType::DOUBLE, 1.0, mr);
    if (x.isScalar() || x.dims().isVector())
        return Value();
    const keel::i32 nd = x.dims().ndim();
    if (d < 1 || d > nd)
        return Value();
    const ValueType vt = x.type();
    if (vt != ValueType::DOUBLE && vt != ValueType::SINGLE && vt != ValueType::LOGICAL)
        return Value();

    const auto ext = bnoExtentForDim(x.dims(), d);
    Value r = allocReducedDoubleUninit(x, d, mr);
    keel::f64 *dst = r.dataMut<keel::f64>();
    const keel::u32 workers = reduce_detail::reductionWorkers();

    if (vt == ValueType::DOUBLE) {
        keel::vmath::reduce_sum_mean_bno_f64(x.data<keel::f64>(), ext.B, ext.N, ext.O, isMean, false, dst, workers);
        return r;
    }
    if (vt == ValueType::SINGLE) {
        keel::vmath::reduce_sum_mean_bno_f32_to_f64(x.data<keel::f32>(), ext.B, ext.N, ext.O, isMean, false, dst, workers);
        return r;
    }
    keel::vmath::reduce_sum_mean_bno_u8_to_f64(x.logicalSpan().data(), ext.B, ext.N, ext.O, isMean, dst, workers);
    return r;
}

} // namespace

Value sum(const Value &x, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseSum(x, 0, mr);
    if (x.isComplex())
        return sum(x, keel::ArrayRef<Value>{}, mr);
    if (x.isEmpty())
        return emptyReductionResult(x, 0, ValueType::DOUBLE, 0.0, mr);
    if (x.isScalar() || x.dims().isVector()) {
        if (x.type() == ValueType::DOUBLE && x.numel() >= 64u)
            return Value::scalar(keel::vmath::sum_f64_parallel(x.data<keel::f64>(), x.numel(), reduce_detail::reductionWorkers()), mr);
        if (x.type() == ValueType::SINGLE && x.numel() >= 64u)
            return Value::scalar(keel::vmath::sum_f32_as_f64(x.data<keel::f32>(), x.numel()), mr);
        return reduceBasic(x, [](keel::f64 a, keel::f64 b) noexcept { return a + b; }, 0.0, mr);
    }
    return sum(x, firstNonSingletonDim(x), mr);
}

Value sum(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0) return sum(x, mr);
    if (x.isSparse())
        return numkit::sparseSum(x, dim, mr);
    if (x.isEmpty())
        return emptyReductionResult(x, dim, ValueType::DOUBLE, 0.0, mr);
    if (x.isComplex()) {
        const Value dArg = Value::scalar(keel::as<keel::f64>(dim), mr);
        return sum(x, keel::ArrayRef<Value>(&dArg, 1u), mr);
    }
    const keel::i32 d = resolveDim(x, dim, "sum");
    {
        Value fast = tryFastSumMeanAlongDimND(x, d, false, mr);
        if (!fast.isUnset()) return fast;
    }
    return applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) noexcept {
            return keel::vmath::reduce_1d_op(
                slice, n,
                []() noexcept { return 0.0; },
                [](keel::f64 a, keel::f64 b) noexcept { return a + b; },
                [](keel::f64 acc, keel::usize) noexcept { return acc; });
        }, mr);
}

Value prod(const Value &x, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseProd(x, 0, mr);
    if (x.isComplex())
        return prod(x, keel::ArrayRef<Value>{}, mr);
    if (x.isEmpty())
        return emptyReductionResult(x, 0, ValueType::DOUBLE, 1.0, mr);
    if (x.isScalar() || x.dims().isVector())
        return reduceBasic(x, [](keel::f64 a, keel::f64 b) noexcept { return a * b; }, 1.0, mr);
    return prod(x, firstNonSingletonDim(x), mr);
}

Value prod(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0) return prod(x, mr);
    if (x.isSparse())
        return numkit::sparseProd(x, dim, mr);
    if (x.isEmpty())
        return emptyReductionResult(x, dim, ValueType::DOUBLE, 1.0, mr);
    if (x.isComplex()) {
        const Value dArg = Value::scalar(keel::as<keel::f64>(dim), mr);
        return prod(x, keel::ArrayRef<Value>(&dArg, 1u), mr);
    }
    const keel::i32 d = resolveDim(x, dim, "prod");
    return applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) noexcept {
            return keel::vmath::reduce_1d_op(
                slice, n,
                []() noexcept { return 1.0; },
                [](keel::f64 a, keel::f64 b) noexcept { return a * b; },
                [](keel::f64 acc, keel::usize) noexcept { return acc; });
        }, mr);
}

Value mean(const Value &x, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseMean(x, 0, mr);
    if (x.isComplex())
        return mean(x, keel::ArrayRef<Value>{}, mr);
    if (x.isEmpty())
        return emptyReductionResult(x, 0, ValueType::DOUBLE, keel::kNaN, mr);
    if (x.isScalar() || x.dims().isVector()) {
        if (x.type() == ValueType::DOUBLE && x.numel() >= 64u) {
            const keel::f64 s = keel::vmath::sum_f64_parallel(x.data<keel::f64>(), x.numel(), reduce_detail::reductionWorkers());
            return Value::scalar(s / keel::as<keel::f64>(x.numel()), mr);
        }
        if (x.type() == ValueType::SINGLE && x.numel() >= 64u) {
            const keel::f64 s = keel::vmath::sum_f32_as_f64(x.data<keel::f32>(), x.numel());
            return Value::scalar(s / keel::as<keel::f64>(x.numel()), mr);
        }
        return reduceBasic(x, [](keel::f64 a, keel::f64 b) noexcept { return a + b; }, 0.0, mr, true);
    }
    return mean(x, firstNonSingletonDim(x), mr);
}

Value mean(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (dim <= 0) return mean(x, mr);
    if (x.isSparse())
        return numkit::sparseMean(x, dim, mr);
    if (x.isEmpty())
        return emptyReductionResult(x, dim, ValueType::DOUBLE, keel::kNaN, mr);
    if (x.isComplex()) {
        const Value dArg = Value::scalar(keel::as<keel::f64>(dim), mr);
        return mean(x, keel::ArrayRef<Value>(&dArg, 1u), mr);
    }
    const keel::i32 d = resolveDim(x, dim, "mean");
    {
        Value fast = tryFastSumMeanAlongDimND(x, d, true, mr);
        if (!fast.isUnset()) return fast;
    }
    return applyAlongDim(x, d,
        [](keel::usize, keel::f64 *slice, keel::usize n) noexcept {
            return keel::vmath::reduce_1d_op(
                slice, n,
                []() noexcept { return 0.0; },
                [](keel::f64 a, keel::f64 b) noexcept { return a + b; },
                [](keel::f64 acc, keel::usize len) noexcept {
                    return (len == 0u) ? keel::kNaN : (acc / keel::as<keel::f64>(len));
                });
        }, mr);
}

} // namespace numkit::math
