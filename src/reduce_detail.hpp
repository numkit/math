// src/reduce_detail.hpp
//
// Shared typed / complex reduction helpers for sum/prod/mean TUs.
#pragma once

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/value/broadcast.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::math::reduce_detail {

inline keel::u32 reductionWorkers() noexcept
{
#if defined(NUMKIT_WITH_THREADS)
    return numkit::kElementwiseMaxWorkers;
#else
    return 1u;
#endif
}

enum class OutTypeMode { Default, Double, Native };

inline OutTypeMode parseOutTypeMode(const Value &arg, const char *fn)
{
    keel::String s = arg.toString();
    s.to_ascii_lower_in_place();
    if (s == "default") return OutTypeMode::Default;
    if (s == "double")  return OutTypeMode::Double;
    if (s == "native")  return OutTypeMode::Native;
    throw Error(keel::format("{}: unknown output type '{}'", fn, s),
                0, 0, fn, "", keel::format_small<96>("numkit:{}:outtype", fn));
}

inline ValueType resolveNativeOutType(ValueType inType, const char *fn)
{
    switch (inType) {
    case ValueType::DOUBLE: case ValueType::SINGLE:
    case ValueType::INT8:   case ValueType::INT16:  case ValueType::INT32:  case ValueType::INT64:
    case ValueType::UINT8:  case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
        return inType;
    case ValueType::LOGICAL:
    case ValueType::CHAR:
        throw Error(keel::format("{}: 'native' is not defined for logical/char inputs", fn),
                    0, 0, fn, "", keel::format_small<96>("numkit:{}:nativeType", fn));
    case ValueType::COMPLEX_SINGLE:
        return ValueType::COMPLEX_SINGLE;
    case ValueType::COMPLEX:
        return ValueType::COMPLEX;
    default:
        throw Error(keel::format("{}: unsupported input type for 'native'", fn),
                    0, 0, fn, "", keel::format_small<96>("numkit:{}:type", fn));
    }
}

template <typename T>
inline T toOutT(keel::f64 v)
{
    if constexpr (keel::IsFloatingPoint<T>) {
        return keel::as<T>(v);
    } else {
        if (keel::is_nan(v)) return T{};
        v = keel::round(v);
        constexpr keel::f64 lo = keel::as<keel::f64>(keel::Limits<T>::kMin);
        constexpr keel::f64 hi = keel::as<keel::f64>(keel::Limits<T>::kMax);
        if (v < lo) return keel::Limits<T>::kMin;
        if (v > hi) return keel::Limits<T>::kMax;
        return keel::as<T>(v);
    }
}

template <typename T>
inline Value makeNativeScalar(T v, ValueType outType, keel::Allocator *mr)
{
    if (outType == ValueType::DOUBLE)
        return Value::scalar(keel::as<keel::f64>(v), mr);
    auto r = Value::matrix(1u, 1u, outType, mr);
    r.dataMut<T>()[0] = v;
    return r;
}

inline Value allocReduceOutput(const Value &x, keel::i32 redDim, ValueType outType, keel::Allocator *mr)
{
    if (x.dims().ndim() >= 4 && redDim >= 1 && redDim <= x.dims().ndim()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto shape = outShapeForDimND(x, redDim, scratch.allocator());
        return Value::matrixND(shape.data(), keel::as<keel::i32>(shape.size()), outType, mr);
    }
    return createMatrix(outShapeForDim(x, redDim), outType, mr);
}

template <typename T, typename Init, typename AccumOp, typename Finalize>
void typedReduceAlongDim(const Value &x, keel::i32 redDim, T *dst,
                         Init init, AccumOp accumOp, Finalize finalize)
{
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> xv = numkit::coerce::viewDouble(x, scratch);
    const auto ext = bnoExtentForDim(x.dims(), redDim);
    keel::vmath::reduce_bno_op<keel::f64, T>(
        xv.data(), ext.B, ext.N, ext.O, dst, keel::usize{65536u},
        [init]() noexcept { return init; },
        accumOp,
        [sliceLen = ext.N, finalize](keel::f64 acc) noexcept { return finalize(acc, sliceLen); },
        reductionWorkers());
}

template <typename T, typename Init, typename AccumOp, typename Finalize>
Value reduceTypedAll(const Value &x, ValueType outType, keel::Allocator *mr,
                     Init init, AccumOp accumOp, Finalize finalize)
{
    if (x.isEmpty())
        return emptyReductionResult(x, 0, outType, keel::as<keel::f64>(init), mr);
    if (x.isScalar() || x.dims().isVector()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> xv = numkit::coerce::viewDouble(x, scratch);
        const T res = keel::vmath::reduce_1d_op(
            xv.data(), xv.size(),
            [init]() noexcept { return keel::as<keel::f64>(init); },
            accumOp, finalize);
        return makeNativeScalar<T>(res, outType, mr);
    }
    const keel::i32 redDim = firstNonSingletonDim(x);
    Value out = allocReduceOutput(x, redDim, outType, mr);
    typedReduceAlongDim<T>(x, redDim, out.dataMut<T>(), init, accumOp, finalize);
    return out;
}

template <typename T, typename Init, typename AccumOp, typename Finalize>
Value reduceTypedAlongDim(const Value &x, keel::i32 dim, ValueType outType, keel::Allocator *mr,
                          Init init, AccumOp accumOp, Finalize finalize)
{
    if (x.isEmpty())
        return emptyReductionResult(x, dim, outType, keel::as<keel::f64>(init), mr);
    if (x.isScalar() || x.dims().isVector()) {
        if (dim != firstNonSingletonDim(x)) {
            const keel::usize n = x.numel();
            if (!x.dims().isVector()) {
                if (n == 0u) return Value::matrix(0u, 0u, outType, mr);
                const keel::f64 v0 = x.isComplex() ? x.toComplexScalar().real() : x.toScalar();
                return makeNativeScalar<T>(toOutT<T>(v0), outType, mr);
            }
            Value out = createMatrix({x.dims().rows(), x.dims().cols(), 0u}, outType, mr);
            T *dst = out.dataMut<T>();
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::f64> xv = numkit::coerce::viewDouble(x, scratch);
            for (keel::usize i = 0u; i < n; ++i)
                dst[i] = toOutT<T>(xv[i]);
            return out;
        }
        return reduceTypedAll<T>(x, outType, mr, init, accumOp, finalize);
    }
    Value out = allocReduceOutput(x, dim, outType, mr);
    typedReduceAlongDim<T>(x, dim, out.dataMut<T>(), init, accumOp, finalize);
    return out;
}

struct SumOp {
    static constexpr keel::f64 init = 0.0;
    static keel::f64 accum(keel::f64 a, keel::f64 b) { return a + b; }
    template<typename T> static T finalize(keel::f64 acc, keel::usize) { return toOutT<T>(acc); }
    static keel::c64 cInit() { return keel::c64(0.0, 0.0); }
    static keel::c64 cAccum(keel::c64 a, keel::c64 b) { return a + b; }
    static keel::c64 cFinalize(keel::c64 acc, keel::usize) { return acc; }
};
struct ProdOp {
    static constexpr keel::f64 init = 1.0;
    static keel::f64 accum(keel::f64 a, keel::f64 b) { return a * b; }
    template<typename T> static T finalize(keel::f64 acc, keel::usize) { return toOutT<T>(acc); }
    static keel::c64 cInit() { return keel::c64(1.0, 0.0); }
    static keel::c64 cAccum(keel::c64 a, keel::c64 b) { return a * b; }
    static keel::c64 cFinalize(keel::c64 acc, keel::usize) { return acc; }
};
struct MeanOp {
    static constexpr keel::f64 init = 0.0;
    static keel::f64 accum(keel::f64 a, keel::f64 b) { return a + b; }
    template<typename T> static T finalize(keel::f64 acc, keel::usize n) {
        return toOutT<T>(n == 0u ? keel::kNaN : acc / keel::as<keel::f64>(n));
    }
    static keel::c64 cInit() { return keel::c64(0.0, 0.0); }
    static keel::c64 cAccum(keel::c64 a, keel::c64 b) { return a + b; }
    static keel::c64 cFinalize(keel::c64 acc, keel::usize n) {
        return n == 0u ? keel::c64(keel::kNaN, 0.0) : acc / keel::as<keel::f64>(n);
    }
};

template <typename T, typename Init, typename AccumOp, typename Finalize>
Value reduceAllElementsScalar(const Value &x, ValueType outType, keel::Allocator *mr,
                              Init init, AccumOp accumOp, Finalize finalize)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = numkit::coerce::viewDouble(x, scratch);
    const T res = keel::vmath::reduce_1d_op(
        xv.data(), xv.size(),
        [init]() noexcept { return keel::as<keel::f64>(init); },
        accumOp, finalize);
    return makeNativeScalar<T>(res, outType, mr);
}

inline Value allocComplexReduceOutput(const Value &x, keel::i32 redDim,
                                       ValueType outType, keel::Allocator *mr)
{
    if (x.dims().ndim() >= 4 && redDim >= 1 && redDim <= x.dims().ndim()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto shape = outShapeForDimND(x, redDim, scratch.allocator());
        return Value::matrixNDUninit(shape.data(), keel::as<keel::i32>(shape.size()), outType, mr);
    }
    return createMatrixUninit(outShapeForDim(x, redDim), outType, mr);
}

inline Value makeComplexOutScalar(keel::c64 v, ValueType outType, keel::Allocator *mr)
{
    if (outType == ValueType::COMPLEX_SINGLE)
        return Value::complexSingleScalar(keel::as<keel::f32>(v.real()),
                                            keel::as<keel::f32>(v.imag()), mr);
    return Value::complexScalar(v, mr);
}

template <typename OutC, typename AccumOp, typename Finalize>
void complexReduceAlongDimT(const Value &x, keel::i32 redDim, OutC *dst,
                            keel::c64 init, AccumOp accumOp, Finalize finalize)
{
    const auto ext = bnoExtentForDim(x.dims(), redDim);
    auto toOutC = [](keel::c64 v) noexcept -> OutC {
        if constexpr (keel::IsSame<OutC, keel::c32>)
            return keel::c32(keel::as<keel::f32>(v.real()), keel::as<keel::f32>(v.imag()));
        else
            return v;
    };
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        keel::vmath::reduce_bno_op<keel::c32, OutC>(
            x.data<keel::c32>(), ext.B, ext.N, ext.O, dst, keel::usize{32768u},
            [init]() noexcept { return init; },
            [accumOp](keel::c64 acc, keel::c32 v) noexcept {
                return accumOp(acc, keel::c64(keel::as<keel::f64>(v.real()),
                                              keel::as<keel::f64>(v.imag())));
            },
            [sliceLen = ext.N, finalize, toOutC](keel::c64 acc) noexcept {
                return toOutC(finalize(acc, sliceLen));
            },
            reductionWorkers());
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::c64> cxv = numkit::coerce::viewComplex(x, scratch);
    keel::vmath::reduce_bno_op<keel::c64, OutC>(
        cxv.data(), ext.B, ext.N, ext.O, dst, keel::usize{32768u},
        [init]() noexcept { return init; },
        accumOp,
        [sliceLen = ext.N, finalize, toOutC](keel::c64 acc) noexcept {
            return toOutC(finalize(acc, sliceLen));
        },
        reductionWorkers());
}

template <typename AccumOp, typename Finalize>
Value reduceComplexAll(const Value &x, ValueType outType, keel::Allocator *mr,
                       keel::c64 init, AccumOp accumOp, Finalize finalize)
{
    if (x.isEmpty())
        return emptyReductionResult(x, 0, outType, init.real(), mr);
    if (x.isScalar() || x.dims().isVector()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::c64> cxv = numkit::coerce::viewComplex(x, scratch);
        const keel::c64 res = keel::vmath::reduce_1d_op(
            cxv.data(), cxv.size(),
            [init]() noexcept { return init; },
            accumOp, finalize);
        return makeComplexOutScalar(res, outType, mr);
    }
    const keel::i32 redDim = firstNonSingletonDim(x);
    Value out = allocComplexReduceOutput(x, redDim, outType, mr);
    if (outType == ValueType::COMPLEX_SINGLE)
        complexReduceAlongDimT(x, redDim, out.dataMut<keel::c32>(), init, accumOp, finalize);
    else
        complexReduceAlongDimT(x, redDim, out.dataMut<keel::c64>(), init, accumOp, finalize);
    return out;
}

template <typename AccumOp, typename Finalize>
Value reduceComplexAlongDim(const Value &x, keel::i32 dim, ValueType outType, keel::Allocator *mr,
                            keel::c64 init, AccumOp accumOp, Finalize finalize)
{
    if (x.isEmpty())
        return emptyReductionResult(x, dim, outType, init.real(), mr);
    if (x.isScalar() || x.dims().isVector()) {
        if (dim != firstNonSingletonDim(x)) {
            const keel::usize n = x.numel();
            if (!x.dims().isVector())
                return makeComplexOutScalar(x.toComplexScalar(), outType, mr);
            Value out = createMatrix({x.dims().rows(), x.dims().cols(), 0u}, outType, mr);
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::c64> cxv = numkit::coerce::viewComplex(x, scratch);
            if (outType == ValueType::COMPLEX_SINGLE) {
                keel::c32 *dst = out.dataMut<keel::c32>();
                for (keel::usize i = 0u; i < n; ++i)
                    dst[i] = keel::c32(keel::as<keel::f32>(cxv[i].real()),
                                       keel::as<keel::f32>(cxv[i].imag()));
            } else {
                keel::copy_n(cxv.data(), n, out.dataMut<keel::c64>());
            }
            return out;
        }
        return reduceComplexAll(x, outType, mr, init, accumOp, finalize);
    }
    Value out = allocComplexReduceOutput(x, dim, outType, mr);
    if (outType == ValueType::COMPLEX_SINGLE)
        complexReduceAlongDimT(x, dim, out.dataMut<keel::c32>(), init, accumOp, finalize);
    else
        complexReduceAlongDimT(x, dim, out.dataMut<keel::c64>(), init, accumOp, finalize);
    return out;
}

template <typename Op>
Value runComplexReduction(const Value &x, keel::i32 dim, ValueType outType,
                          keel::Allocator *mr, bool isAll = false)
{
    Value r = Value();
    if (isAll) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::c64> cxv = numkit::coerce::viewComplex(x, scratch);
        const keel::c64 res = keel::vmath::reduce_1d_op(
            cxv.data(), cxv.size(),
            []() noexcept { return Op::cInit(); },
            Op::cAccum, Op::cFinalize);
        r = makeComplexOutScalar(res, outType, mr);
    } else if (dim > 0) {
        r = reduceComplexAlongDim(x, dim, outType, mr, Op::cInit(), Op::cAccum, Op::cFinalize);
    } else {
        r = reduceComplexAll(x, outType, mr, Op::cInit(), Op::cAccum, Op::cFinalize);
    }
    return numkit::coerce::narrowComplex(keel::move(r), mr);
}

template <typename Op, typename T>
inline Value tryFastSumMeanDispatch(const Value &x, keel::i32 dim, ValueType outType,
                                    keel::Allocator *mr, bool isAll, bool omitNan)
{
    if constexpr (!keel::IsSame<Op, SumOp> && !keel::IsSame<Op, MeanOp>) {
        keel::unused(x, dim, outType, mr, isAll, omitNan);
        return Value();
    } else {
        if (x.isEmpty())
            return Value();
        const ValueType vt = x.type();
        if (vt != ValueType::DOUBLE && vt != ValueType::SINGLE && vt != ValueType::LOGICAL)
            return Value();
        constexpr bool isMean = keel::IsSame<Op, MeanOp>;
        const keel::u32 workers = reductionWorkers();

        if (isAll || ((x.isScalar() || x.dims().isVector())
                      && (dim <= 0 || dim == firstNonSingletonDim(x)))) {
            const keel::usize n = x.numel();
            keel::f64 totalSum = 0.0;
            keel::usize validCount = n;
            if (omitNan && vt != ValueType::LOGICAL) {
                keel::vmath::SumCount64 sc{0.0, 0u};
                if (vt == ValueType::DOUBLE)
                    sc = keel::vmath::nan_sum_count_f64_parallel(x.data<keel::f64>(), n, workers);
                else
                    sc = keel::vmath::nan_sum_count_f32_as_f64_parallel(x.data<keel::f32>(), n, workers);
                totalSum = sc.sum;
                validCount = sc.count;
            } else {
                if (vt == ValueType::DOUBLE)
                    totalSum = keel::vmath::sum_f64_parallel(x.data<keel::f64>(), n, workers);
                else if (vt == ValueType::SINGLE)
                    totalSum = keel::vmath::sum_f32_as_f64_parallel(x.data<keel::f32>(), n, false, workers);
                else {
                    const keel::u8 *lp = x.logicalSpan().data();
                    keel::usize cnt = 0u;
                    for (keel::usize i = 0u; i < n; ++i)
                        cnt += keel::as<keel::usize>(lp[i] != 0u);
                    totalSum = keel::as<keel::f64>(cnt);
                }
            }
            const keel::f64 val = isMean
                ? (validCount == 0u ? keel::kNaN : totalSum / keel::as<keel::f64>(validCount))
                : totalSum;
            return makeNativeScalar<T>(toOutT<T>(val), outType, mr);
        }

        if (!x.isScalar() && !x.dims().isVector()) {
            const keel::i32 redDim = (dim > 0) ? dim : firstNonSingletonDim(x);
            if (redDim >= 1 && redDim <= x.dims().ndim()) {
                Value out = allocReduceOutput(x, redDim, outType, mr);
                const auto ext = bnoExtentForDim(x.dims(), redDim);
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                keel::f64 *dst64 = nullptr;
                keel::MutArrayRef<keel::f64> buf;
                if constexpr (keel::IsSame<T, keel::f64>) {
                    dst64 = out.dataMut<keel::f64>();
                } else {
                    buf = scratch.alloc_slice<keel::f64>(ext.B * ext.O);
                    dst64 = buf.data();
                }
                if (vt == ValueType::DOUBLE) {
                    keel::vmath::reduce_sum_mean_bno_f64(
                        x.data<keel::f64>(), ext.B, ext.N, ext.O, isMean, omitNan, dst64, workers);
                } else if (vt == ValueType::SINGLE) {
                    keel::vmath::reduce_sum_mean_bno_f32_to_f64(
                        x.data<keel::f32>(), ext.B, ext.N, ext.O, isMean, omitNan, dst64, workers);
                } else {
                    keel::vmath::reduce_sum_mean_bno_u8_to_f64(
                        x.logicalSpan().data(), ext.B, ext.N, ext.O, isMean, dst64, workers);
                }
                if constexpr (!keel::IsSame<T, keel::f64>) {
                    T *outPtr = out.dataMut<T>();
                    const keel::usize m = ext.B * ext.O;
                    for (keel::usize i = 0u; i < m; ++i)
                        outPtr[i] = toOutT<T>(dst64[i]);
                }
                return out;
            }
        }
        return Value();
    }
}

template <typename Op>
Value runNativeReduction(const Value &x, keel::i32 dim, ValueType outType, keel::Allocator *mr,
                         bool isAll = false)
{
    return dispatchRealNumericType(outType, [&](auto tag) {
        using T = decltype(tag);
        if (Value fast = tryFastSumMeanDispatch<Op, T>(x, dim, outType, mr, isAll, false);
            !fast.isUnset()) {
            return fast;
        }
        if (isAll)
            return reduceAllElementsScalar<T>(x, outType, mr,
                                              Op::init, Op::accum, Op::template finalize<T>);
        return (dim > 0)
            ? reduceTypedAlongDim<T>(x, dim, outType, mr,
                                     Op::init, Op::accum, Op::template finalize<T>)
            : reduceTypedAll<T>(x, outType, mr,
                                Op::init, Op::accum, Op::template finalize<T>);
    });
}

} // namespace numkit::math::reduce_detail
