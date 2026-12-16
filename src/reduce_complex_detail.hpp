// src/reduce_complex_detail.hpp
//
// Complex-valued typed reduction helpers for sum/prod/mean option dispatch.
#pragma once

#include "reduce_detail.hpp"

namespace numkit::math::reduce_detail {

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

} // namespace numkit::math::reduce_detail
