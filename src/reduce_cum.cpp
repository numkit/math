// src/reduce_cum.cpp
//
// Cumulative scans (cumsum, cumprod, cummax, cummin) over numkit::Value.

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tensor_layout.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::math {
namespace {

Value allocSameShapeUninit(const Value &x, ValueType vt, keel::Allocator *mr, keel::StringRef fn)
{
    const auto &dd = x.dims();
    const keel::i32 nd = dd.ndim();
    if (nd > Dims::kMaxRank)
        throw Error(keel::format("{}: rank exceeds 32", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tooManyDims", fn));
    keel::usize outDims[Dims::kMaxRank];
    dd.toPaddedArray(keel::MutArrayRef<keel::usize>(outDims, keel::as<keel::usize>(nd)), 1u);
    return Value::matrixNDUninit(outDims, nd, vt, mr);
}

Value cumIntegerNative(const Value &x, keel::i32 dim, bool isProd, keel::Allocator *mr)
{
    const keel::i32 d = (dim > 0)
        ? resolveDim(x, dim, isProd ? "cumprod" : "cumsum")
        : firstNonSingletonDim(x);
    Value r = allocSameShapeUninit(x, x.type(), mr, isProd ? "cumprod" : "cumsum");
    if (x.numel() == 0u) return r;
    const auto ext = bnoExtentForDim(x.dims(), d);
    if (ext.B == 0u || ext.N == 0u || ext.O == 0u) return r;

    const keel::vmath::CumScanOp op = isProd ? keel::vmath::CumScanOp::Prod : keel::vmath::CumScanOp::Sum;
    dispatchIntegerType(x.type(), [&](auto tag) {
        using T = decltype(tag);
        keel::vmath::cumscan_bno_int_sat<T>(op, x.data<T>(), ext.B, ext.N, ext.O, false, r.dataMut<T>());
    });
    return r;
}

Value cumComplexAlongDim(const Value &x, keel::i32 d, keel::vmath::CumScanOp op,
                         bool omitNan, keel::StringRef fn, keel::Allocator *mr)
{
    Value r = allocSameShapeUninit(x, x.type(), mr, fn);
    if (x.numel() == 0u) return r;
    const auto ext = bnoExtentForDim(x.dims(), d);
    if (ext.N == 0u || ext.B == 0u || ext.O == 0u) return r;
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        keel::vmath::cumscan_bno_c32(op, x.data<keel::c32>(), ext.B, ext.N, ext.O, false, omitNan, r.dataMut<keel::c32>());
    } else {
        keel::vmath::cumscan_bno_c64(op, x.data<keel::c64>(), ext.B, ext.N, ext.O, false, omitNan, r.dataMut<keel::c64>());
    }
    return r;
}

Value cumScanDispatch(const Value &xin, keel::i32 dim, keel::vmath::CumScanOp op,
                      bool omitNan, keel::StringRef fn, keel::Allocator *mr)
{
    if (xin.type() == ValueType::SINGLE) {
        if (xin.isEmpty())
            return allocSameShapeUninit(xin, ValueType::SINGLE, mr, fn);
        if (xin.isScalar()) {
            auto r = Value::matrixUninit(xin.dims().rows(), xin.dims().cols(), ValueType::SINGLE, mr);
            r.dataMut<keel::f32>()[0] = xin.data<keel::f32>()[0];
            return r;
        }
        if (xin.dims().isVector()) {
            auto r = Value::matrixUninit(xin.dims().rows(), xin.dims().cols(), ValueType::SINGLE, mr);
            keel::vmath::cumscan_bno_f32(op, xin.data<keel::f32>(), 1u, xin.numel(), 1u, false, omitNan,
                                         r.dataMut<keel::f32>());
            return r;
        }
        const keel::i32 d = resolveDim(xin, dim, fn);
        const keel::i32 nd = xin.dims().ndim();
        if (nd > Dims::kMaxRank)
            throw Error(keel::format("{}: rank exceeds 32", fn),
                        0, 0, fn, "", keel::format("numkit:{}:tooManyDims", fn));
        if (d > nd) return xin;
        Value r = allocSameShapeUninit(xin, ValueType::SINGLE, mr, fn);
        const auto ext = bnoExtentForDim(xin.dims(), d);
        keel::vmath::cumscan_bno_f32(op, xin.data<keel::f32>(), ext.B, ext.N, ext.O, false, omitNan,
                                     r.dataMut<keel::f32>());
        return r;
    }

    if (xin.isEmpty())
        return allocSameShapeUninit(xin, ValueType::DOUBLE, mr, fn);
    const Value x = coerce::toDoubleValue(xin, mr);
    if (x.isScalar()) {
        auto r = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        r.dataMut<keel::f64>()[0] = x.toScalar();
        return r;
    }
    if (x.dims().isVector()) {
        auto r = Value::matrixUninit(x.dims().rows(), x.dims().cols(), ValueType::DOUBLE, mr);
        keel::vmath::cumscan_bno_f64(op, x.data<keel::f64>(), 1u, x.numel(), 1u, false, omitNan, r.dataMut<keel::f64>());
        return r;
    }
    const keel::i32 d = resolveDim(x, dim, fn);
    const keel::i32 nd = x.dims().ndim();
    if (nd > Dims::kMaxRank)
        throw Error(keel::format("{}: rank exceeds 32", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tooManyDims", fn));
    if (d > nd) return x;
    Value r = allocSameShapeUninit(x, ValueType::DOUBLE, mr, fn);
    const auto ext = bnoExtentForDim(x.dims(), d);
    keel::vmath::cumscan_bno_f64(op, x.data<keel::f64>(), ext.B, ext.N, ext.O, false, omitNan, r.dataMut<keel::f64>());
    return r;
}

} // namespace

Value cumsum(const Value &x, keel::Allocator *mr)  { return cumsum(x, 0, mr); }
Value cumprod(const Value &x, keel::Allocator *mr) { return cumprod(x, 0, mr); }
Value cummax(const Value &x, keel::Allocator *mr)  { return cummax(x, 0, mr); }
Value cummin(const Value &x, keel::Allocator *mr)  { return cummin(x, 0, mr); }

Value cumsum(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (isIntegerType(x.type()))
        return cumIntegerNative(x, dim, false, mr);
    if (x.isComplex())
        return cumComplexAlongDim(x, dim <= 0 ? firstNonSingletonDim(x) : dim, keel::vmath::CumScanOp::Sum, false, "cumsum", mr);
    if (x.isLogical())
        return cumsum(coerce::toDoubleValue(x, mr), dim, mr);
    return cumScanDispatch(x, dim, keel::vmath::CumScanOp::Sum, false, "cumsum", mr);
}

Value cumprod(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (isIntegerType(x.type()))
        return cumIntegerNative(x, dim, true, mr);
    if (x.isComplex())
        return cumComplexAlongDim(x, dim <= 0 ? firstNonSingletonDim(x) : dim, keel::vmath::CumScanOp::Prod, false, "cumprod", mr);
    if (x.isLogical())
        return cumprod(coerce::toDoubleValue(x, mr), dim, mr);
    return cumScanDispatch(x, dim, keel::vmath::CumScanOp::Prod, false, "cumprod", mr);
}

Value cummax(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isLogical() || isIntegerType(x.type()))
        return coerce::narrowDoubleToType(cummax(coerce::toDoubleValue(x, mr), dim, mr), x.type(), mr);
    if (x.isComplex())
        return cumComplexAlongDim(x, dim <= 0 ? firstNonSingletonDim(x) : dim, keel::vmath::CumScanOp::Max, true, "cummax", mr);
    return cumScanDispatch(x, dim, keel::vmath::CumScanOp::Max, true, "cummax", mr);
}

Value cummin(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isLogical() || isIntegerType(x.type()))
        return coerce::narrowDoubleToType(cummin(coerce::toDoubleValue(x, mr), dim, mr), x.type(), mr);
    if (x.isComplex())
        return cumComplexAlongDim(x, dim <= 0 ? firstNonSingletonDim(x) : dim, keel::vmath::CumScanOp::Min, true, "cummin", mr);
    return cumScanDispatch(x, dim, keel::vmath::CumScanOp::Min, true, "cummin", mr);
}

} // namespace numkit::math
