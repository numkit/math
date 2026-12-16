// src/reduce_minmax_unary.cpp
//
// Core unary min/max reductions over dim and omitnan, delegating to keel::vmath.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/small_array.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/vecdim.hpp>
#include <numkit/value/tensor_ops.hpp>

#include "math_internal.hpp"

namespace numkit::math {
namespace {

using CharStorage = keel::Conditional<keel::IsSigned<char>, keel::i8, keel::u8>;

inline keel::u32 minMaxWorkers() noexcept
{
#if defined(NUMKIT_WITH_THREADS)
    return 6u;
#else
    return 1u;
#endif
}

template <typename T>
inline Value makeScalarT(T v, ValueType outType, keel::Allocator *mr)
{
    if (outType == ValueType::DOUBLE)
        return Value::scalar(keel::as<keel::f64>(v), mr);
    if (outType == ValueType::LOGICAL)
        return Value::logicalScalar(v != 0, mr);
    auto r = Value::matrix(1u, 1u, outType, mr);
    r.dataMut<T>()[0] = v;
    return r;
}

inline keel::Pair<Value, Value>
allocMinMaxOutputs(const Value &x, keel::i32 redDim, ValueType outType, keel::Allocator *mr)
{
    const bool nonEmptySlice = (x.dims().dim(redDim - 1) > 0u);
    if (x.dims().ndim() >= 4 && redDim >= 1) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto shape = outShapeForDimND(x, redDim, scratch.allocator());
        const keel::i32 nd = keel::as<keel::i32>(shape.size());
        if (nonEmptySlice) {
            return {Value::matrixNDUninit(shape.data(), nd, outType, mr),
                    Value::matrixNDUninit(shape.data(), nd, ValueType::DOUBLE, mr)};
        }
        return {Value::matrixND(shape.data(), nd, outType, mr),
                Value::matrixND(shape.data(), nd, ValueType::DOUBLE, mr)};
    }
    auto outShape = outShapeForDim(x, redDim);
    if (nonEmptySlice) {
        return {createMatrixUninit(outShape, outType, mr),
                createMatrixUninit(outShape, ValueType::DOUBLE, mr)};
    }
    return {createMatrix(outShape, outType, mr),
            createMatrix(outShape, ValueType::DOUBLE, mr)};
}

inline keel::Tuple<Value, Value>
emptyMinMaxResult(const Value &x, keel::i32 dimArg, ValueType outType, keel::Allocator *mr)
{
    if (outType == ValueType::EMPTY)
        outType = ValueType::DOUBLE;
    const auto &d = x.dims();
    const keel::i32 opDim = (dimArg < 1) ? firstNonSingletonDim(x) : dimArg;
    auto clamp1 = [](keel::usize s) -> keel::usize { return s < 1u ? s : 1u; };
    DimsArg o{d.rows(), d.cols(), d.is3D() ? d.pages() : 0u};
    switch (opDim) {
        case 1: o.rows  = clamp1(o.rows); break;
        case 2: o.cols  = clamp1(o.cols); break;
        case 3: o.pages = (o.pages == 0u) ? 0u : 1u; break;
        default: break;
    }
    return {createMatrix(o, outType, mr),
            createMatrix(o, ValueType::DOUBLE, mr)};
}

template <typename T>
inline const T *readTypedPtr(const Value &x)
{
    if constexpr (keel::IsSame<T, keel::u8>) {
        if (x.isLogical()) return x.logicalSpan().data();
    }
    if constexpr (keel::IsSame<T, CharStorage>) {
        if (x.isChar()) return reinterpret_cast<const T *>(x.data<char>());
    }
    return x.data<T>();
}

template <typename T>
inline T *writeTypedPtr(Value &out)
{
    if constexpr (keel::IsSame<T, keel::u8>) {
        if (out.isLogical()) return out.logicalSpanMut().data();
    }
    if constexpr (keel::IsSame<T, CharStorage>) {
        if (out.isChar()) return reinterpret_cast<T *>(out.dataMut<char>());
    }
    return out.dataMut<T>();
}

template <typename T>
keel::Tuple<Value, Value>
reduceMinMaxScalarOrVecT(const Value &x, bool isMax, bool omitNan,
                         keel::vmath::MinMaxCompareMode cmpMode,
                         ValueType outType, keel::Allocator *mr)
{
    const T *ptr = readTypedPtr<T>(x);
    T best{};
    keel::f64 idx1 = 1.0;
    keel::vmath::reduce_minmax_1d<T>(ptr, x.numel(), isMax, omitNan, best, idx1,
                                     minMaxWorkers(), cmpMode);
    return keel::make_tuple(makeScalarT<T>(best, outType, mr), Value::scalar(idx1, mr));
}

template <typename T>
keel::Tuple<Value, Value>
reduceMinMaxAlongDimT(const Value &x, keel::i32 dim, bool isMax, bool omitNan,
                      keel::vmath::MinMaxCompareMode cmpMode,
                      ValueType outType, keel::Allocator *mr)
{
    if (x.isScalar() || x.dims().isVector()) {
        if (dim <= 0 || dim == firstNonSingletonDim(x))
            return reduceMinMaxScalarOrVecT<T>(x, isMax, omitNan, cmpMode, outType, mr);
        const keel::usize n = x.numel();
        const T *src = readTypedPtr<T>(x);
        if (!x.dims().isVector()) {
            return keel::make_tuple(makeScalarT<T>(src[0], outType, mr),
                                    Value::scalar(1.0, mr));
        }
        Value out    = createMatrixUninit({x.dims().rows(), x.dims().cols(), 0u}, outType, mr);
        Value outIdx = createMatrixUninit({x.dims().rows(), x.dims().cols(), 0u}, ValueType::DOUBLE, mr);
        keel::copy_n(src, n, writeTypedPtr<T>(out));
        keel::fill_n(outIdx.dataMut<keel::f64>(), n, 1.0);
        return keel::make_tuple(keel::move(out), keel::move(outIdx));
    }
    const keel::i32 redDim = (dim <= 0) ? firstNonSingletonDim(x) : dim;
    auto [out, outIdx] = allocMinMaxOutputs(x, redDim, outType, mr);
    const auto ext = bnoExtentForDim(x.dims(), redDim);
    keel::vmath::reduce_minmax_bno<T>(
        readTypedPtr<T>(x), ext.B, ext.N, ext.O, isMax, omitNan,
        writeTypedPtr<T>(out), outIdx.dataMut<keel::f64>(), minMaxWorkers(), cmpMode);
    return keel::make_tuple(keel::move(out), keel::move(outIdx));
}

template <typename C>
inline Value makeComplexScalarT(C v, keel::Allocator *mr)
{
    if constexpr (keel::IsSame<C, keel::c32>)
        return Value::complexSingleScalar(v, mr);
    else
        return Value::complexScalar(v, mr);
}

template <typename C, ValueType VT>
keel::Tuple<Value, Value>
reduceMinMaxComplexT(const Value &x, keel::i32 dim, bool isMax, bool omitNan,
                     keel::vmath::MinMaxCompareMode cmpMode, keel::Allocator *mr)
{
    const C *src = x.data<C>();
    if (x.isScalar() || x.dims().isVector()) {
        if (dim > 0 && dim != firstNonSingletonDim(x)) {
            const keel::usize n = x.numel();
            if (!x.dims().isVector())
                return keel::make_tuple(makeComplexScalarT(src[0], mr), Value::scalar(1.0, mr));
            Value out    = createMatrixUninit({x.dims().rows(), x.dims().cols(), 0u}, VT, mr);
            Value outIdx = createMatrixUninit({x.dims().rows(), x.dims().cols(), 0u}, ValueType::DOUBLE, mr);
            keel::copy_n(src, n, out.dataMut<C>());
            keel::fill_n(outIdx.dataMut<keel::f64>(), n, 1.0);
            return keel::make_tuple(keel::move(out), keel::move(outIdx));
        }
        C best{};
        keel::f64 idx1 = 1.0;
        keel::vmath::reduce_minmax_complex_1d(src, x.numel(), isMax, omitNan, best, idx1, cmpMode);
        return keel::make_tuple(makeComplexScalarT(best, mr), Value::scalar(idx1, mr));
    }
    const keel::i32 redDim = (dim <= 0) ? firstNonSingletonDim(x) : dim;
    auto [out, outIdx] = allocMinMaxOutputs(x, redDim, VT, mr);
    const auto ext = bnoExtentForDim(x.dims(), redDim);
    keel::vmath::reduce_minmax_complex_bno(
        src, ext.B, ext.N, ext.O, isMax, omitNan,
        out.dataMut<C>(), outIdx.dataMut<keel::f64>(), cmpMode);
    return keel::make_tuple(keel::move(out), keel::move(outIdx));
}

inline bool isRealNumericType(ValueType vt) noexcept
{
    return vt == ValueType::DOUBLE || vt == ValueType::SINGLE || isIntegerType(vt);
}

keel::Tuple<Value, Value>
dispatchMinMax(const Value &x, keel::i32 dim, bool isMax, bool omitNan,
               keel::vmath::MinMaxCompareMode cmpMode, keel::Allocator *mr, keel::StringRef fn)
{
    if (x.isSparse()) {
        Value out[2];
        const keel::i64 sd = (dim > 0) ? resolveDim(x, dim, fn) : 0;
        sparseMinMax(x, sd, isMax, omitNan, keel::as<keel::u8>(cmpMode),
                     keel::MutArrayRef<Value>(out, 2u), mr);
        return keel::make_tuple(keel::move(out[0]), keel::move(out[1]));
    }
    if (x.numel() == 0u)
        return emptyMinMaxResult(x, (dim > 0) ? dim : -1, x.type(), mr);

    const keel::i32 resolvedDim = (dim > 0) ? resolveDim(x, dim, fn) : 0;
    const ValueType vt = x.type();
    if (vt == ValueType::COMPLEX_SINGLE)
        return reduceMinMaxComplexT<keel::c32, ValueType::COMPLEX_SINGLE>(
            x, resolvedDim, isMax, omitNan, cmpMode, mr);
    if (vt == ValueType::COMPLEX)
        return reduceMinMaxComplexT<keel::c64, ValueType::COMPLEX>(
            x, resolvedDim, isMax, omitNan, cmpMode, mr);
    if (vt == ValueType::LOGICAL)
        return reduceMinMaxAlongDimT<keel::u8>(
            x, resolvedDim, isMax, false, cmpMode, ValueType::LOGICAL, mr);
    if (vt == ValueType::CHAR)
        return reduceMinMaxAlongDimT<CharStorage>(
            x, resolvedDim, isMax, false, cmpMode, ValueType::CHAR, mr);
    if (isRealNumericType(vt)) {
        return dispatchRealNumericType(vt, [&](auto tag) {
            using T = decltype(tag);
            const bool omit = omitNan && keel::IsFloatingPoint<T>;
            return reduceMinMaxAlongDimT<T>(x, resolvedDim, isMax, omit, cmpMode, vt, mr);
        });
    }
    throw Error(keel::format("{}: unsupported input type", fn),
                0, 0, fn, "", keel::format("numkit:{}:type", fn));
}

void parseBoundsOptStep(keel::ArrayRef<Value> opts, keel::usize idx,
                        bool &omitNan, bool &isAll, keel::i32 &dim,
                        keel::SmallArray<keel::i32, 8> &vecdimSet)
{
    if (idx >= opts.size()) return;
    const Value &o = opts[idx];
    if (!o.isEmpty()) {
        if (o.isText()) {
            if (o.isString() && !o.isScalar())
                throw Error("bounds: flag must be scalar text", 0, 0, "bounds", "", "numkit:bounds:badFlag");
            keel::String s = o.toString();
            s.to_ascii_lower_in_place();
            if (s == "all")                                   isAll = true;
            else if (s == "omitnan" || s == "omitmissing")    omitNan = true;
            else if (s == "includenan" || s == "includemissing") omitNan = false;
            else throw Error(keel::format("bounds: unknown flag '{}'", s),
                             0, 0, "bounds", "", "numkit:bounds:badFlag");
        } else if (o.numel() > 1u) {
            vecdimSet = vecdim::parseDimSet(o, "bounds");
        } else {
            dim = argcheck::dimArg(o, "bounds");
        }
    }
    parseBoundsOptStep(opts, idx + 1u, omitNan, isAll, dim, vecdimSet);
}

} // namespace

namespace detail {

keel::Tuple<Value, Value> maxWithOpts(const Value &x, keel::i32 dim, bool omitNan,
                                      keel::vmath::MinMaxCompareMode cmpMode, keel::Allocator *mr)
{
    return dispatchMinMax(x, dim, true, omitNan, cmpMode, mr, "max");
}

keel::Tuple<Value, Value> minWithOpts(const Value &x, keel::i32 dim, bool omitNan,
                                      keel::vmath::MinMaxCompareMode cmpMode, keel::Allocator *mr)
{
    return dispatchMinMax(x, dim, false, omitNan, cmpMode, mr, "min");
}

keel::Tuple<Value, Value> maxOmitNan(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return dispatchMinMax(x, dim, true, true, keel::vmath::MinMaxCompareMode::Auto, mr, "max");
}

keel::Tuple<Value, Value> minOmitNan(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return dispatchMinMax(x, dim, false, true, keel::vmath::MinMaxCompareMode::Auto, mr, "min");
}

} // namespace detail

keel::Tuple<Value, Value> max(const Value &x, keel::Allocator *mr)
{
    return dispatchMinMax(x, 0, true, false, keel::vmath::MinMaxCompareMode::Auto, mr, "max");
}

keel::Tuple<Value, Value> min(const Value &x, keel::Allocator *mr)
{
    return dispatchMinMax(x, 0, false, false, keel::vmath::MinMaxCompareMode::Auto, mr, "min");
}

keel::Tuple<Value, Value> max(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return dispatchMinMax(x, dim, true, false, keel::vmath::MinMaxCompareMode::Auto, mr, "max");
}

keel::Tuple<Value, Value> min(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return dispatchMinMax(x, dim, false, false, keel::vmath::MinMaxCompareMode::Auto, mr, "min");
}

keel::Tuple<Value, Value> bounds(const Value &x, keel::Allocator *mr)
{
    return bounds(x, 0, mr);
}

keel::Tuple<Value, Value> bounds(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    const Value a0 = x.isChar() ? coerce::toDoubleValue(x, mr) : x;
    auto [s, _i0] = detail::minOmitNan(a0, dim, mr);
    auto [l, _i1] = detail::maxOmitNan(a0, dim, mr);
    return keel::make_tuple(keel::move(s), keel::move(l));
}

void bounds(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (opts.size() > 2u)
        argcheck::checkNargin(1u + opts.size(), 1u, 3u, "bounds");

    bool omitNan = true;
    bool isAll = false;
    keel::i32 dim = 0;
    keel::SmallArray<keel::i32, 8> vecdimSet;
    parseBoundsOptStep(opts, 0u, omitNan, isAll, dim, vecdimSet);

    const Value a0 = x.isChar() ? coerce::toDoubleValue(x, mr) : x;
    if (isAll) {
        Value flat = reshapeDims(a0, Dims(a0.numel(), 1u), mr);
        auto [s, _i0] = omitNan ? detail::minOmitNan(flat, 0, mr) : min(flat, 0, mr);
        auto [l, _i1] = omitNan ? detail::maxOmitNan(flat, 0, mr) : max(flat, 0, mr);
        if (!outs.empty()) outs[0] = keel::move(s);
        if (outs.size() > 1u) outs[1] = keel::move(l);
        return;
    }
    if (!vecdimSet.empty()) {
        Value c = vecdim::collapseDims(a0, vecdimSet, mr);
        const keel::i32 cd = keel::as<keel::i32>(c.dims().ndim());
        auto [s, _i0] = omitNan ? detail::minOmitNan(c, cd, mr) : min(c, cd, mr);
        auto [l, _i1] = omitNan ? detail::maxOmitNan(c, cd, mr) : max(c, cd, mr);
        if (!outs.empty()) outs[0] = vecdim::expandReduced(keel::move(s), a0, vecdimSet, mr);
        if (outs.size() > 1u) outs[1] = vecdim::expandReduced(keel::move(l), a0, vecdimSet, mr);
        return;
    }
    auto [s, _i0] = omitNan ? detail::minOmitNan(a0, dim, mr) : min(a0, dim, mr);
    auto [l, _i1] = omitNan ? detail::maxOmitNan(a0, dim, mr) : max(a0, dim, mr);
    if (!outs.empty()) outs[0] = keel::move(s);
    if (outs.size() > 1u) outs[1] = keel::move(l);
}

} // namespace numkit::math
