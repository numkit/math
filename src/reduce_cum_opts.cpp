// src/reduce_cum_opts.cpp
//
// Option-aware cumulative scans (direction, NaN policy, cummax/cummin indices).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::math {
namespace {

Value allocCumOut(const Value &x, ValueType vt, keel::Allocator *mr, keel::StringRef fn)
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

bool tryRunRealCumOpts(const Value &x, keel::i32 effDim, keel::vmath::CumScanOp op,
                       bool reverse, bool omitNan, keel::StringRef fn, keel::Allocator *mr, Value &out)
{
    const ValueType vt = x.type();
    if (vt != ValueType::DOUBLE && vt != ValueType::SINGLE)
        return false;
    if (x.isEmpty()) {
        out = allocCumOut(x, vt, mr, fn);
        return true;
    }
    if (x.isScalar()) {
        out = x;
        return true;
    }
    const keel::i32 d = resolveDim(x, effDim, fn);
    if (d > x.dims().ndim()) {
        out = x;
        return true;
    }
    out = allocCumOut(x, vt, mr, fn);
    const auto ext = bnoExtentForDim(x.dims(), d);
    if (vt == ValueType::SINGLE) {
        keel::vmath::cumscan_bno_f32(op, x.data<keel::f32>(), ext.B, ext.N, ext.O, reverse, omitNan,
                                     out.dataMut<keel::f32>());
    } else {
        keel::vmath::cumscan_bno_f64(op, x.data<keel::f64>(), ext.B, ext.N, ext.O, reverse, omitNan,
                                     out.dataMut<keel::f64>());
    }
    return true;
}

inline keel::i32 effectiveCumDim(const Value &v, keel::i32 dim) noexcept
{
    return (dim > 0) ? dim : firstNonSingletonDim(v);
}

Value flipAlongDim(const Value &src, keel::i32 dim, keel::Allocator *mr)
{
    if (src.isEmpty() || src.isScalar())
        return src;
    const keel::i32 d = (dim > 0) ? dim : firstNonSingletonDim(src);
    if (d > src.dims().ndim())
        return src;
    return numkit::flip(src, d, mr);
}

void parseCumDirNanStep(keel::ArrayRef<Value> opts, keel::usize i,
                        bool &reverse, bool &includeNan)
{
    if (i >= opts.size()) return;
    if (!opts[i].isText() || (opts[i].isString() && !opts[i].isScalar()))
        throw Error("cummax/cummin: trailing positional must be a string flag",
                    0, 0, "cummax/cummin", "", "numkit:cum:badArg");
    keel::String s = opts[i].toString();
    s.to_ascii_lower_in_place();
    if      (s == "reverse")                              reverse = true;
    else if (s == "forward")                              reverse = false;
    else if (s == "omitnan" || s == "omitmissing")        includeNan = false;
    else if (s == "includenan" || s == "includemissing")  includeNan = true;
    else
        throw Error(keel::format("cummax/cummin: unknown flag '{}'", s),
                    0, 0, "cummax/cummin", "", "numkit:cum:flag");
    parseCumDirNanStep(opts, i + 1u, reverse, includeNan);
}

void parseCumDirNan(keel::ArrayRef<Value> opts, keel::StringRef fn,
                    keel::i32 &dim, bool &reverse, bool &includeNan)
{
    dim = 0; reverse = false; includeNan = false;
    keel::usize i = 0u;
    if (i < opts.size() && !opts[i].isText() && !opts[i].isEmpty()) {
        dim = argcheck::dimArg(opts[i], fn);
        ++i;
    }
    parseCumDirNanStep(opts, i, reverse, includeNan);
}

void propagateNanFromSrc(Value &out, const Value &src, keel::i32 dim1Based)
{
    const auto &dd = out.dims();
    if (dim1Based < 1 || dim1Based > dd.ndim()) return;
    const auto ext = bnoExtentForDim(dd, dim1Based);

    if (out.type() == ValueType::COMPLEX_SINGLE && src.type() == ValueType::COMPLEX_SINGLE) {
        keel::vmath::cum_propagate_nan_bno_c32(
            src.data<keel::c32>(), ext.B, ext.N, ext.O, out.dataMut<keel::c32>());
        return;
    }
    if (out.type() == ValueType::COMPLEX && src.type() == ValueType::COMPLEX) {
        keel::vmath::cum_propagate_nan_bno_c64(
            src.data<keel::c64>(), ext.B, ext.N, ext.O, out.dataMut<keel::c64>());
        return;
    }
    if (out.type() != ValueType::DOUBLE) return;
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> sv = coerce::viewDouble(src, scratch);
    keel::vmath::cum_propagate_nan_bno_f64(
        sv.data(), ext.B, ext.N, ext.O, out.dataMut<keel::f64>());
}

template <bool IsMax>
Value computeCumExtremaIndices(const Value &x, keel::i32 effDim, bool reverse,
                               bool includeNan, keel::Allocator *mr)
{
    if (x.numel() == 0u)
        return Value::forDims(x.dims(), ValueType::DOUBLE, mr);

    Value idx = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    keel::f64 *id = idx.dataMut<keel::f64>();
    if (effDim > x.dims().ndim()) {
        keel::fill_n(id, x.numel(), 1.0);
        return idx;
    }

    const auto ext = bnoExtentForDim(x.dims(), effDim);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isComplex()) {
        const keel::ArrayRef<keel::c64> cxv = coerce::viewComplex(x, scratch);
        keel::vmath::cum_extrema_indices_bno_c64(
            cxv.data(), ext.B, ext.N, ext.O, IsMax, reverse, includeNan, id);
        return idx;
    }
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    keel::vmath::cum_extrema_indices_bno_f64(
        xv.data(), ext.B, ext.N, ext.O, IsMax, reverse, includeNan, id);
    return idx;
}

template <bool IsMax>
void cumExtremaOptsImpl(const Value &x, keel::ArrayRef<Value> opts,
                        keel::MutArrayRef<Value> outs, keel::StringRef fn, keel::Allocator *mr)
{
    if (opts.size() > 3u) argcheck::checkNargin(1u + opts.size(), 1u, 4u, fn);
    keel::i32 dim = 0;
    bool reverse = false, includeNan = false;
    parseCumDirNan(opts, fn, dim, reverse, includeNan);

    Value fastOut;
    if (tryRunRealCumOpts(x, effectiveCumDim(x, dim),
                          IsMax ? keel::vmath::CumScanOp::Max : keel::vmath::CumScanOp::Min,
                          reverse, !includeNan, fn, mr, fastOut)) {
        if (!outs.empty()) outs[0] = keel::move(fastOut);
        if (outs.size() > 1u)
            outs[1] = computeCumExtremaIndices<IsMax>(x, effectiveCumDim(x, dim), reverse, includeNan, mr);
        return;
    }

    Value src = x;
    if (reverse) src = flipAlongDim(src, dim, mr);
    Value out = IsMax ? cummax(src, dim, mr) : cummin(src, dim, mr);
    const keel::i32 effDim = effectiveCumDim(out, dim);
    if (includeNan) propagateNanFromSrc(out, src, effDim);
    if (reverse) out = flipAlongDim(out, effDim, mr);

    out = coerce::narrowComplex(keel::move(out), mr);
    if (!outs.empty()) outs[0] = keel::move(out);
    if (outs.size() > 1u)
        outs[1] = computeCumExtremaIndices<IsMax>(x, effectiveCumDim(x, dim), reverse, includeNan, mr);
}

void parseCumScanOptStep(keel::ArrayRef<Value> opts, keel::usize i,
                         bool &reverse, bool &omitnan, keel::StringRef fn)
{
    if (i >= opts.size()) return;
    if (!opts[i].isText() || (opts[i].isString() && !opts[i].isScalar()))
        throw Error(keel::format("{}: trailing option must be a string flag", fn),
                    0, 0, fn, "", "numkit:cum:badArg");
    keel::String s = opts[i].toString();
    s.to_ascii_lower_in_place();
    if      (s == "reverse")                             reverse = true;
    else if (s == "forward")                             reverse = false;
    else if (s == "omitnan" || s == "omitmissing")       omitnan = true;
    else if (s == "includenan" || s == "includemissing") omitnan = false;
    else
        throw Error(keel::format("{}: unknown flag '{}'", fn, s),
                    0, 0, fn, "", "numkit:cum:flag");
    parseCumScanOptStep(opts, i + 1u, reverse, omitnan, fn);
}

Value cumScanOptsImpl(const Value &x, keel::ArrayRef<Value> opts, bool isProd,
                      keel::StringRef fn, keel::Allocator *mr)
{
    if (opts.size() > 3u) argcheck::checkNargin(1u + opts.size(), 1u, 4u, fn);
    keel::i32 dim = 0;
    bool reverse = false, omitnan = false;
    keel::usize i = 0u;
    if (i < opts.size() && !opts[i].isEmpty() && !opts[i].isText()) {
        dim = argcheck::dimArg(opts[i], fn);
        ++i;
    }
    parseCumScanOptStep(opts, i, reverse, omitnan, fn);
    const keel::i32 effDim = effectiveCumDim(x, dim);
    Value fastOut;
    if (tryRunRealCumOpts(x, effDim,
                          isProd ? keel::vmath::CumScanOp::Prod : keel::vmath::CumScanOp::Sum,
                          reverse, omitnan, fn, mr, fastOut)) {
        return fastOut;
    }

    Value src = x;
    if (reverse) src = flipAlongDim(src, effDim, mr);
    Value out = isProd ? cumprod(src, effDim, mr) : cumsum(src, effDim, mr);
    if (reverse) out = flipAlongDim(out, effDim, mr);
    return coerce::narrowComplex(keel::move(out), mr);
}

} // namespace

Value cumsum(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return cumScanOptsImpl(x, opts, false, "cumsum", mr);
}

Value cumprod(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return cumScanOptsImpl(x, opts, true, "cumprod", mr);
}

void cummax(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    cumExtremaOptsImpl<true>(x, opts, outs, "cummax", mr);
}

void cummin(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    cumExtremaOptsImpl<false>(x, opts, outs, "cummin", mr);
}

} // namespace numkit::math
