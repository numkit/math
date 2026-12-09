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
    if (!opts[i].isText())
        throw Error("cummax/cummin: trailing positional must be a string flag",
                    0, 0, "cummax/cummin", "", "numkit:cum:badArg");
    keel::String s = opts[i].toString();
    s.to_ascii_lower_in_place();
    if      (s == "reverse")    reverse = true;
    else if (s == "forward")    reverse = false;
    else if (s == "omitnan")    includeNan = false;
    else if (s == "includenan") includeNan = true;
    else
        throw Error(keel::format("cummax/cummin: unknown flag '{}'", s),
                    0, 0, "cummax/cummin", "", "numkit:cum:flag");
    parseCumDirNanStep(opts, i + 1u, reverse, includeNan);
}

void parseCumDirNan(keel::ArrayRef<Value> opts, const char *fn,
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
            src.complexSingleData(), ext.B, ext.N, ext.O, out.complexSingleDataMut());
        return;
    }
    if (out.type() == ValueType::COMPLEX && src.type() == ValueType::COMPLEX) {
        keel::vmath::cum_propagate_nan_bno_c64(
            src.complexData(), ext.B, ext.N, ext.O, out.complexDataMut());
        return;
    }
    if (out.type() != ValueType::DOUBLE) return;
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> sv = src.viewDouble(scratch);
    keel::vmath::cum_propagate_nan_bno_f64(
        sv.data(), ext.B, ext.N, ext.O, out.doubleDataMut());
}

template <bool IsMax>
Value computeCumExtremaIndices(const Value &x, keel::i32 effDim, bool reverse,
                               bool includeNan, keel::Allocator *mr)
{
    if (x.numel() == 0u)
        return Value::forDims(x.dims(), ValueType::DOUBLE, mr);

    Value idx = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    keel::f64 *id = idx.doubleDataMut();
    if (effDim > x.dims().ndim()) {
        keel::fill_n(id, x.numel(), 1.0);
        return idx;
    }

    const auto ext = bnoExtentForDim(x.dims(), effDim);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isComplex()) {
        const keel::ArrayRef<keel::c64> cxv = x.viewComplex(scratch);
        keel::vmath::cum_extrema_indices_bno_c64(
            cxv.data(), ext.B, ext.N, ext.O, IsMax, reverse, includeNan, id);
        return idx;
    }
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    keel::vmath::cum_extrema_indices_bno_f64(
        xv.data(), ext.B, ext.N, ext.O, IsMax, reverse, includeNan, id);
    return idx;
}

template <bool IsMax>
void cumExtremaOptsImpl(const Value &x, keel::ArrayRef<Value> opts,
                        keel::MutArrayRef<Value> outs, const char *fn, keel::Allocator *mr)
{
    if (opts.size() > 3u) argcheck::checkNargin(1u + opts.size(), 1u, 4u, fn);
    keel::i32 dim = 0;
    bool reverse = false, includeNan = false;
    parseCumDirNan(opts, fn, dim, reverse, includeNan);

    Value src = x;
    if (reverse) src = flipAlongDim(src, dim, mr);
    Value out = IsMax ? cummax(src, dim, mr) : cummin(src, dim, mr);
    const keel::i32 effDim = effectiveCumDim(out, dim);
    if (includeNan) propagateNanFromSrc(out, src, effDim);
    if (reverse) out = flipAlongDim(out, effDim, mr);

    out = narrowComplex(keel::move(out), mr);
    if (!outs.empty()) outs[0] = keel::move(out);
    if (outs.size() > 1u)
        outs[1] = computeCumExtremaIndices<IsMax>(x, effectiveCumDim(x, dim), reverse, includeNan, mr);
}

void parseCumScanOptStep(keel::ArrayRef<Value> opts, keel::usize i,
                         bool &reverse, bool &omitnan)
{
    if (i >= opts.size()) return;
    if (opts[i].isText()) {
        keel::String s = opts[i].toString();
        s.to_ascii_lower_in_place();
        if      (s == "reverse")    reverse = true;
        else if (s == "forward")    reverse = false;
        else if (s == "omitnan")    omitnan = true;
        else if (s == "includenan") omitnan = false;
    }
    parseCumScanOptStep(opts, i + 1u, reverse, omitnan);
}

Value cumScanOptsImpl(const Value &x, keel::ArrayRef<Value> opts, bool isProd,
                      const char *fn, keel::Allocator *mr)
{
    if (opts.size() > 3u) argcheck::checkNargin(1u + opts.size(), 1u, 4u, fn);
    keel::i32 dim = 0;
    bool reverse = false, omitnan = false;
    keel::usize i = 0u;
    if (i < opts.size() && !opts[i].isEmpty() && !opts[i].isText()) {
        dim = argcheck::dimArg(opts[i], fn);
        ++i;
    }
    parseCumScanOptStep(opts, i, reverse, omitnan);
    const keel::i32 effDim = effectiveCumDim(x, dim);
    Value src = x;
    if (omitnan && src.type() == ValueType::DOUBLE) {
        const keel::f64 id = isProd ? 1.0 : 0.0;
        keel::for_each(src.doubleDataMut(), src.numel(),
                       [id](keel::f64 &v) noexcept { if (keel::is_nan(v)) v = id; });
    }
    if (reverse) src = flipAlongDim(src, effDim, mr);
    Value out = isProd ? cumprod(src, effDim, mr) : cumsum(src, effDim, mr);
    if (reverse) out = flipAlongDim(out, effDim, mr);
    return narrowComplex(keel::move(out), mr);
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
