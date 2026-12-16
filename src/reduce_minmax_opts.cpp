// src/reduce_minmax_opts.cpp
//
// Binary min/max, option-aware min/max (vecdim/all/omitnan/includenan/linear),
// and option-aware multi-output forwarding.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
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

template <bool IsMax>
inline keel::c64 complexMinMaxPick(keel::c64 a, keel::c64 b, bool omitNan)
{
    const bool aNan = keel::is_nan(a.real()) || keel::is_nan(a.imag());
    const bool bNan = keel::is_nan(b.real()) || keel::is_nan(b.imag());
    if (omitNan) {
        if (aNan && bNan) return a;
        if (aNan) return b;
        if (bNan) return a;
    } else {
        if (aNan) return a;
        if (bNan) return b;
    }
    const bool better = IsMax ? coerce::complexMagAngleLess(b, a) : coerce::complexMagAngleLess(a, b);
    return better ? a : b;
}

template <bool IsMax>
Value complexBinaryMinMax(const Value &a, const Value &b, bool omitNan, keel::Allocator *p)
{
    return elementwiseComplex(a, b,
        [omitNan](keel::c64 x, keel::c64 y) { return complexMinMaxPick<IsMax>(x, y, omitNan); }, p);
}

Value tryFastBinaryDoubleMinMax(const Value &a, const Value &b, bool isMax, keel::Allocator *p)
{
    const bool aDblArr = (a.type() == ValueType::DOUBLE && !a.isScalar() && a.numel() > 1u);
    const bool bDblArr = (b.type() == ValueType::DOUBLE && !b.isScalar() && b.numel() > 1u);
    const bool aScal   = ((a.type() == ValueType::DOUBLE || a.type() == ValueType::LOGICAL) && a.isScalar());
    const bool bScal   = ((b.type() == ValueType::DOUBLE || b.type() == ValueType::LOGICAL) && b.isScalar());

    if (aDblArr && bDblArr && a.dims() == b.dims()) {
        auto out = createLikeUninit(a, ValueType::DOUBLE, p);
        keel::vmath::minmax_binary(a.data<keel::f64>(), 1u, b.data<keel::f64>(), 1u,
                                   out.dataMut<keel::f64>(), a.numel(), isMax, true);
        return out;
    }
    if (aDblArr && bScal) {
        auto out = createLikeUninit(a, ValueType::DOUBLE, p);
        const keel::f64 sb = b.toScalar();
        keel::vmath::minmax_binary(a.data<keel::f64>(), 1u, &sb, 0u,
                                   out.dataMut<keel::f64>(), a.numel(), isMax, true);
        return out;
    }
    if (aScal && bDblArr) {
        auto out = createLikeUninit(b, ValueType::DOUBLE, p);
        const keel::f64 sa = a.toScalar();
        keel::vmath::minmax_binary(&sa, 0u, b.data<keel::f64>(), 1u,
                                   out.dataMut<keel::f64>(), b.numel(), isMax, true);
        return out;
    }
    return Value();
}

inline bool isScalarTextOpt(const Value &v) noexcept
{
    return v.isText() && (!v.isString() || v.isScalar());
}

inline keel::String lowercaseCharArg(const Value &v)
{
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    return s;
}

inline keel::vmath::MinMaxCompareMode parseMinMaxCmpVal(const Value &v, keel::StringRef fn)
{
    if (!isScalarTextOpt(v))
        throw Error(keel::format("{}: ComparisonMethod must be 'auto', 'real', or 'abs'", fn),
                    0, 0, fn, "", keel::format_small<96>("numkit:{}:badCmpMethod", fn));
    const keel::String s = lowercaseCharArg(v);
    if (s == "auto") return keel::vmath::MinMaxCompareMode::Auto;
    if (s == "real") return keel::vmath::MinMaxCompareMode::Real;
    if (s == "abs")  return keel::vmath::MinMaxCompareMode::Abs;
    throw Error(keel::format("{}: ComparisonMethod must be 'auto', 'real', or 'abs'", fn),
                0, 0, fn, "", keel::format_small<96>("numkit:{}:badCmpMethod", fn));
}

keel::usize stripTrailingStep(keel::ArrayRef<Value> opts, keel::usize n, bool &omitNan, bool &linear,
                              keel::vmath::MinMaxCompareMode &cmpMode, keel::StringRef fn)
{
    if (n >= 2u && isScalarTextOpt(opts[n - 2u]) &&
        lowercaseCharArg(opts[n - 2u]) == "comparisonmethod") {
        cmpMode = parseMinMaxCmpVal(opts[n - 1u], fn);
        return stripTrailingStep(opts, n - 2u, omitNan, linear, cmpMode, fn);
    }
    if (n < 1u || !isScalarTextOpt(opts[n - 1u])) return n;
    const keel::String s = lowercaseCharArg(opts[n - 1u]);
    if (s == "omitnan" || s == "omitmissing") {
        omitNan = true;
        return stripTrailingStep(opts, n - 1u, omitNan, linear, cmpMode, fn);
    }
    if (s == "includenan" || s == "includemissing") {
        omitNan = false;
        return stripTrailingStep(opts, n - 1u, omitNan, linear, cmpMode, fn);
    }
    if (s == "linear") {
        linear = true;
        return stripTrailingStep(opts, n - 1u, omitNan, linear, cmpMode, fn);
    }
    if (s == "comparisonmethod") {
        throw Error(keel::format("{}: missing value for 'ComparisonMethod'", fn),
                    0, 0, fn, "", keel::format_small<96>("numkit:{}:unmatchedPVPair", fn));
    }
    return n;
}

keel::usize stripTrailingMaxMinFlags(keel::ArrayRef<Value> opts, bool &omitNan, bool &linear,
                                     keel::vmath::MinMaxCompareMode &cmpMode, keel::StringRef fn)
{
    omitNan = true;
    linear = false;
    cmpMode = keel::vmath::MinMaxCompareMode::Auto;
    return stripTrailingStep(opts, opts.size(), omitNan, linear, cmpMode, fn);
}

void buildAxisStridesStep(keel::i32 d, keel::i32 nd, keel::usize stride, const Dims &aDims,
                          const keel::SmallArray<keel::u8, 16> &listed,
                          keel::SmallArray<keel::usize, 16> &nonListedDims,
                          keel::SmallArray<keel::usize, 16> &nonListedStrides,
                          keel::SmallArray<keel::usize, 16> &listedDims,
                          keel::SmallArray<keel::usize, 16> &listedStrides)
{
    if (d > nd) return;
    const keel::usize sz = (d <= aDims.ndim()) ? aDims.dim(d - 1) : 1u;
    if (listed[keel::as<keel::usize>(d)]) {
        listedDims.push_back(sz);
        listedStrides.push_back(stride);
    } else {
        nonListedDims.push_back(sz);
        nonListedStrides.push_back(stride);
    }
    buildAxisStridesStep(d + 1, nd, stride * sz, aDims, listed,
                         nonListedDims, nonListedStrides, listedDims, listedStrides);
}

Value toLinearMaxMinIndex(const Value &idx, const Value &a0,
                          keel::ArrayRef<keel::i32> redDims, keel::Allocator *)
{
    if (idx.isEmpty()) return idx;
    const keel::i32 nd = keel::max(2, a0.dims().ndim());
    keel::SmallArray<keel::u8, 16> listed(keel::as<keel::usize>(nd) + 1u, keel::u8{0u});
    keel::for_each(redDims.data(), redDims.size(), [&](keel::i32 d) {
        if (d >= 1 && d <= nd)
            listed[keel::as<keel::usize>(d)] = 1u;
    });

    keel::SmallArray<keel::usize, 16> nonListedDims;
    keel::SmallArray<keel::usize, 16> nonListedStrides;
    keel::SmallArray<keel::usize, 16> listedDims;
    keel::SmallArray<keel::usize, 16> listedStrides;
    buildAxisStridesStep(1, nd, 1u, a0.dims(), listed,
                         nonListedDims, nonListedStrides, listedDims, listedStrides);

    Value out = idx;
    keel::vmath::remap_linear_minmax_index_f64(
        out.dataMut<keel::f64>(), out.numel(),
        nonListedDims, nonListedStrides, listedDims, listedStrides);
    return out;
}

template <bool IsMax>
Value binaryIncludeNanReal(const Value &a, const Value &b, keel::Allocator *mr)
{
    Value r = IsMax ? max(a, b, mr) : min(a, b, mr);
    if (a.isComplex() || b.isComplex()) return r;
    if ((a.type() != ValueType::DOUBLE && a.type() != ValueType::SINGLE)
        && (b.type() != ValueType::DOUBLE && b.type() != ValueType::SINGLE))
        return r;
    if (r.numel() == 0u) return r;

    const Dims &od = r.dims();
    keel::usize daBuf[Dims::kMaxRank];
    keel::usize dbBuf[Dims::kMaxRank];
    keel::usize doBuf[Dims::kMaxRank];
    const keel::usize aRank = keel::as<keel::usize>(keel::max(1, a.dims().ndim()));
    const keel::usize bRank = keel::as<keel::usize>(keel::max(1, b.dims().ndim()));
    const keel::usize oRank = keel::as<keel::usize>(keel::max(1, od.ndim()));
    a.dims().toPaddedArray(keel::MutArrayRef<keel::usize>(daBuf, aRank), 1u);
    b.dims().toPaddedArray(keel::MutArrayRef<keel::usize>(dbBuf, bRank), 1u);
    od.toPaddedArray(keel::MutArrayRef<keel::usize>(doBuf, oRank), 1u);
    const keel::ArrayRef<keel::usize> dimsA(daBuf, aRank);
    const keel::ArrayRef<keel::usize> dimsB(dbBuf, bRank);
    const keel::ArrayRef<keel::usize> outDims(doBuf, oRank);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (r.type() == ValueType::DOUBLE) {
        auto getDbl = [&](const Value &v) -> const keel::f64 * {
            if (v.type() == ValueType::DOUBLE) return v.data<keel::f64>();
            if (v.type() == ValueType::SINGLE) return coerce::viewDouble(v, scratch).data();
            return nullptr;
        };
        keel::vmath::mask_binary_includenan_f64(
            getDbl(a), dimsA, getDbl(b), dimsB, r.dataMut<keel::f64>(), outDims);
    } else if (r.type() == ValueType::SINGLE) {
        auto getF32 = [&](const Value &v) -> const keel::f32 * {
            if (v.type() == ValueType::SINGLE) return v.data<keel::f32>();
            if (v.type() == ValueType::DOUBLE) return coerce::viewSingle(v, scratch).data();
            return nullptr;
        };
        keel::vmath::mask_binary_includenan_f32(
            getF32(a), dimsA, getF32(b), dimsB, r.dataMut<keel::f32>(), outDims);
    }
    return r;
}

template <bool IsMax>
void minMaxMultiOptsImpl(const Value &first, keel::ArrayRef<Value> opts,
                         keel::MutArrayRef<Value> outs, keel::StringRef fn,
                         keel::Allocator *mr)
{
    if (opts.size() > 6u)
        argcheck::checkNargin(1u + opts.size(), 1u, 7u, fn);

    bool omitNan = false, linear = false;
    keel::vmath::MinMaxCompareMode cmpMode = keel::vmath::MinMaxCompareMode::Auto;
    const keel::usize n = stripTrailingMaxMinFlags(opts, omitNan, linear, cmpMode, fn);

    const Value a0 = first.isChar() ? coerce::toDoubleValue(first, mr) : first;
    if (n >= 1u && !opts[0].isEmpty()) {
        if (n > 1u)
            throw Error(keel::format("{}: too many input arguments for binary comparison", fn),
                        0, 0, fn, "", keel::format_small<96>("numkit:{}:binWithDim", fn));
        if (outs.size() > 1u)
            throw Error(keel::format("{}: two-input syntax only supports a single output", fn),
                        0, 0, fn, "", keel::format_small<96>("numkit:{}:tooManyOutputs", fn));
        if (linear)
            throw Error(keel::format("{}: 'linear' is not supported for two-input comparison", fn),
                        0, 0, fn, "", keel::format_small<96>("numkit:{}:badLinear", fn));
        const Value a1 = opts[0].isChar() ? coerce::toDoubleValue(opts[0], mr) : opts[0];
        if (!outs.empty()) {
            if constexpr (IsMax)
                outs[0] = omitNan ? detail::maxOmitNanBinary(a0, a1, mr) : binaryIncludeNanReal<true>(a0, a1, mr);
            else
                outs[0] = omitNan ? detail::minOmitNanBinary(a0, a1, mr) : binaryIncludeNanReal<false>(a0, a1, mr);
        }
        return;
    }

    auto runUnary = [&](const Value &in, keel::i32 d) -> keel::Tuple<Value, Value> {
        if constexpr (IsMax)
            return detail::maxWithOpts(in, d, omitNan, cmpMode, mr);
        else
            return detail::minWithOpts(in, d, omitNan, cmpMode, mr);
    };

    const bool hasAll = keel::any_of(opts.slice(0u, n), [](const Value &o) {
        return isScalarTextOpt(o) && lowercaseCharArg(o) == "all";
    });
    if (hasAll) {
        if (a0.isSparse()) {
            Value spOut[2];
            sparseMinMax(a0, -1, IsMax, omitNan, keel::as<keel::u8>(cmpMode),
                         keel::MutArrayRef<Value>(spOut, outs.size() > 1u ? 2u : 1u), mr);
            if (!outs.empty()) outs[0] = keel::move(spOut[0]);
            if (outs.size() > 1u) outs[1] = keel::move(spOut[1]);
            return;
        }
        Value flat = reshapeDims(a0, Dims(a0.numel(), 1u), mr);
        auto [v, ix] = runUnary(flat, 0);
        if (!outs.empty()) outs[0] = keel::move(v);
        if (outs.size() > 1u) outs[1] = keel::move(ix);
        return;
    }

    keel::i32 dim = 0;
    keel::SmallArray<keel::i32, 8> vecdimSet;
    if (n >= 2u && !opts[1].isEmpty()) {
        if (opts[1].isText())
            throw Error(keel::format("{}: unknown flag '{}'", fn, lowercaseCharArg(opts[1])),
                        0, 0, fn, "", keel::format_small<96>("numkit:{}:badFlag", fn));
        if (opts[1].numel() > 1u) vecdimSet = vecdim::parseDimSet(opts[1], fn);
        else dim = argcheck::dimArg(opts[1], fn);
    }
    if (!vecdimSet.empty()) {
        if (outs.size() > 1u && !linear)
            throw Error(keel::format("{}: returning two outputs with a dimension "
                                     "vector requires the 'linear' option", fn),
                        0, 0, fn, "", keel::format_small<96>("numkit:{}:vecdimLinear", fn));
        Value c = vecdim::collapseDims(a0, vecdimSet, mr);
        auto [val, idx] = runUnary(c, keel::as<keel::i32>(c.dims().ndim()));
        if (!outs.empty())
            outs[0] = vecdim::expandReduced(keel::move(val), a0, vecdimSet, mr);
        if (outs.size() > 1u) {
            Value linIdx = toLinearMaxMinIndex(idx, a0, vecdimSet, mr);
            outs[1] = vecdim::expandReduced(keel::move(linIdx), a0, vecdimSet, mr);
        }
        return;
    }

    auto [val, idx] = runUnary(a0, dim);
    if (!outs.empty()) outs[0] = keel::move(val);
    if (outs.size() > 1u) {
        if (linear) {
            const keel::i32 effDim = (dim > 0) ? dim : keel::max(1, firstNonSingletonDim(a0));
            const keel::i32 redArr[1] = {effDim};
            outs[1] = toLinearMaxMinIndex(idx, a0, keel::ArrayRef<keel::i32>(redArr, 1u), mr);
        } else {
            outs[1] = keel::move(idx);
        }
    }
}

} // namespace

namespace detail {

Value maxOmitNanBinary(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<true>(a, b, true, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept {
        if (keel::is_nan(aa)) return bb;
        if (keel::is_nan(bb)) return aa;
        return keel::max(aa, bb);
    };
    { Value fast = tryFastBinaryDoubleMinMax(a, b, true, p); if (!fast.isUnset()) return fast; }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) noexcept {
            using T = decltype(x);
            if constexpr (keel::IsFloatingPoint<T>) {
                if (keel::is_nan(x)) return y;
                if (keel::is_nan(y)) return x;
            }
            return x > y ? x : y;
        }, p);
        if (!r.isUnset()) return r;
    }
    return elementwiseDouble(a, b, fn, p);
}

Value minOmitNanBinary(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<false>(a, b, true, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept {
        if (keel::is_nan(aa)) return bb;
        if (keel::is_nan(bb)) return aa;
        return keel::min(aa, bb);
    };
    { Value fast = tryFastBinaryDoubleMinMax(a, b, false, p); if (!fast.isUnset()) return fast; }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) noexcept {
            using T = decltype(x);
            if constexpr (keel::IsFloatingPoint<T>) {
                if (keel::is_nan(x)) return y;
                if (keel::is_nan(y)) return x;
            }
            return x < y ? x : y;
        }, p);
        if (!r.isUnset()) return r;
    }
    return elementwiseDouble(a, b, fn, p);
}

} // namespace detail

Value max(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<true>(a, b, false, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept { return keel::fmax(aa, bb); };
    { Value fast = tryFastBinaryDoubleMinMax(a, b, true, p); if (!fast.isUnset()) return fast; }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) noexcept {
            using T = decltype(x);
            if constexpr (keel::IsFloatingPoint<T>) return keel::fmax(x, y);
            else return x > y ? x : y;
        }, p);
        if (!r.isUnset()) return r;
    }
    return elementwiseDouble(a, b, fn, p);
}

Value min(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isComplex() || b.isComplex()) return complexBinaryMinMax<false>(a, b, false, p);
    auto fn = [](keel::f64 aa, keel::f64 bb) noexcept { return keel::fmin(aa, bb); };
    { Value fast = tryFastBinaryDoubleMinMax(a, b, false, p); if (!fast.isUnset()) return fast; }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) noexcept {
            using T = decltype(x);
            if constexpr (keel::IsFloatingPoint<T>) return keel::fmin(x, y);
            else return x < y ? x : y;
        }, p);
        if (!r.isUnset()) return r;
    }
    return elementwiseDouble(a, b, fn, p);
}

void max(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    minMaxMultiOptsImpl<true>(a, opts, outs, "max", mr);
}

void min(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    minMaxMultiOptsImpl<false>(a, opts, outs, "min", mr);
}

} // namespace numkit::math
