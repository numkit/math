// src/reduce_nan_opts.cpp
//
// Option-aware, vecdim, native-output, and omitnan reductions for sum, prod, mean.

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
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/vecdim.hpp>
#include <numkit/value/coercions.hpp>

#include "reduce_complex_detail.hpp"

namespace numkit::math {
namespace {

using reduce_detail::MeanOp;
using reduce_detail::OutTypeMode;
using reduce_detail::allocComplexReduceOutput;
using reduce_detail::allocReduceOutput;
using reduce_detail::makeComplexOutScalar;
using reduce_detail::makeNativeScalar;
using reduce_detail::parseOutTypeMode;
using reduce_detail::resolveNativeOutType;
using reduce_detail::runComplexReduction;
using reduce_detail::runNativeReduction;
using reduce_detail::toOutT;

inline keel::String lowercaseStr(const Value &v)
{
    keel::String s = v.toString();
    s.to_ascii_lower_in_place();
    return s;
}

enum class StringFlag { Unknown, All, OutType, NanFlag };

inline bool isScalarTextFlag(const Value &v) noexcept
{
    return v.isText() && (!v.isString() || v.isScalar());
}

inline StringFlag classifyStringFlag(const Value &v)
{
    if (!isScalarTextFlag(v)) return StringFlag::Unknown;
    const keel::String s = lowercaseStr(v);
    if (s == "all") return StringFlag::All;
    if (s == "default" || s == "double" || s == "native") return StringFlag::OutType;
    if (s == "omitnan" || s == "omitmissing" ||
        s == "includenan" || s == "includemissing") return StringFlag::NanFlag;
    return StringFlag::Unknown;
}

struct NanAccDouble {
    keel::f64 acc;
    keel::usize count;
};

template <typename Op>
inline NanAccDouble nanAccumStep(NanAccDouble a, keel::f64 v) noexcept
{
    if (!keel::is_nan(v)) {
        a.acc = Op::accum(a.acc, v);
        ++a.count;
    }
    return a;
}

template <typename T, typename Op>
inline T nanFinalize(keel::f64 acc, keel::usize nonNanCount) noexcept
{
    if constexpr (keel::IsSame<Op, MeanOp>)
        return toOutT<T>(nonNanCount == 0u ? keel::kNaN
                                           : acc / keel::as<keel::f64>(nonNanCount));
    else
        return toOutT<T>(acc);
}

template <typename T, typename Op>
void nanReduceAlongDim(const Value &x, keel::i32 redDim, T *dst)
{
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    const auto ext = bnoExtentForDim(x.dims(), redDim);
    keel::vmath::reduce_bno_op<keel::f64, T>(
        xv.data(), ext.B, ext.N, ext.O, dst, keel::usize{32768u},
        []() noexcept { return NanAccDouble{Op::init, 0u}; },
        [](NanAccDouble a, keel::f64 v) noexcept { return nanAccumStep<Op>(a, v); },
        [](NanAccDouble a) noexcept { return nanFinalize<T, Op>(a.acc, a.count); },
        reduce_detail::reductionWorkers());
}

template <typename T, typename Op>
Value nanReduceAll(const Value &x, ValueType outType, keel::Allocator *mr)
{
    if (x.isEmpty())
        return emptyReductionResult(
            x, 0, outType, keel::IsSame<Op, MeanOp> ? keel::kNaN : Op::init, mr);
    if (x.isScalar() || x.dims().isVector()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
        const T res = keel::vmath::reduce_1d_op(
            xv.data(), xv.size(),
            []() noexcept { return NanAccDouble{Op::init, 0u}; },
            [](NanAccDouble a, keel::f64 v) noexcept { return nanAccumStep<Op>(a, v); },
            [](NanAccDouble a, keel::usize) noexcept { return nanFinalize<T, Op>(a.acc, a.count); });
        return makeNativeScalar<T>(res, outType, mr);
    }
    const keel::i32 redDim = firstNonSingletonDim(x);
    Value out = allocReduceOutput(x, redDim, outType, mr);
    nanReduceAlongDim<T, Op>(x, redDim, out.dataMut<T>());
    return out;
}

template <typename T, typename Op>
Value nanReduceAlongDimImpl(const Value &x, keel::i32 dim, ValueType outType, keel::Allocator *mr)
{
    if (x.isEmpty())
        return emptyReductionResult(
            x, dim, outType, keel::IsSame<Op, MeanOp> ? keel::kNaN : Op::init, mr);
    if (x.isScalar() || x.dims().isVector()) {
        if (dim != firstNonSingletonDim(x)) {
            const keel::usize n = x.numel();
            if (!x.dims().isVector()) {
                if (n == 0u) return Value::matrix(0u, 0u, outType, mr);
                const keel::f64 v0 = x.isComplex() ? x.toComplexScalar().real() : x.toScalar();
                return makeNativeScalar<T>(toOutT<T>(v0), outType, mr);
            }
            Value out = createMatrix({x.dims().rows(), x.dims().cols(), 0u}, outType, mr);
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
            keel::transform(xv, [](keel::f64 v) { return toOutT<T>(v); },
                            keel::MutArrayRef<T>(out.dataMut<T>(), n));
            return out;
        }
        return nanReduceAll<T, Op>(x, outType, mr);
    }
    Value out = allocReduceOutput(x, dim, outType, mr);
    nanReduceAlongDim<T, Op>(x, dim, out.dataMut<T>());
    return out;
}

template <typename T, typename Op>
Value nanReduceAllElementsScalar(const Value &x, ValueType outType, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    const T res = keel::vmath::reduce_1d_op(
        xv.data(), xv.size(),
        []() noexcept { return NanAccDouble{Op::init, 0u}; },
        [](NanAccDouble a, keel::f64 v) noexcept { return nanAccumStep<Op>(a, v); },
        [](NanAccDouble a, keel::usize) noexcept { return nanFinalize<T, Op>(a.acc, a.count); });
    return makeNativeScalar<T>(res, outType, mr);
}

template <typename Op>
Value runNanReduction(const Value &x, keel::i32 dim, ValueType outType, keel::Allocator *mr,
                      bool isAll = false)
{
    return dispatchRealNumericType(outType, [&](auto tag) {
        using T = decltype(tag);
        if (Value fast = reduce_detail::tryFastSumMeanDispatch<Op, T>(
                x, dim, outType, mr, isAll, true);
            !fast.isUnset()) {
            return fast;
        }
        if (isAll)
            return nanReduceAllElementsScalar<T, Op>(x, outType, mr);
        return (dim > 0)
            ? nanReduceAlongDimImpl<T, Op>(x, dim, outType, mr)
            : nanReduceAll<T, Op>(x, outType, mr);
    });
}

inline bool isComplexNaN(keel::c64 c) noexcept
{
    return keel::is_nan(c.real()) || keel::is_nan(c.imag());
}

struct CxNanAcc {
    keel::c64 acc;
    keel::usize count;
};

template <typename Op>
inline CxNanAcc cxNanAccumStep(CxNanAcc a, keel::c64 v) noexcept
{
    if (!isComplexNaN(v)) {
        a.acc = Op::cAccum(a.acc, v);
        ++a.count;
    }
    return a;
}

template <typename Op>
inline keel::c64 cxNanFinalize(CxNanAcc a) noexcept
{
    if constexpr (keel::IsSame<Op, MeanOp>)
        return a.count == 0u ? keel::c64(keel::kNaN, 0.0)
                             : a.acc / keel::as<keel::f64>(a.count);
    else
        return a.acc;
}

template <typename Op>
Value runComplexNanReduction(const Value &x, keel::i32 dim, ValueType outType, keel::Allocator *mr,
                             bool isAll = false)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> cxv = coerce::viewComplex(x, scratch);

    if (isAll || x.isScalar() || x.dims().isVector()) {
        const keel::c64 res = keel::vmath::reduce_1d_op(
            cxv.data(), x.numel(),
            []() noexcept { return CxNanAcc{Op::cInit(), 0u}; },
            [](CxNanAcc a, keel::c64 v) noexcept { return cxNanAccumStep<Op>(a, v); },
            [](CxNanAcc a, keel::usize) noexcept { return cxNanFinalize<Op>(a); });
        return makeComplexOutScalar(res, outType, mr);
    }

    const keel::i32 d = (dim > 0) ? dim : firstNonSingletonDim(x);
    Value out = allocComplexReduceOutput(x, d, outType, mr);
    const auto ext = bnoExtentForDim(x.dims(), d);
    if (outType == ValueType::COMPLEX_SINGLE) {
        keel::vmath::reduce_bno_op<keel::c64, keel::c32>(
            cxv.data(), ext.B, ext.N, ext.O, out.dataMut<keel::c32>(), keel::usize{32768u},
            []() noexcept { return CxNanAcc{Op::cInit(), 0u}; },
            [](CxNanAcc a, keel::c64 v) noexcept { return cxNanAccumStep<Op>(a, v); },
            [](CxNanAcc a) noexcept {
                const keel::c64 z = cxNanFinalize<Op>(a);
                return keel::c32(keel::as<keel::f32>(z.real()), keel::as<keel::f32>(z.imag()));
            },
            reduce_detail::reductionWorkers());
    } else {
        keel::vmath::reduce_bno_op<keel::c64, keel::c64>(
            cxv.data(), ext.B, ext.N, ext.O, out.dataMut<keel::c64>(), keel::usize{32768u},
            []() noexcept { return CxNanAcc{Op::cInit(), 0u}; },
            [](CxNanAcc a, keel::c64 v) noexcept { return cxNanAccumStep<Op>(a, v); },
            [](CxNanAcc a) noexcept { return cxNanFinalize<Op>(a); },
            reduce_detail::reductionWorkers());
    }
    return coerce::narrowComplex(keel::move(out), mr);
}

struct ReductionFlags {
    keel::i32    dim     = 0;
    bool         isAll   = false;
    OutTypeMode  outMode = OutTypeMode::Default;
    bool         omitNan = false;
    keel::SmallArray<keel::i32, 8> dimSet;
};

void parseReductionFlagStep(const Value &x, keel::ArrayRef<Value> opts, keel::usize idx,
                          keel::StringRef fn, ReductionFlags &r,
                          bool &haveDim, bool &haveOutType, bool &haveNanFlag)
{
    if (idx >= opts.size()) return;
    const Value &a = opts[idx];
    if (!a.isEmpty()) {
        if (a.isText()) {
            switch (classifyStringFlag(a)) {
            case StringFlag::All:
                if (haveDim)
                    throw Error(keel::format("{}: dim specified twice", fn),
                                0, 0, fn, "", keel::format_small<96>("numkit:{}:dupDim", fn));
                r.isAll = true; haveDim = true; break;
            case StringFlag::OutType:
                if (haveOutType)
                    throw Error(keel::format("{}: output type specified twice", fn),
                                0, 0, fn, "", keel::format_small<96>("numkit:{}:outtypeDup", fn));
                r.outMode = parseOutTypeMode(a, fn); haveOutType = true; break;
            case StringFlag::NanFlag: {
                if (haveNanFlag)
                    throw Error(keel::format("{}: nan flag specified twice", fn),
                                0, 0, fn, "", keel::format_small<96>("numkit:{}:nanFlagDup", fn));
                const keel::String ns = lowercaseStr(a);
                r.omitNan = (ns == "omitnan" || ns == "omitmissing");
                haveNanFlag = true; break;
            }
            default:
                throw Error(keel::format("{}: unknown flag '{}'", fn, lowercaseStr(a)),
                            0, 0, fn, "", keel::format_small<96>("numkit:{}:badFlag", fn));
            }
        } else {
            if (haveDim)
                throw Error(keel::format("{}: dim specified twice", fn),
                            0, 0, fn, "", keel::format_small<96>("numkit:{}:dupDim", fn));
            if (a.numel() == 1u) {
                r.dim = argcheck::dimArg(a, fn);
            } else {
                r.dimSet = vecdim::parseDimSet(a, fn);
                if (vecdim::coversAllDims(r.dimSet, x)) {
                    r.isAll = true;
                    r.dimSet.clear();
                }
            }
            haveDim = true;
        }
    }
    parseReductionFlagStep(x, opts, idx + 1u, fn, r, haveDim, haveOutType, haveNanFlag);
}

ReductionFlags parseReductionFlags(const Value &x, keel::ArrayRef<Value> opts, keel::StringRef fn)
{
    ReductionFlags r;
    bool haveDim = false;
    bool haveOutType = false;
    bool haveNanFlag = false;
    parseReductionFlagStep(x, opts, 0u, fn, r, haveDim, haveOutType, haveNanFlag);
    return r;
}

template <typename Op, typename DefaultFn>
Value dispatchReductionOpts(const Value &first, keel::ArrayRef<Value> opts, keel::StringRef fn,
                            keel::Allocator *mr, DefaultFn defaultFn)
{
    const ReductionFlags f = parseReductionFlags(first, opts, fn);
    const ValueType inT = first.type();

    auto run = [&](const Value &x, keel::i32 dim, bool isAll) -> Value {
        if (inT == ValueType::COMPLEX || inT == ValueType::COMPLEX_SINGLE) {
            const ValueType cxOutType =
                (inT == ValueType::COMPLEX_SINGLE && f.outMode != OutTypeMode::Double)
                    ? ValueType::COMPLEX_SINGLE
                    : ValueType::COMPLEX;
            return f.omitNan ? runComplexNanReduction<Op>(x, dim, cxOutType, mr, isAll)
                             : runComplexReduction<Op>(x, dim, cxOutType, mr, isAll);
        }
        auto resolveOut = [&]() -> ValueType {
            if (f.outMode == OutTypeMode::Native) return resolveNativeOutType(inT, fn);
            if (f.outMode == OutTypeMode::Default && inT == ValueType::SINGLE) return ValueType::SINGLE;
            return ValueType::DOUBLE;
        };
        if (f.omitNan)
            return runNanReduction<Op>(x, dim, resolveOut(), mr, isAll);
        if (f.outMode == OutTypeMode::Native)
            return runNativeReduction<Op>(x, dim, resolveNativeOutType(inT, fn), mr, isAll);
        if (f.outMode == OutTypeMode::Default && inT == ValueType::SINGLE)
            return runNativeReduction<Op>(x, dim, ValueType::SINGLE, mr, isAll);
        if (isAll)
            return runNativeReduction<Op>(x, 0, ValueType::DOUBLE, mr, true);
        return defaultFn(x, dim);
    };

    if (!f.dimSet.empty()) {
        keel::i32 cDim = 0;
        Value c = !first.isEmpty() ? vecdim::tryCollapseContiguous(first, f.dimSet, cDim, mr) : Value();
        if (!c.isUnset()) {
            return vecdim::expandReduced(run(c, cDim, false), first, f.dimSet, mr);
        }
        Value collapsed = vecdim::collapseDims(first, f.dimSet, mr);
        return vecdim::expandReduced(
            run(collapsed, keel::as<keel::i32>(collapsed.dims().ndim()), false),
            first, f.dimSet, mr);
    }
    return run(first, f.dim, f.isAll);
}

} // namespace

Value sum(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseSumOpts(x, opts.data(), opts.size(), mr);
    return dispatchReductionOpts<reduce_detail::SumOp>(x, opts, "sum", mr,
        [mr](const Value &v, keel::i32 dim) { return (dim > 0) ? sum(v, dim, mr) : sum(v, mr); });
}

Value prod(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseProdOpts(x, opts.data(), opts.size(), mr);
    return dispatchReductionOpts<reduce_detail::ProdOp>(x, opts, "prod", mr,
        [mr](const Value &v, keel::i32 dim) { return (dim > 0) ? prod(v, dim, mr) : prod(v, mr); });
}

Value mean(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseMeanOpts(x, opts.data(), opts.size(), mr);
    return dispatchReductionOpts<MeanOp>(x, opts, "mean", mr,
        [mr](const Value &v, keel::i32 dim) { return (dim > 0) ? mean(v, dim, mr) : mean(v, mr); });
}

} // namespace numkit::math
