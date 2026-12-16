// PRIVATE (src-level) internal declarations and helpers for modules/math data functions.
// Never part of the public <numkit/math.hpp> API.

#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/math.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/dims.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <stem/stats.h>

namespace numkit::math::detail {

inline bool mdIsRowVec(const Value &x) noexcept { return !x.dims().is3D() && x.dims().rows() == 1u; }
inline bool mdIsTextContainer(const Value &v) noexcept { return v.type() == ValueType::CELL || v.type() == ValueType::STRING; }

inline Value mdEmptySetVec(const Value &x, ValueType t, keel::Allocator *mr)
{
    if (x.dims().ndim() == 2 && x.dims().rows() == 0u && x.dims().cols() == 0u) return Value::matrix(0u, 0u, t, mr);
    return mdIsRowVec(x) ? Value::matrix(1u, 0u, t, mr) : Value::matrix(0u, 1u, t, mr);
}

inline Value mdPackRowsMatrix(keel::ArrayRef<keel::f64> colmajor, keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    if (rows == 0u) return Value::matrix(0u, cols, ValueType::DOUBLE, mr);
    Value r = Value::matrixUninit(rows, cols, ValueType::DOUBLE, mr);
    if (cols > 0u) keel::copy_n(colmajor.data(), rows * cols, r.dataMut<keel::f64>());
    return r;
}

inline Value mdNarrowSetOp(Value &&v, ValueType targetType, keel::Allocator *mr)
{
    if (v.isComplex())
        return numkit::coerce::narrowDoubleToSingleIf(v, targetType == ValueType::COMPLEX_SINGLE, mr);
    return numkit::coerce::narrowDoubleToType(keel::move(v), targetType, mr);
}

inline void mdValidateRowsOp(const Value &x, keel::StringRef fn, keel::StringRef argName, keel::i32 argNum)
{
    argcheck::ArgVoice voice;
    voice.badClass = "rowsType"; voice.not2D = "rowsND";
    argcheck::require(x, fn, argName, argNum,
                      argcheck::kRealNumeric | argcheck::ClsLog | argcheck::ClsChr,
                      argcheck::Attr::Real | argcheck::Attr::Matrix2D, voice);
}

inline void mdExtractTextElements(const Value &in, keel::StringRef fn, keel::Array<keel::String> &dst, keel::Allocator *sa)
{
    const ValueType t = in.type();
    const keel::usize n = in.numel();
    dst.reserve(n);
    for (keel::usize i = 0u; i < n; ++i) {
        if (t == ValueType::STRING) { dst.push_back(numkit::strings::elem(in, i, sa)); continue; }
        if (t == ValueType::CELL) {
            const Value &el = numkit::cells::at(in, i);
            if (!el.isText())
                throw Error(keel::format("{}: cell array elements must be character vectors or strings", fn),
                            0, 0, fn, "", keel::format("numkit:{}:cellNotChar", fn));
            dst.push_back(el.toString(sa));
            continue;
        }
        throw Error(keel::format("{}: expected string or cell array of text", fn), 0, 0, fn, "", keel::format("numkit:{}:inputType", fn));
    }
}

inline void mdExtractTextPair(const Value &a, const Value &b, keel::StringRef fn,
                              keel::Array<keel::String> &va, keel::Array<keel::String> &vb, keel::Allocator *sa)
{
    if (a.type() == ValueType::CHAR) va.push_back(a.toString(sa)); else mdExtractTextElements(a, fn, va, sa);
    if (b.type() == ValueType::CHAR) vb.push_back(b.toString(sa)); else mdExtractTextElements(b, fn, vb, sa);
}

inline Value mdPackTextArray(keel::ArrayRef<keel::String> vals, ValueType targetType, bool asRow, bool empty0x0, keel::Allocator *mr)
{
    const keel::usize k = vals.size();
    const keel::usize outR = (k == 0u && empty0x0) ? 0u : (asRow ? 1u : k);
    const keel::usize outC = (k == 0u && empty0x0) ? 0u : (asRow ? k : 1u);
    Value out = (targetType == ValueType::STRING) ? numkit::strings::array(outR, outC, mr) : numkit::cells::create(outR, outC, mr);
    for (keel::usize j = 0u; j < k; ++j) {
        if (targetType == ValueType::STRING) numkit::strings::elemSet(out, j, vals[j]);
        else numkit::cells::atMut(out, j) = Value::fromString(vals[j], mr);
    }
    return out;
}

inline void mdParseSetFlags(keel::ArrayRef<Value> opts, keel::StringRef fn, bool allowOrder, bool allowOcc,
                            bool &useRows, bool &stable, bool &last)
{
    useRows = false; stable = false; last = false;
    bool seenOrder = false, seenOcc = false;
    auto setFlag = [&](bool &dst, bool &seen, bool val) {
        if (seen && dst != val)
            throw Error(keel::format("{}: conflicting option flags", fn), 0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
        dst = val; seen = true;
    };
    for (keel::usize i = 0u; i < opts.size(); ++i) {
        if (!opts[i].isText())
            throw Error(keel::format("{}: option arguments must be string flags", fn), 0, 0, fn, "", keel::format("numkit:{}:badArg", fn));
        const keel::String s = opts[i].toString();
        const keel::StringRef sr(s);
        if (sr.equals_ignore_ascii_case("rows")) useRows = true;
        else if (allowOrder && sr.equals_ignore_ascii_case("stable")) setFlag(stable, seenOrder, true);
        else if (allowOrder && sr.equals_ignore_ascii_case("sorted")) setFlag(stable, seenOrder, false);
        else if (allowOcc && sr.equals_ignore_ascii_case("last"))     setFlag(last, seenOcc, true);
        else if (allowOcc && sr.equals_ignore_ascii_case("first"))    setFlag(last, seenOcc, false);
        else throw Error(keel::format("{}: unknown flag '{}'", fn, s), 0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
    }
}

inline HistBinMethod mdParseHistMethod(keel::StringRef m, keel::StringRef fn)
{
    if (m.equals_ignore_ascii_case("auto"))     return HistBinMethod::Auto;
    if (m.equals_ignore_ascii_case("scott"))    return HistBinMethod::Scott;
    if (m.equals_ignore_ascii_case("fd"))       return HistBinMethod::Fd;
    if (m.equals_ignore_ascii_case("integers")) return HistBinMethod::Integers;
    if (m.equals_ignore_ascii_case("sturges"))  return HistBinMethod::Sturges;
    if (m.equals_ignore_ascii_case("sqrt"))     return HistBinMethod::Sqrt;
    throw Error(keel::format("{}: 'BinMethod' '{}' not supported", fn, m), 0, 0, fn, "", keel::format("numkit:{}:badBinMethod", fn));
}

inline HistNorm mdParseHistNorm(keel::StringRef m, keel::StringRef fn)
{
    if (m.equals_ignore_ascii_case("count"))        return HistNorm::Count;
    if (m.equals_ignore_ascii_case("probability"))  return HistNorm::Probability;
    if (m.equals_ignore_ascii_case("countdensity")) return HistNorm::CountDensity;
    if (m.equals_ignore_ascii_case("pdf"))          return HistNorm::Pdf;
    if (m.equals_ignore_ascii_case("cumcount"))     return HistNorm::CumCount;
    if (m.equals_ignore_ascii_case("cdf"))          return HistNorm::Cdf;
    throw Error(keel::format("{}: unknown Normalization '{}'", fn, m), 0, 0, fn, "", keel::format("numkit:{}:badNorm", fn));
}

inline void mdComputeHistcStridedShape(const Value &x, keel::i32 dim, keel::usize nEdges,
                                       keel::usize &outer, keel::usize &dimLen, keel::usize &inner, Dims &outDims)
{
    const Dims &d = x.dims();
    const keel::i32 nd = d.ndim(), outNd = (dim > nd) ? dim : nd;
    keel::usize dimsBuf[32]{};
    inner = 1u; outer = 1u; dimLen = 1u;
    for (keel::i32 k = 0; k < outNd; ++k) {
        const keel::usize ext = (k < nd) ? d.dim(k) : 1u;
        if (k + 1 < dim) { inner *= ext; dimsBuf[k] = ext; }
        else if (k + 1 == dim) { dimLen = ext; dimsBuf[k] = nEdges; }
        else { outer *= ext; dimsBuf[k] = ext; }
    }
    outDims = Dims(dimsBuf, outNd);
}

[[noreturn]] inline void mdThrowAccumErr(stem::stats::AccumError err)
{
    if (err == stem::stats::AccumError::SizeRank)
        throw Error("accumarray: sz length must be at least size(subs, 2)", 0, 0, "accumarray", "", "numkit:accumarray:sizeRank");
    if (err == stem::stats::AccumError::SubRange)
        throw Error("accumarray: subscripts must be positive integers", 0, 0, "accumarray", "", "numkit:accumarray:subRange");
    if (err == stem::stats::AccumError::SubNotInteger)
        throw Error("accumarray: subscripts must be integer-valued", 0, 0, "accumarray", "", "numkit:accumarray:subInt");
    throw Error("accumarray: subscript exceeds output dimension", 0, 0, "accumarray", "", "numkit:accumarray:subOOB");
}

inline void mdResolveSzVec(const Value &sz, keel::StringRef fn, keel::Array<keel::usize> &shape, keel::Allocator *sa)
{
    if (sz.isEmpty()) return;
    if ((!sz.isNumeric() && !sz.isLogical()) || sz.isComplex() || !sz.dims().isVector())
        throw Error(keel::format("{}: sz must be a real numeric vector", fn), 0, 0, fn, "", keel::format("numkit:{}:sizeType", fn));
    keel::ArenaTemp scratch = keel::get_scratch(sa);
    const auto sv = numkit::coerce::viewDouble(sz, scratch);
    shape.resize(sv.size());
    for (keel::usize i = 0u; i < sv.size(); ++i) {
        if (!keel::is_finite(sv[i]) || sv[i] < 0.0 || sv[i] != keel::floor(sv[i]))
            throw Error(keel::format("{}: sz entries must be non-negative integers", fn), 0, 0, fn, "", keel::format("numkit:{}:sizeRange", fn));
        shape[i] = keel::as<keel::usize>(sv[i]);
    }
}

inline Value mdAllocAccumOutput(const keel::usize *shape, keel::usize nShape, ValueType t, keel::Allocator *mr)
{
    if (nShape == 1u) return Value::matrix(shape[0], 1u, t, mr);
    if (nShape == 2u) return Value::matrix(shape[0], shape[1], t, mr);
    return Value::matrixND(shape, keel::as<keel::i32>(nShape), t, mr);
}

inline Value mdAccumGeneralRun(const Value &subs, const Value &vals, keel::ArrayRef<keel::usize> shape,
                               keel::f64 fillVal, const Value &handle, PluginContext *ctx, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(handle, ctx, "accumarray", mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();
    const keel::usize n = subs.dims().rows(), d = (subs.dims().ndim() <= 1 || subs.dims().cols() == 0u) ? 1u : subs.dims().cols();
    const keel::MatRef<keel::f64> subsRef(keel::ArrayRef<keel::f64>(numkit::coerce::viewDouble(subs, scratch).data(), n * d), n, d);
    const bool valIsScalar = vals.isScalar();
    stem::stats::AccumBucketsResult buckets(sa);
    const auto err = stem::stats::accum_group_buckets_f64(
        subsRef, valIsScalar ? keel::ArrayRef<keel::f64>{} : numkit::coerce::viewDouble(vals, scratch),
        valIsScalar, valIsScalar ? vals.toScalar() : 0.0, shape, buckets, sa);
    if (err != stem::stats::AccumError::Ok) mdThrowAccumErr(err);

    Value out = mdAllocAccumOutput(shape.data(), shape.size(), ValueType::DOUBLE, mr);
    if (buckets.total_cells == 0u) return out;
    keel::f64 *dst = out.dataMut<keel::f64>();
    for (keel::usize i = 0u; i < buckets.total_cells; ++i) {
        const keel::usize len = buckets.counts[i];
        if (len == 0u) { dst[i] = fillVal; continue; }
        Value g = Value::matrixUninit(len, 1u, ValueType::DOUBLE, mr);
        keel::copy_n(buckets.ordered.data() + buckets.offsets[i], len, g.dataMut<keel::f64>());
        dst[i] = ctx->callFunctionHandle(handle, keel::ArrayRef<Value>(&g, 1u)).toScalar();
    }
    return out;
}

inline Value mdGatherColSub(keel::MatRef<keel::f64> aRef, keel::usize col, keel::ArrayRef<keel::usize> rows, keel::Allocator *mr)
{
    Value sub = Value::matrixUninit(rows.size(), 1u, ValueType::DOUBLE, mr);
    stem::stats::gather_col_rows_f64(aRef, col, rows, keel::MutArrayRef<keel::f64>(sub.dataMut<keel::f64>(), rows.size()));
    return sub;
}

inline void mdSplitapplyRun(const Value &fun, keel::ArrayRef<Value> args,
                            PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fun, ctx, "splitapply", mr);
    if (args.size() < 2u) argcheck::checkNargin(1u + args.size(), 3u, "splitapply");
    const Value &gVal = args[args.size() - 1u];
    argcheck::require(gVal, "splitapply", "G", keel::as<keel::i32>(args.size()),
                      argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    if (!gVal.isEmpty() && !gVal.isScalar() && !gVal.dims().isVector())
        throw Error("splitapply: G must be a vector of positive integers",
                    0, 0, "splitapply", "", "numkit:splitapply:badGroup");
    const keel::usize nIn = args.size() - 1u, n = gVal.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();
    const keel::ArrayRef<keel::f64> gView = numkit::coerce::viewDouble(gVal, scratch);
    for (keel::usize i = 0u; i < gView.size(); ++i) {
        const keel::f64 gd = gView[i];
        if (keel::is_nan(gd)) continue;
        if (!keel::is_finite(gd) || gd < 1.0 || gd != keel::floor(gd))
            throw Error("splitapply: G must contain positive integers",
                        0, 0, "splitapply", "", "numkit:splitapply:badGroup");
    }
    keel::Array<keel::MatRef<keel::f64>> matRefs(sa);
    matRefs.reserve(nIn);
    for (keel::usize k = 0u; k < nIn; ++k) {
        const Value &xk = args[k];
        const bool asVec = xk.dims().isVector() && xk.numel() == n;
        if (!asVec && xk.dims().rows() != n)
            throw Error("splitapply: all data arguments must have length matching G", 0, 0, "splitapply", "", "numkit:splitapply:shape");
        const keel::usize kr = asVec ? n : xk.dims().rows(), kc = asVec ? 1u : xk.dims().cols();
        matRefs.push_back(keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(numkit::coerce::viewDouble(xk, scratch).data(), kr * kc), kr, kc));
    }

    const auto sp = stem::stats::splitapply_buckets_f64(gView, sa);
    const keel::usize nOut = keel::max<keel::usize>(outs.size(), 1u), nGroups = sp.buckets.size();
    keel::Array<Value> packedOuts(nOut, mr);
    for (keel::usize o = 0u; o < nOut; ++o) packedOuts[o] = Value::matrixUninit(nGroups, 1u, ValueType::DOUBLE, mr);
    for (keel::usize gIdx = 0u; gIdx < nGroups; ++gIdx) {
        const auto &idxs = sp.buckets[gIdx];
        keel::Array<Value> callArgs(nIn, mr);
        for (keel::usize k = 0u; k < nIn; ++k) {
            const keel::usize kn = idxs.size(), kc = matRefs[k].cols();
            Value sub = Value::matrixUninit(kn, kc, ValueType::DOUBLE, mr);
            stem::stats::gather_rows_f64(matRefs[k], idxs.as_ref(),
                keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(sub.dataMut<keel::f64>(), kn * kc), kn, kc));
            callArgs[k] = keel::move(sub);
        }
        const auto res = ctx->callFunctionHandleMulti(fun, callArgs.as_ref(), nOut);
        for (keel::usize o = 0u; o < nOut; ++o) packedOuts[o].dataMut<keel::f64>()[gIdx] = (o < res.size()) ? res[o].toScalar() : keel::kNaN;
    }
    for (keel::usize o = 0u; o < outs.size(); ++o) outs[o] = keel::move(packedOuts[o]);
}

inline void mdGrouptransformHandleRun(const Value &a, const Value &g, const Value &fn,
                                     PluginContext *ctx, Value &outB, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fn, ctx, "grouptransform", mr);
    const keel::usize nRows = a.dims().rows(), nCols = (a.dims().ndim() >= 2) ? a.dims().cols() : 1u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto gb = stem::stats::group_buckets_f64(numkit::coerce::viewDouble(g, scratch), scratch.allocator());
    const keel::MatRef<keel::f64> aRef(keel::ArrayRef<keel::f64>(numkit::coerce::viewDouble(a, scratch).data(), nRows * nCols), nRows, nCols);
    outB = Value::matrixUninit(nRows, nCols, ValueType::DOUBLE, mr);
    keel::fill_n(outB.dataMut<keel::f64>(), nRows * nCols, keel::kNaN);
    keel::MutMatRef<keel::f64> bRef(keel::MutArrayRef<keel::f64>(outB.dataMut<keel::f64>(), nRows * nCols), nRows, nCols);

    for (keel::usize c = 0u; c < nCols; ++c) {
        for (keel::usize gi = 0u; gi < gb.buckets.size(); ++gi) {
            const auto &rows = gb.buckets[gi];
            const keel::usize kn = rows.size();
            if (kn == 0u) continue;
            Value sub = mdGatherColSub(aRef, c, rows.as_ref(), mr);
            Value r = ctx->callFunctionHandle(fn, keel::ArrayRef<Value>(&sub, 1u));
            if (r.numel() == kn) { keel::ArenaTemp rs = keel::get_scratch(mr); stem::stats::scatter_col_rows_f64(numkit::coerce::viewDouble(r, rs), rows.as_ref(), c, bRef); }
            else if (r.numel() == 1u) { stem::stats::scatter_col_scalar_f64(r.toScalar(), rows.as_ref(), c, bRef); }
            else { throw Error("grouptransform: function handle must return scalar or group-length vector", 0, 0, "grouptransform", "", "numkit:grouptransform:handleSize"); }
        }
    }
}

inline void mdGroupfilterRun(const Value &a, const Value &g, const Value &pred,
                             PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(pred, ctx, "groupfilter", mr);
    const keel::usize nRows = a.dims().rows(), nCols = (a.dims().ndim() >= 2) ? a.dims().cols() : 1u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();
    const auto gv = numkit::coerce::viewDouble(g, scratch);
    const auto gb = stem::stats::group_buckets_f64(gv, sa);
    const keel::MatRef<keel::f64> aRef(keel::ArrayRef<keel::f64>(numkit::coerce::viewDouble(a, scratch).data(), nRows * nCols), nRows, nCols);
    keel::Array<keel::usize> keptIdx(sa);
    keptIdx.reserve(nRows);
    for (keel::usize gi = 0u; gi < gb.buckets.size(); ++gi) {
        const auto &rows = gb.buckets[gi];
        const keel::usize kn = rows.size();
        if (kn == 0u) continue;
        Value sub = Value::matrixUninit(kn, nCols, ValueType::DOUBLE, mr);
        stem::stats::gather_rows_f64(aRef, rows.as_ref(),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(sub.dataMut<keel::f64>(), kn * nCols), kn, nCols));
        Value r = ctx->callFunctionHandle(pred, keel::ArrayRef<Value>(&sub, 1u));
        keel::ArenaTemp rs = keel::get_scratch(mr);
        const auto rv = numkit::coerce::viewDouble(r, rs);
        if (rv.size() == kn) {
            for (keel::usize j = 0u; j < kn; ++j) if (rv[j] != 0.0) keptIdx.push_back(rows[j]);
        } else {
            bool allTrue = true;
            for (keel::usize j = 0u; j < rv.size(); ++j) if (rv[j] == 0.0) { allTrue = false; break; }
            if (allTrue) keptIdx.append(rows.as_ref());
        }
    }
    keel::sort(keptIdx.begin(), keptIdx.end());
    const keel::usize kRows = keptIdx.size();
    Value outB = Value::matrixUninit(kRows, nCols, ValueType::DOUBLE, mr);
    if (kRows > 0u && nCols > 0u)
        stem::stats::gather_rows_f64(aRef, keptIdx.as_ref(),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(outB.dataMut<keel::f64>(), kRows * nCols), kRows, nCols));
    outs[0] = keel::move(outB);
    if (outs.size() >= 2u) {
        Value outBG = Value::matrixUninit(kRows, 1u, ValueType::DOUBLE, mr);
        if (kRows > 0u) stem::stats::gather_vec_f64(gv, keptIdx.as_ref(), keel::MutArrayRef<keel::f64>(outBG.dataMut<keel::f64>(), kRows));
        outs[1] = keel::move(outBG);
    }
}

inline void mdGroupsummaryHandleRun(const Value &a, const Value &g, const Value &fn,
                                    PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fn, ctx, "groupsummary", mr);
    const keel::usize nRows = a.dims().rows(), nCols = (a.dims().ndim() >= 2) ? a.dims().cols() : 1u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto gb = stem::stats::group_buckets_f64(numkit::coerce::viewDouble(g, scratch), scratch.allocator());
    const keel::usize nGroups = gb.buckets.size();
    const keel::MatRef<keel::f64> aRef(keel::ArrayRef<keel::f64>(numkit::coerce::viewDouble(a, scratch).data(), nRows * nCols), nRows, nCols);

    Value outB = Value::matrixUninit(nGroups, nCols, ValueType::DOUBLE, mr);
    keel::f64 *bd = outB.dataMut<keel::f64>();
    for (keel::usize c = 0u; c < nCols; ++c) {
        for (keel::usize gi = 0u; gi < nGroups; ++gi) {
            Value sub = mdGatherColSub(aRef, c, gb.buckets[gi].as_ref(), mr);
            bd[gi + c * nGroups] = ctx->callFunctionHandle(fn, keel::ArrayRef<Value>(&sub, 1u)).toScalar();
        }
    }
    outs[0] = keel::move(outB);
    if (outs.size() >= 2u) {
        Value bg = Value::matrixUninit(nGroups, 1u, ValueType::DOUBLE, mr);
        if (!gb.unique_vals.empty()) keel::copy_n(gb.unique_vals.data(), gb.unique_vals.size(), bg.dataMut<keel::f64>());
        if (gb.have_nan) bg.dataMut<keel::f64>()[gb.unique_vals.size()] = keel::kNaN;
        outs[1] = keel::move(bg);
    }
    if (outs.size() >= 3u) {
        Value bc = Value::matrixUninit(nGroups, 1u, ValueType::DOUBLE, mr);
        for (keel::usize gi = 0u; gi < nGroups; ++gi) bc.dataMut<keel::f64>()[gi] = keel::as<keel::f64>(gb.buckets[gi].size());
        outs[2] = keel::move(bc);
    }
}

keel::ArrayRef<keel::f64> mdValidateEdges(const Value &edges, keel::ArenaTemp &scratch, keel::StringRef fn);
keel::f64 mdValidatePositiveIntCount(const Value &v, keel::i32 argPos, keel::StringRef fn, keel::StringRef tag);

} // namespace numkit::math::detail
