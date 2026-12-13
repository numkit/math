// modules/math/src/hist.cpp
//
// Histograms, discretization, and accumulation:
// histcounts, histcountsAutoEdges, histcounts2, histc, discretize, accumarray.

#include "math_data_internal.hpp"
#include <numkit/math.hpp>
#include <numkit/value/sparse_ops.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

namespace numkit::math {
namespace {

stem::stats::HistBinMethod toStemMethod(HistBinMethod m) noexcept
{
    switch (m) {
    case HistBinMethod::Auto:     return stem::stats::HistBinMethod::Auto;
    case HistBinMethod::Scott:    return stem::stats::HistBinMethod::Scott;
    case HistBinMethod::Fd:       return stem::stats::HistBinMethod::Fd;
    case HistBinMethod::Integers: return stem::stats::HistBinMethod::Integers;
    case HistBinMethod::Sturges:  return stem::stats::HistBinMethod::Sturges;
    case HistBinMethod::Sqrt:     return stem::stats::HistBinMethod::Sqrt;
    }
    return stem::stats::HistBinMethod::Auto;
}

stem::stats::HistNorm toStemNorm(HistNorm n) noexcept
{
    switch (n) {
    case HistNorm::Count:        return stem::stats::HistNorm::Count;
    case HistNorm::Probability:  return stem::stats::HistNorm::Probability;
    case HistNorm::CountDensity: return stem::stats::HistNorm::CountDensity;
    case HistNorm::Pdf:          return stem::stats::HistNorm::Pdf;
    case HistNorm::CumCount:     return stem::stats::HistNorm::CumCount;
    case HistNorm::Cdf:          return stem::stats::HistNorm::Cdf;
    }
    return stem::stats::HistNorm::Count;
}

stem::stats::HistBinSpec toStemSpec(const HistBinSpec &s) noexcept
{
    stem::stats::HistBinSpec out;
    out.method = toStemMethod(s.method);
    out.has_num_bins = s.hasNumBins;
    out.num_bins = s.numBins;
    out.has_bin_width = s.hasBinWidth;
    out.bin_width = s.binWidth;
    out.has_bin_limits = s.hasBinLimits;
    out.lim_lo = s.limLo;
    out.lim_hi = s.limHi;
    return out;
}

keel::ArrayRef<keel::f64> validateEdges(const Value &edges, keel::ArenaTemp &scratch, const char *fn)
{
    argcheck::requireNumericOrLogical(edges, fn, "edges", 2, argcheck::Attr::Real);
    if (edges.numel() < 2u)
        throw Error(keel::format("{}: edges must have length >= 2", fn),
                    0, 0, fn, "", keel::format("numkit:{}:shortEdges", fn));
    const keel::ArrayRef<keel::f64> ev = edges.viewDouble(scratch);
    if (!stem::stats::is_nondecreasing(ev))
        throw Error(keel::format("{}: edges must be non-decreasing", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badEdges", fn));
    return ev;
}

keel::f64 validatePositiveIntCount(const Value &v, keel::i32 argPos, const char *fn, const char *tag)
{
    const keel::f64 d = argcheck::expectedReal(v, argPos, "nbins", fn);
    if (!(keel::is_finite(d) && d >= 1.0 && d == keel::floor(d)))
        throw Error(keel::format("{}: number of bins must be a positive integer", fn),
                    0, 0, fn, "", keel::format("numkit:{}:{}", fn, tag));
    return d;
}

void parsePairOrScalarBinSpec(const Value &v, keel::i32 argPos, const char *name,
                              bool wantInt, keel::f64 &xOut, keel::f64 &yOut, const char *tag)
{
    argcheck::requireNumericOrLogical(v, "histcounts2", name, argPos, argcheck::Attr::Real);
    auto chk = [&](keel::f64 val) {
        const bool ok = wantInt ? (keel::is_finite(val) && val >= 1.0 && val == keel::floor(val))
                                : (keel::is_finite(val) && val > 0.0);
        if (!ok)
            throw Error(keel::format("histcounts2: '{}' must be positive {}", name, wantInt ? "integer(s)" : "real(s)"),
                        0, 0, "histcounts2", "", keel::format("numkit:histcounts2:{}", tag));
        return val;
    };
    if (v.numel() == 1u) {
        xOut = yOut = chk(v.toScalar());
    } else if (v.numel() == 2u) {
        keel::f64 buf[2];
        v.copyAsDouble(buf);
        xOut = chk(buf[0]);
        yOut = chk(buf[1]);
    } else {
        throw Error(keel::format("histcounts2: '{}' must be a scalar or 2-element vector", name),
                    0, 0, "histcounts2", "", keel::format("numkit:histcounts2:{}", tag));
    }
}

bool tryMapBuiltinReducer(const Value &h, stem::stats::AccumOp &op)
{
    if (!h.isFuncHandle())
        throw Error("accumarray: fun argument must be a function handle",
                    0, 0, "accumarray", "", "numkit:accumarray:fnType");
    const keel::StringRef s = h.funcHandleNameRef();
    if (s.equals_ignore_ascii_case("sum"))  { op = stem::stats::AccumOp::Sum;  return true; }
    if (s.equals_ignore_ascii_case("max"))  { op = stem::stats::AccumOp::Max;  return true; }
    if (s.equals_ignore_ascii_case("min"))  { op = stem::stats::AccumOp::Min;  return true; }
    if (s.equals_ignore_ascii_case("prod")) { op = stem::stats::AccumOp::Prod; return true; }
    if (s.equals_ignore_ascii_case("mean")) { op = stem::stats::AccumOp::Mean; return true; }
    if (s.equals_ignore_ascii_case("any"))  { op = stem::stats::AccumOp::Any;  return true; }
    if (s.equals_ignore_ascii_case("all"))  { op = stem::stats::AccumOp::All;  return true; }
    return false;
}

} // namespace

Value histcountsAutoEdges(const Value &x, const HistBinSpec &spec, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(x, "histcounts", "X", 1, argcheck::Attr::Real);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::Array<keel::f64> edges = stem::stats::hist_auto_edges(
        xv, toStemSpec(spec), scratch.allocator());
    return Value::fromRow(edges.as_ref(), mr);
}

Value histcounts(const Value &x, const Value &edges, HistNorm norm, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(x, "histcounts", "X", 1, argcheck::Attr::Real);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> ev = validateEdges(edges, scratch, "histcounts");
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::usize nBins = ev.size() - 1u;
    Value counts = Value::matrixUninit(1u, nBins, ValueType::DOUBLE, mr);
    keel::discard(stem::stats::histcounts_1d(
        xv, ev, toStemNorm(norm),
        keel::MutArrayRef<keel::f64>(counts.doubleDataMut(), nBins), {}));
    return counts;
}

void histcounts(const Value &x, keel::ArrayRef<Value> opts,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::requireNumericOrLogical(x, "histcounts", "X", 1, argcheck::Attr::Real);

    HistNorm norm = HistNorm::Count;
    Value edgesVal = Value::Empty;
    bool haveEdges = false;
    HistBinSpec spec;

    argcheck::ArgParser parser(opts, "histcounts", 2u);
    if (const Value *posArg = parser.consumePositionalNonText()) {
        argcheck::requireNumericOrLogical(*posArg, "histcounts", "edges", 2, argcheck::Attr::Real);
        if (posArg->numel() == 1u) {
            spec.hasNumBins = true;
            spec.numBins = validatePositiveIntCount(*posArg, 2, "histcounts", "badNumBins");
        } else {
            edgesVal = *posArg;
            haveEdges = true;
        }
    }

    parser.parse(
        argcheck::optCustom("Normalization", [&](const Value &v) {
            if (!v.isText())
                throw Error("histcounts: 'Normalization' value must be a string",
                            0, 0, "histcounts", "", "numkit:histcounts:badNorm");
            norm = detail::mdParseHistNorm(v.asStringRef(), "histcounts");
        }),
        argcheck::optCustom("BinEdges", [&](const Value &v) {
            edgesVal = v;
            haveEdges = true;
        }),
        argcheck::optCustom("NumBins", [&](const Value &v, keel::i32 argPos) {
            spec.hasNumBins = true;
            spec.numBins = validatePositiveIntCount(v, argPos, "histcounts", "badNumBins");
        }),
        argcheck::optCustom("BinWidth", [&](const Value &v, keel::i32 argPos) {
            const keel::f64 w = argcheck::expectedReal(v, argPos, "BinWidth", "histcounts");
            if (!(keel::is_finite(w) && w > 0.0))
                throw Error("histcounts: 'BinWidth' must be a positive scalar",
                            0, 0, "histcounts", "", "numkit:histcounts:badBinWidth");
            spec.hasBinWidth = true;
            spec.binWidth = w;
        }),
        argcheck::optPair(spec.limLo, spec.limHi, "BinLimits").ordered().track(spec.hasBinLimits),
        argcheck::optCustom("BinMethod", [&](const Value &v) {
            if (!v.isText())
                throw Error("histcounts: 'BinMethod' value must be a string",
                            0, 0, "histcounts", "", "numkit:histcounts:badBinMethod");
            spec.method = detail::mdParseHistMethod(v.asStringRef(), "histcounts");
        })
    );

    Value effEdges = haveEdges ? edgesVal : histcountsAutoEdges(x, spec, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> ev = validateEdges(effEdges, scratch, "histcounts");
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::usize nBins = ev.size() - 1u;

    Value counts = Value::matrixUninit(1u, nBins, ValueType::DOUBLE, mr);
    Value binOut;
    keel::MutArrayRef<keel::f64> binRef{};
    if (outs.size() >= 3u) {
        binOut = x.isEmpty() ? Value::like(x, ValueType::DOUBLE, mr) : Value::likeUninit(x, ValueType::DOUBLE, mr);
        if (!x.isEmpty()) binRef = keel::MutArrayRef<keel::f64>(binOut.doubleDataMut(), x.numel());
    }
    keel::discard(stem::stats::histcounts_1d(
        xv, ev, toStemNorm(norm),
        keel::MutArrayRef<keel::f64>(counts.doubleDataMut(), nBins), binRef));

    outs[0] = keel::move(counts);
    if (outs.size() >= 2u) outs[1] = Value::fromRow(ev, mr);
    if (outs.size() >= 3u) outs[2] = keel::move(binOut);
}

Value histcounts(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    histcounts(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void histcounts2(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::requireNumericOrLogical(x, "histcounts2", "X", 1, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(y, "histcounts2", "Y", 2, argcheck::Attr::Real);
    if (x.numel() != y.numel())
        throw Error("histcounts2: X and Y must have the same number of elements",
                    0, 0, "histcounts2", "", "numkit:histcounts2:sizeMismatch");

    HistNorm norm = HistNorm::Count;
    Value xEdgesVal = Value::Empty, yEdgesVal = Value::Empty;
    bool haveXEdges = false, haveYEdges = false;
    stem::stats::Hist2BinSpec spec;

    argcheck::ArgParser parser(opts, "histcounts2", 3u);
    const Value *p1 = parser.consumePositionalNonText();
    const Value *p2 = p1 ? parser.consumePositionalNonText() : nullptr;
    if (p1 && p2) {
        xEdgesVal = *p1; yEdgesVal = *p2;
        haveXEdges = haveYEdges = true;
    } else if (p1) {
        argcheck::requireNumericOrLogical(*p1, "histcounts2", "nbins", 3, argcheck::Attr::Real);
        if (p1->numel() <= 2u) {
            spec.has_num_bins = true;
            parsePairOrScalarBinSpec(*p1, 3, "NumBins", true, spec.num_bins_x, spec.num_bins_y, "badNumBins");
        } else {
            xEdgesVal = *p1; yEdgesVal = *p1;
            haveXEdges = haveYEdges = true;
        }
    }

    parser.parse(
        argcheck::optCustom("Normalization", [&](const Value &v) {
            if (!v.isText())
                throw Error("histcounts2: 'Normalization' value must be a string", 0, 0, "histcounts2", "", "numkit:histcounts2:badNorm");
            norm = detail::mdParseHistNorm(v.asStringRef(), "histcounts2");
        }),
        argcheck::optCustom("XBinEdges", [&](const Value &v) { xEdgesVal = v; haveXEdges = true; }),
        argcheck::optCustom("YBinEdges", [&](const Value &v) { yEdgesVal = v; haveYEdges = true; }),
        argcheck::optCustom("NumBins", [&](const Value &v, keel::i32 argPos) {
            spec.has_num_bins = true;
            parsePairOrScalarBinSpec(v, argPos, "NumBins", true, spec.num_bins_x, spec.num_bins_y, "badNumBins");
        }),
        argcheck::optCustom("BinWidth", [&](const Value &v, keel::i32 argPos) {
            spec.has_bin_width = true;
            parsePairOrScalarBinSpec(v, argPos, "BinWidth", false, spec.bin_width_x, spec.bin_width_y, "badBinWidth");
        }),
        argcheck::optPair(spec.x_lim_lo, spec.x_lim_hi, "XBinLimits").ordered().track(spec.has_x_limits),
        argcheck::optPair(spec.y_lim_lo, spec.y_lim_hi, "YBinLimits").ordered().track(spec.has_y_limits),
        argcheck::optCustom("BinMethod", [&](const Value &v) {
            if (!v.isText())
                throw Error("histcounts2: 'BinMethod' value must be a string", 0, 0, "histcounts2", "", "numkit:histcounts2:badBinMethod");
            const auto m = toStemMethod(detail::mdParseHistMethod(v.asStringRef(), "histcounts2"));
            spec.x_method = spec.y_method = m;
        })
    );

    if (x.isEmpty() && !haveXEdges && !haveYEdges && !spec.has_num_bins && !spec.has_bin_width) {
        outs[0] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(1u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(1u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() >= 4u) outs[3] = Value::like(x, ValueType::DOUBLE, mr);
        if (outs.size() >= 5u) outs[4] = Value::like(y, ValueType::DOUBLE, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();
    const auto xv = x.viewDouble(scratch);
    const auto yv = y.viewDouble(scratch);
    keel::Array<keel::f64> autoX(sa), autoY(sa);
    if (!haveXEdges || !haveYEdges) {
        keel::discard(stem::stats::histcounts2_auto_edges(xv, yv, spec, autoX, autoY, sa));
    }
    const keel::ArrayRef<keel::f64> xe = haveXEdges ? validateEdges(xEdgesVal, scratch, "histcounts2") : autoX.as_ref();
    const keel::ArrayRef<keel::f64> ye = haveYEdges ? validateEdges(yEdgesVal, scratch, "histcounts2") : autoY.as_ref();
    const keel::usize nx = xe.size() - 1u, ny = ye.size() - 1u;

    Value counts = Value::matrixUninit(nx, ny, ValueType::DOUBLE, mr);
    Value bxVal, byVal;
    keel::MutArrayRef<keel::f64> bxRef{}, byRef{};
    if (outs.size() >= 4u) {
        bxVal = x.isEmpty() ? Value::like(x, ValueType::DOUBLE, mr) : Value::likeUninit(x, ValueType::DOUBLE, mr);
        if (!x.isEmpty()) bxRef = keel::MutArrayRef<keel::f64>(bxVal.doubleDataMut(), x.numel());
    }
    if (outs.size() >= 5u) {
        byVal = y.isEmpty() ? Value::like(y, ValueType::DOUBLE, mr) : Value::likeUninit(y, ValueType::DOUBLE, mr);
        if (!y.isEmpty()) byRef = keel::MutArrayRef<keel::f64>(byVal.doubleDataMut(), y.numel());
    }
    keel::discard(stem::stats::histcounts2_2d(
        xv, yv, xe, ye, toStemNorm(norm),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(counts.doubleDataMut(), nx * ny), nx, ny),
        bxRef, byRef));

    outs[0] = keel::move(counts);
    if (outs.size() >= 2u) outs[1] = Value::fromRow(xe, mr);
    if (outs.size() >= 3u) outs[2] = Value::fromRow(ye, mr);
    if (outs.size() >= 4u) outs[3] = keel::move(bxVal);
    if (outs.size() >= 5u) outs[4] = keel::move(byVal);
}

Value histcounts2(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    histcounts2(x, y, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void histc(const Value &x, const Value &edges, const Value &dimVal,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::requireNumericOrLogical(x, "histc", "x", 1, argcheck::Attr::Real);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> ev = validateEdges(edges, scratch, "histc");
    const keel::usize nE = ev.size();
    const bool hasDim = !dimVal.isUnset() && !dimVal.isEmpty();
    const keel::i32 dim = hasDim
        ? argcheck::dimArg(dimVal, "histc")
        : ((x.dims().ndim() <= 2 && x.dims().rows() == 1u) ? 2 : 1);

    keel::usize outer = 1u, dimLen = 1u, inner = 1u;
    Dims outDims;
    detail::mdComputeHistcStridedShape(x, dim, nE, outer, dimLen, inner, outDims);
    Value counts = Value::forDims(outDims, ValueType::DOUBLE, mr);

    Value binOut;
    keel::MutArrayRef<keel::f64> binRef{};
    if (outs.size() >= 2u) {
        binOut = x.isEmpty() ? Value::like(x, ValueType::DOUBLE, mr) : Value::likeUninit(x, ValueType::DOUBLE, mr);
        if (!x.isEmpty()) binRef = keel::MutArrayRef<keel::f64>(binOut.doubleDataMut(), x.numel());
    }
    if (!x.isEmpty()) {
        const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
        keel::discard(stem::stats::histc_strided(
            xv, ev, outer, dimLen, inner,
            keel::MutArrayRef<keel::f64>(counts.doubleDataMut(), counts.numel()), binRef));
    }
    outs[0] = keel::move(counts);
    if (outs.size() >= 2u) outs[1] = keel::move(binOut);
}

Value histc(const Value &x, const Value &edges, const Value &dim, keel::Allocator *mr)
{
    Value out;
    histc(x, edges, dim, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void discretize(const Value &x, const Value &edgesOrN, keel::ArrayRef<Value> opts,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::requireNumericOrLogical(x, "discretize", "X", 1, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(edgesOrN, "discretize", "edges", 2, argcheck::Attr::Real);

    static constexpr argcheck::EnumChoice<bool> kIncChoices[] = {{"left", false}, {"right", true}};
    bool incRight = false;
    argcheck::ArgParser parser(opts, "discretize", 3u);
    const Value *valsArg = parser.consumePositionalNonText();
    parser.parse(argcheck::optEnum(incRight, "IncludedEdge", kIncChoices));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    keel::Array<keel::f64> autoEdges(sa);
    keel::ArrayRef<keel::f64> ev{};
    if (edgesOrN.isScalar()) {
        const keel::f64 nb = validatePositiveIntCount(edgesOrN, 2, "discretize", "badNumBins");
        autoEdges = stem::stats::discretize_auto_edges(xv, keel::as<keel::usize>(nb), sa);
        ev = autoEdges.as_ref();
    } else {
        ev = validateEdges(edgesOrN, scratch, "discretize");
    }

    const keel::usize nBins = ev.size() - 1u;
    Value bins = x.isEmpty() ? Value::like(x, ValueType::DOUBLE, mr) : Value::likeUninit(x, ValueType::DOUBLE, mr);
    if (!x.isEmpty()) {
        keel::MutArrayRef<keel::f64> bRef(bins.doubleDataMut(), x.numel());
        keel::discard(stem::stats::discretize_1d_ex(xv, ev, incRight, bRef));
        if (valsArg) {
            argcheck::requireNumericOrLogical(*valsArg, "discretize", "values", 3, argcheck::Attr::Real);
            if (valsArg->numel() != nBins)
                throw Error("discretize: values length must match number of bins",
                            0, 0, "discretize", "", "numkit:discretize:badValues");
            keel::discard(stem::stats::discretize_values_f64(
                keel::ArrayRef<keel::f64>(bins.doubleData(), bins.numel()),
                valsArg->viewDouble(scratch), bRef));
        }
    }
    outs[0] = keel::move(bins);
    if (outs.size() >= 2u) outs[1] = Value::fromRow(ev, mr);
}

Value discretize(const Value &x, const Value &edges, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    discretize(x, edges, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value accumarray(const Value &subsIn, const Value &valsIn, keel::ArrayRef<Value> opts,
                 PluginContext *ctx, keel::Allocator *mr)
{
    if (opts.size() > 4u)
        argcheck::checkNargin(2u + opts.size(), 2u, 6u, "accumarray");
    argcheck::require(subsIn, "accumarray", "subs", 1, argcheck::kNumericLogical,
                      argcheck::Attr::Real | argcheck::Attr::Matrix2D);
    argcheck::require(valsIn, "accumarray", "val", 2, argcheck::kNumericLogical);

    const Value subs = numkit::toDoubleArray(subsIn, mr);
    const auto &sd = subs.dims();
    const keel::usize n = sd.rows();
    const keel::usize d = (sd.ndim() <= 1 || sd.cols() == 0u) ? 1u : sd.cols();
    const bool valIsScalar = valsIn.isScalar();
    if (!valIsScalar && valsIn.numel() != n)
        throw Error("accumarray: val must be a scalar or a vector matching size(subs, 1)",
                    0, 0, "accumarray", "", "numkit:accumarray:valSize");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();
    keel::Array<keel::usize> userShape(sa);
    if (opts.size() >= 1u && !opts[0].isEmpty())
        detail::mdResolveSzVec(opts[0], "accumarray", userShape, sa);

    stem::stats::AccumOp op = stem::stats::AccumOp::Sum;
    const Value *customFn = nullptr;
    if (opts.size() >= 2u && !opts[1].isEmpty()) {
        if (!tryMapBuiltinReducer(opts[1], op)) customFn = &opts[1];
    }

    keel::f64 fillVal = 0.0;
    if (opts.size() >= 3u && !opts[2].isEmpty()) {
        if (!opts[2].isScalar())
            throw Error("accumarray: fillval must be a scalar", 0, 0, "accumarray", "", "numkit:accumarray:fillType");
        fillVal = opts[2].toScalar();
    }
    bool wantSparse = false;
    if (opts.size() >= 4u && !opts[3].isEmpty())
        wantSparse = (argcheck::expectedReal(opts[3], 6, "issparse", "accumarray") != 0.0);

    const keel::MatRef<keel::f64> subsRef(keel::ArrayRef<keel::f64>(subs.doubleData(), n * d), n, d);
    keel::Array<keel::usize> shape(sa);
    const auto sErr = stem::stats::accum_resolve_shape(subsRef, userShape.as_ref(), shape);
    if (sErr != stem::stats::AccumError::Ok) detail::mdThrowAccumErr(sErr);
    if (shape.size() < d) shape.resize(d, 1u);

    if (wantSparse) {
        if (shape.size() > 2u)
            throw Error("accumarray: sparse output must be 2-D", 0, 0, "accumarray", "", "numkit:accumarray:sparse");
        const keel::usize sr = shape[0], sc = shape.size() >= 2u ? shape[1] : 1u;
        if (!customFn && (op == stem::stats::AccumOp::Sum || op == stem::stats::AccumOp::Mean) && fillVal == 0.0) {
            Value spOut = numkit::sparseAccumarray(subs, valsIn, sr, sc, fillVal, op == stem::stats::AccumOp::Mean, mr);
            if (!spOut.isUnset()) return spOut;
        }
    }

    if (customFn) {
        const Value valsD = numkit::toDoubleArray(valsIn, mr);
        return detail::mdAccumGeneralRun(subs, valsD, shape.as_ref(), fillVal, *customFn, ctx, mr);
    }

    if (valsIn.isComplex()) {
        const bool wantSingle = (valsIn.type() == ValueType::COMPLEX_SINGLE);
        Value out = detail::mdAllocAccumOutput(shape.data(), shape.size(), ValueType::COMPLEX, mr);
        if (out.numel() == 0u) return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
        const keel::c64 scalarC = valIsScalar ? valsIn.toComplexScalar() : keel::c64(0.0, 0.0);
        const keel::ArrayRef<keel::c64> cArr = valIsScalar ? keel::ArrayRef<keel::c64>{} : valsIn.viewComplex(scratch);
        const auto rErr = stem::stats::accumarray_c64(
            subsRef, cArr, valIsScalar, scalarC, shape.as_ref(), op, keel::c64(fillVal, 0.0),
            keel::MutArrayRef<keel::c64>(out.complexDataMut(), out.numel()), sa);
        if (rErr != stem::stats::AccumError::Ok) detail::mdThrowAccumErr(rErr);
        return numkit::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    Value out = detail::mdAllocAccumOutput(shape.data(), shape.size(), ValueType::DOUBLE, mr);
    if (out.numel() == 0u) return out;
    const Value valsD = numkit::toDoubleArray(valsIn, mr);
    const keel::f64 scalarV = valIsScalar ? valsD.toScalar() : 0.0;
    const keel::ArrayRef<keel::f64> vArr = valIsScalar ? keel::ArrayRef<keel::f64>{} : valsD.viewDouble(scratch);
    const auto rErr = stem::stats::accumarray_f64(
        subsRef, vArr, valIsScalar, scalarV, shape.as_ref(), op, fillVal,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel()), sa);
    if (rErr != stem::stats::AccumError::Ok) detail::mdThrowAccumErr(rErr);

    const ValueType vt = valsIn.type();
    if (vt == ValueType::SINGLE)
        return numkit::narrowDoubleToSingle(out, mr);
    if (isIntegerType(vt) && (op == stem::stats::AccumOp::Max || op == stem::stats::AccumOp::Min))
        return Value::convertSaturateRound(out, vt, mr);
    if (valsIn.isLogical() && (op == stem::stats::AccumOp::Any || op == stem::stats::AccumOp::All))
        return numkit::narrowDoubleToType(out, ValueType::LOGICAL, mr);
    return out;
}

} // namespace numkit::math
