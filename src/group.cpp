// modules/math/src/group.cpp
//
// Group operations and neural/distance helpers:
// findgroups, splitapply, groupcounts, groupsummary, grouptransform,
// groupfilter, vec2ind, dist.

#include "math_data_internal.hpp"
#include <numkit/math.hpp>

#include <keel/algo.h>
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
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <stem/stats.h>

namespace numkit::math {
namespace {

stem::stats::GroupSummaryOp parseSummaryMethod(keel::StringRef method)
{
    if (method.equals_ignore_ascii_case("sum"))       return stem::stats::GroupSummaryOp::Sum;
    if (method.equals_ignore_ascii_case("mean"))      return stem::stats::GroupSummaryOp::Mean;
    if (method.equals_ignore_ascii_case("median"))    return stem::stats::GroupSummaryOp::Median;
    if (method.equals_ignore_ascii_case("max"))       return stem::stats::GroupSummaryOp::Max;
    if (method.equals_ignore_ascii_case("min"))       return stem::stats::GroupSummaryOp::Min;
    if (method.equals_ignore_ascii_case("std"))       return stem::stats::GroupSummaryOp::Std;
    if (method.equals_ignore_ascii_case("var"))       return stem::stats::GroupSummaryOp::Var;
    if (method.equals_ignore_ascii_case("numunique")) return stem::stats::GroupSummaryOp::NumUnique;
    if (method.equals_ignore_ascii_case("nnz"))       return stem::stats::GroupSummaryOp::Nnz;
    if (method.equals_ignore_ascii_case("mode"))      return stem::stats::GroupSummaryOp::Mode;
    if (method.equals_ignore_ascii_case("all"))       return stem::stats::GroupSummaryOp::All;
    if (method.equals_ignore_ascii_case("any"))       return stem::stats::GroupSummaryOp::Any;
    throw Error(keel::format("groupsummary: method '{}' not supported", method),
                0, 0, "groupsummary", "", "numkit:groupsummary:badMethod");
}

stem::stats::GroupTransformOp parseTransformMethod(keel::StringRef method)
{
    if (method.equals_ignore_ascii_case("zscore"))     return stem::stats::GroupTransformOp::ZScore;
    if (method.equals_ignore_ascii_case("norm"))       return stem::stats::GroupTransformOp::Norm;
    if (method.equals_ignore_ascii_case("meancenter")) return stem::stats::GroupTransformOp::MeanCenter;
    if (method.equals_ignore_ascii_case("rescale"))    return stem::stats::GroupTransformOp::Rescale;
    if (method.equals_ignore_ascii_case("meanfill"))   return stem::stats::GroupTransformOp::MeanFill;
    if (method.equals_ignore_ascii_case("linearfill")) return stem::stats::GroupTransformOp::LinearFill;
    throw Error("grouptransform: method must be 'zscore', 'norm', "
                "'meancenter', 'rescale', 'meanfill', or 'linearfill'",
                0, 0, "grouptransform", "", "numkit:grouptransform:badMethod");
}

void validateGroupDataAndKey(const Value &a, const Value &g, const char *fn)
{
    argcheck::require(a, fn, "A", 1, argcheck::kNumericLogicalChar,
                      argcheck::Attr::Real | argcheck::Attr::Matrix2D);
    argcheck::require(g, fn, "G", 2, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    if (g.numel() != a.dims().rows())
        throw Error(keel::format("{}: groupvars must have length size(A, 1)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:shape", fn));
}

} // namespace

void findgroups(const Value &g, keel::ArrayRef<Value> opts,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (outs.size() > 2u + opts.size())
        argcheck::checkNargout(outs.size(), 2u + opts.size(), "findgroups");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();

    if (opts.empty()) {
        if (g.type() == ValueType::STRING || g.type() == ValueType::CELL) {
            keel::Array<keel::String> elems(sa);
            detail::mdExtractTextElements(g, "findgroups", elems, sa);
            keel::Array<keel::usize> groups(sa);
            keel::Array<keel::String> uniq(sa);
            stem::stats::group_assign_str(elems.as_ref(), groups, uniq, sa);
            Value gOut = Value::likeUninit(g, ValueType::DOUBLE, mr);
            if (!g.isEmpty()) {
                keel::transform(groups.as_ref(), [](keel::usize idx) noexcept {
                    return (idx == 0u) ? keel::kNaN : keel::as<keel::f64>(idx);
                }, keel::MutArrayRef<keel::f64>(gOut.doubleDataMut(), groups.size()));
            }
            outs[0] = keel::move(gOut);
            if (outs.size() >= 2u)
                outs[1] = detail::mdPackTextArray(uniq.as_ref(), g.type(), /*asRow=*/false, /*empty0x0=*/false, mr);
            return;
        }
        argcheck::require(g, "findgroups", "A", 1, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
        const auto gv = g.viewDouble(scratch);
        keel::Array<keel::usize> groups(sa);
        keel::Array<keel::f64> uniq(sa);
        stem::stats::group_assign_f64(gv, groups, uniq, sa);
        Value gOut = Value::likeUninit(g, ValueType::DOUBLE, mr);
        if (!g.isEmpty()) {
            keel::transform(groups.as_ref(), [](keel::usize idx) noexcept {
                return (idx == 0u) ? keel::kNaN : keel::as<keel::f64>(idx);
            }, keel::MutArrayRef<keel::f64>(gOut.doubleDataMut(), groups.size()));
        }
        outs[0] = keel::move(gOut);
        if (outs.size() >= 2u) outs[1] = Value::fromCol(uniq.as_ref(), mr);
        return;
    }

    // Multiple grouping variables: combine rows into unique tuples via unique_rows_f64
    const keel::usize nCols = 1u + opts.size();
    const keel::usize nRows = g.numel();
    argcheck::require(g, "findgroups", "A1", 1, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    keel::Array<keel::f64> mat(nRows * nCols, sa);
    if (nRows > 0u) g.copyAsDouble(mat.data());
    keel::usize colIdx = 1u;
    keel::for_each(opts, [&](const Value &ak) {
        argcheck::require(ak, "findgroups", "Ak", keel::as<keel::i32>(colIdx + 1u),
                          argcheck::kNumericLogicalChar, argcheck::Attr::Real);
        if (ak.numel() != nRows)
            throw Error("findgroups: all grouping variables must have the same number of elements",
                        0, 0, "findgroups", "", "numkit:findgroups:shape");
        if (nRows > 0u) ak.copyAsDouble(mat.data() + colIdx * nRows);
        ++colIdx;
    });

    keel::Array<keel::usize> groups(sa);
    keel::Array<keel::f64> uniqColmajor(sa);
    keel::usize nUnique = 0u;
    stem::stats::group_assign_multi_f64(
        keel::MatRef<keel::f64>(mat.as_ref(), nRows, nCols), groups, uniqColmajor, nUnique, sa);
    Value gOut = Value::likeUninit(g, ValueType::DOUBLE, mr);
    if (nRows > 0u) {
        keel::transform(groups.as_ref(), [](keel::usize idx) noexcept {
            return (idx == 0u) ? keel::kNaN : keel::as<keel::f64>(idx);
        }, keel::MutArrayRef<keel::f64>(gOut.doubleDataMut(), groups.size()));
    }
    outs[0] = keel::move(gOut);
    keel::Array<keel::usize> outSlots(outs.size() > 1u ? (outs.size() - 1u) : 0u, sa);
    keel::iota(outSlots.as_mut_ref(), keel::usize{0u});
    keel::for_each(outSlots, [&](keel::usize k) {
        Value col = Value::matrixUninit(nUnique, 1u, ValueType::DOUBLE, mr);
        if (nUnique > 0u)
            keel::copy_n(uniqColmajor.data() + k * nUnique, nUnique, col.doubleDataMut());
        outs[k + 1u] = keel::move(col);
    });
}

Value findgroups(const Value &g, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    findgroups(g, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void splitapply(const Value &fun, keel::ArrayRef<Value> opts,
                PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    detail::mdSplitapplyRun(fun, opts, ctx, outs, mr);
}

Value splitapply(const Value &fun, keel::ArrayRef<Value> opts,
                 PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    splitapply(fun, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void groupcounts(const Value &g, keel::ArrayRef<Value> opts,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (!opts.empty())
        argcheck::checkNargin(1u + opts.size(), 1u, 1u, "groupcounts");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();

    if (g.type() == ValueType::STRING || g.type() == ValueType::CELL) {
        keel::Array<keel::String> elems(sa);
        detail::mdExtractTextElements(g, "groupcounts", elems, sa);
        const auto res = stem::stats::groupcounts_str(elems.as_ref(), sa);
        outs[0] = Value::fromCol(res.counts.as_ref(), mr);
        if (outs.size() >= 2u)
            outs[1] = detail::mdPackTextArray(res.groups.as_ref(), g.type(), /*asRow=*/false, /*empty0x0=*/false, mr);
        if (outs.size() >= 3u) outs[2] = Value::fromCol(res.percents.as_ref(), mr);
        return;
    }

    argcheck::require(g, "groupcounts", "G", 1, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    const auto res = stem::stats::groupcounts_f64(g.viewDouble(scratch), sa);
    outs[0] = Value::fromCol(res.counts.as_ref(), mr);
    if (outs.size() >= 2u) outs[1] = Value::fromCol(res.groups.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = Value::fromCol(res.percents.as_ref(), mr);
}

Value groupcounts(const Value &g, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    groupcounts(g, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void groupsummary(const Value &a, const Value &g, const Value &method,
                  keel::ArrayRef<Value> opts, PluginContext *ctx,
                  keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (!opts.empty())
        argcheck::checkNargin(3u + opts.size(), 3u, 3u, "groupsummary");
    validateGroupDataAndKey(a, g, "groupsummary");

    if (method.isFuncHandle()) {
        detail::mdGroupsummaryHandleRun(a, g, method, ctx, outs, mr);
        return;
    }
    if (!method.isText())
        throw Error("groupsummary: method must be a string or function handle",
                    0, 0, "groupsummary", "", "numkit:groupsummary:badMethod");

    const auto op = parseSummaryMethod(method.asStringRef());
    const keel::usize nRows = a.dims().rows();
    const keel::usize nCols = (a.dims().ndim() >= 2) ? a.dims().cols() : 1u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::stats::groupsummary_f64(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(a.viewDouble(scratch).data(), nRows * nCols), nRows, nCols),
        g.viewDouble(scratch), op, scratch.allocator());
    const auto &gs = *res;

    Value bOut = Value::matrixUninit(gs.n_groups, nCols, ValueType::DOUBLE, mr);
    if (!gs.values.empty())
        keel::copy_n(gs.values.data(), gs.values.size(), bOut.doubleDataMut());
    outs[0] = keel::move(bOut);
    if (outs.size() >= 2u) outs[1] = Value::fromCol(gs.groups.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = Value::fromCol(gs.counts.as_ref(), mr);
}

Value groupsummary(const Value &a, const Value &g, const Value &method,
                   keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    groupsummary(a, g, method, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void grouptransform(const Value &a, const Value &g, const Value &method,
                    keel::ArrayRef<Value> opts, PluginContext *ctx,
                    keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (!opts.empty())
        argcheck::checkNargin(3u + opts.size(), 3u, 3u, "grouptransform");
    validateGroupDataAndKey(a, g, "grouptransform");

    const keel::usize nRows = a.dims().rows();
    const keel::usize nCols = (a.dims().ndim() >= 2) ? a.dims().cols() : 1u;

    if (method.isFuncHandle()) {
        detail::mdGrouptransformHandleRun(a, g, method, ctx, outs[0], mr);
    } else {
        if (!method.isText())
            throw Error("grouptransform: method must be a string or function handle",
                        0, 0, "grouptransform", "", "numkit:grouptransform:method");
        const auto op = parseTransformMethod(method.asStringRef());
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value bOut = Value::matrixUninit(nRows, nCols, ValueType::DOUBLE, mr);
        keel::discard(stem::stats::grouptransform_f64(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(a.viewDouble(scratch).data(), nRows * nCols), nRows, nCols),
            g.viewDouble(scratch), op,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(bOut.doubleDataMut(), nRows * nCols), nRows, nCols),
            scratch.allocator()));
        outs[0] = keel::move(bOut);
    }

    if (outs.size() >= 2u) {
        Value bg = Value::matrixUninit(nRows, 1u, ValueType::DOUBLE, mr);
        if (nRows > 0u) g.copyAsDouble(bg.doubleDataMut());
        outs[1] = keel::move(bg);
    }
}

Value grouptransform(const Value &a, const Value &g, const Value &method,
                     keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    grouptransform(a, g, method, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void groupfilter(const Value &a, const Value &g, const Value &method,
                 keel::ArrayRef<Value> opts, PluginContext *ctx,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (!opts.empty())
        argcheck::checkNargin(3u + opts.size(), 3u, 3u, "groupfilter");
    validateGroupDataAndKey(a, g, "groupfilter");
    if (!method.isFuncHandle())
        throw Error("groupfilter: predicate must be a function handle",
                    0, 0, "groupfilter", "", "numkit:groupfilter:method");
    detail::mdGroupfilterRun(a, g, method, ctx, outs, mr);
}

Value groupfilter(const Value &a, const Value &g, const Value &method,
                  keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    groupfilter(a, g, method, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value vec2ind(const Value &x, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(x, "vec2ind", "x", 1, argcheck::Attr::Real | argcheck::Attr::Matrix2D);
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    Value out = Value::matrixUninit(1u, cols, ValueType::DOUBLE, mr);
    if (cols == 0u) return out;
    if (rows == 0u) {
        keel::fill_n(out.doubleDataMut(), cols, keel::kNaN);
        return out;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    stem::stats::vec2ind_f64(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(xv.data(), rows * cols), rows, cols),
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), cols));
    return out;
}

Value dist(const Value &w, const Value &p, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(w, "dist", "W", 1, argcheck::Attr::Matrix2D);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (p.isUnset()) {
        const keel::usize r = w.dims().rows(), q = w.dims().cols();
        if (w.isComplex()) {
            const bool wantSingle = (w.type() == ValueType::COMPLEX_SINGLE);
            Value z = Value::matrixUninit(q, q, ValueType::COMPLEX, mr);
            stem::stats::nn_dist_self_c64(
                keel::MatRef<keel::c64>(w.viewComplex(scratch), r, q),
                keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(z.complexDataMut(), q * q), q, q));
            return numkit::narrowDoubleToSingleIf(z, wantSingle, mr);
        }
        Value z = Value::matrixUninit(q, q, ValueType::DOUBLE, mr);
        stem::stats::nn_dist_self_f64(
            keel::MatRef<keel::f64>(w.viewDouble(scratch), r, q),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(z.doubleDataMut(), q * q), q, q));
        return z;
    }

    argcheck::requireNumericOrLogical(p, "dist", "P", 2, argcheck::Attr::Matrix2D);
    const keel::usize s = w.dims().rows(), r = w.dims().cols(), q = p.dims().cols();
    if (p.dims().rows() != r)
        throw Error("dist: inner matrix dimensions must agree (size(W, 2) must equal size(P, 1))",
                    0, 0, "dist", "", "numkit:dist:dimMismatch");

    if (w.isComplex() || p.isComplex()) {
        Value z = Value::matrixUninit(s, q, ValueType::COMPLEX, mr);
        stem::stats::nn_dist_cross_c64(
            keel::MatRef<keel::c64>(w.viewComplex(scratch), s, r),
            keel::MatRef<keel::c64>(p.viewComplex(scratch), r, q),
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(z.complexDataMut(), s * q), s, q));
        return z;
    }
    Value z = Value::matrixUninit(s, q, ValueType::DOUBLE, mr);
    stem::stats::nn_dist_cross_f64(
        keel::MatRef<keel::f64>(w.viewDouble(scratch), s, r),
        keel::MatRef<keel::f64>(p.viewDouble(scratch), r, q),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(z.doubleDataMut(), s * q), s, q));
    return z;
}

} // namespace numkit::math
