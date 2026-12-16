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
#include <numkit/value/value_factory.hpp>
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

void validateGroupDataAndKey(const Value &a, const Value &g, keel::StringRef fn)
{
    argcheck::require(a, fn, "A", 1, argcheck::kNumericLogicalChar,
                      argcheck::Attr::Real | argcheck::Attr::Matrix2D);
    if (g.type() != ValueType::STRING && g.type() != ValueType::CELL)
        argcheck::require(g, fn, "G", 2, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    if (g.numel() != a.dims().rows())
        throw Error(keel::format("{}: groupvars must have length size(A, 1)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:shape", fn));
}

struct EncodedGroupKey {
    Value gNum;
    bool isText = false;
    ValueType textType = ValueType::DOUBLE;
    keel::Array<keel::String> uniqText;

    explicit EncodedGroupKey(keel::Allocator *alloc) : uniqText(alloc) {}
};

EncodedGroupKey encodeGroupKey(const Value &g, keel::StringRef fn, keel::Allocator *sa)
{
    EncodedGroupKey key(sa);
    if (g.type() == ValueType::STRING || g.type() == ValueType::CELL) {
        key.isText = true;
        key.textType = g.type();
        keel::Array<keel::String> elems(sa);
        detail::mdExtractTextElements(g, fn, elems, sa);
        keel::Array<keel::usize> codes(sa);
        stem::stats::group_assign_str(elems.as_ref(), codes, key.uniqText, sa);
        key.gNum = Value::matrixUninit(g.numel(), 1u, ValueType::DOUBLE, sa);
        if (!codes.empty()) {
            keel::transform(codes.as_ref(), [](keel::usize code) noexcept {
                return (code == 0u) ? keel::kNaN : keel::as<keel::f64>(code);
            }, keel::MutArrayRef<keel::f64>(key.gNum.dataMut<keel::f64>(), codes.size()));
        }
        return key;
    }
    key.gNum = g;
    return key;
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

    auto requireVecGroup = [](const Value &v, keel::i32 argIdx) {
        if (!v.isEmpty() && !v.isScalar() && !v.dims().isVector())
            throw Error(keel::format("findgroups: grouping variable {} must be a vector", argIdx),
                        0, 0, "findgroups", "", "numkit:findgroups:notVector");
    };
    requireVecGroup(g, 1);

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
                }, keel::MutArrayRef<keel::f64>(gOut.dataMut<keel::f64>(), groups.size()));
            }
            outs[0] = keel::move(gOut);
            if (outs.size() >= 2u)
                outs[1] = detail::mdPackTextArray(uniq.as_ref(), g.type(), /*asRow=*/false, /*empty0x0=*/false, mr);
            return;
        }
        argcheck::require(g, "findgroups", "A", 1, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
        const auto gv = coerce::viewDouble(g, scratch);
        keel::Array<keel::usize> groups(sa);
        keel::Array<keel::f64> uniq(sa);
        stem::stats::group_assign_f64(gv, groups, uniq, sa);
        Value gOut = Value::likeUninit(g, ValueType::DOUBLE, mr);
        if (!g.isEmpty()) {
            keel::transform(groups.as_ref(), [](keel::usize idx) noexcept {
                return (idx == 0u) ? keel::kNaN : keel::as<keel::f64>(idx);
            }, keel::MutArrayRef<keel::f64>(gOut.dataMut<keel::f64>(), groups.size()));
        }
        outs[0] = keel::move(gOut);
        if (outs.size() >= 2u) outs[1] = fromCol(uniq.as_ref(), mr);
        return;
    }

    // Multiple grouping variables: combine rows into unique tuples via unique_rows_f64
    const keel::usize nCols = 1u + opts.size();
    const keel::usize nRows = g.numel();
    keel::Array<keel::f64> mat(nRows * nCols, sa);
    keel::Array<ValueType> colTypes(nCols, ValueType::DOUBLE, sa);
    keel::Array<keel::Array<keel::String>> textUniqs(nCols, sa);

    auto encodeCol = [&](const Value &colVal, keel::usize colIdx) {
        requireVecGroup(colVal, keel::as<keel::i32>(colIdx + 1u));
        if (colVal.numel() != nRows)
            throw Error("findgroups: all grouping variables must have the same number of elements",
                        0, 0, "findgroups", "", "numkit:findgroups:shape");
        if (colVal.type() == ValueType::STRING || colVal.type() == ValueType::CELL) {
            colTypes[colIdx] = colVal.type();
            keel::Array<keel::String> elems(sa);
            detail::mdExtractTextElements(colVal, "findgroups", elems, sa);
            keel::Array<keel::usize> codes(sa);
            textUniqs[colIdx] = keel::Array<keel::String>(sa);
            stem::stats::group_assign_str(elems.as_ref(), codes, textUniqs[colIdx], sa);
            keel::transform(codes.as_ref(), [](keel::usize code) noexcept {
                return (code == 0u) ? keel::kNaN : keel::as<keel::f64>(code);
            }, keel::MutArrayRef<keel::f64>(mat.data() + colIdx * nRows, nRows));
            return;
        }
        argcheck::require(colVal, "findgroups", colIdx == 0u ? "A1" : "Ak",
                          keel::as<keel::i32>(colIdx + 1u), argcheck::kNumericLogicalChar, argcheck::Attr::Real);
        if (nRows > 0u) coerce::copyAsDouble(colVal, mat.data() + colIdx * nRows);
    };

    encodeCol(g, 0u);
    keel::Array<keel::usize> extraCols(opts.size(), sa);
    keel::iota(extraCols.begin(), extraCols.end(), keel::usize{1u});
    keel::for_each(extraCols.as_ref(), [&](keel::usize colIdx) {
        encodeCol(opts[colIdx - 1u], colIdx);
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
        }, keel::MutArrayRef<keel::f64>(gOut.dataMut<keel::f64>(), groups.size()));
    }
    outs[0] = keel::move(gOut);
    const keel::usize maxOutCols = keel::min(nCols, outs.size() > 1u ? (outs.size() - 1u) : 0u);
    keel::Array<keel::usize> outColIds(maxOutCols, sa);
    keel::iota(outColIds.begin(), outColIds.end(), keel::usize{0u});
    keel::Array<keel::usize> uniqIds(nUnique, sa);
    keel::iota(uniqIds.begin(), uniqIds.end(), keel::usize{0u});
    keel::for_each(outColIds.as_ref(), [&](keel::usize k) {
        if (colTypes[k] == ValueType::STRING || colTypes[k] == ValueType::CELL) {
            keel::Array<keel::String> vals(nUnique, sa);
            keel::for_each(uniqIds.as_ref(), [&](keel::usize u) {
                const keel::usize code1 = keel::as<keel::usize>(uniqColmajor[k * nUnique + u]);
                vals[u] = (code1 >= 1u && code1 <= textUniqs[k].size())
                    ? keel::String::from(textUniqs[k][code1 - 1u].as_ref(), sa)
                    : keel::String(sa);
            });
            outs[k + 1u] = detail::mdPackTextArray(vals.as_ref(), colTypes[k], false, false, mr);
        } else {
            Value col = Value::matrixUninit(nUnique, 1u, ValueType::DOUBLE, mr);
            if (nUnique > 0u)
                keel::copy_n(uniqColmajor.data() + k * nUnique, nUnique, col.dataMut<keel::f64>());
            outs[k + 1u] = keel::move(col);
        }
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
    bool includeEmpty = false;
    if (!opts.empty()) {
        argcheck::ArgParser(opts, "groupcounts", 2u)
            .parse(argcheck::optBool(includeEmpty, "IncludeEmptyGroups"));
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();

    if (g.type() == ValueType::LOGICAL && includeEmpty
        && (g.dims().isVector() || g.isScalar() || g.isEmpty())) {
        const keel::usize nTotal = g.numel();
        const keel::usize nTrue = (nTotal > 0u)
            ? keel::count_if(keel::ArrayRef<keel::u8>(g.logicalSpan().data(), nTotal),
                             [](keel::u8 b) noexcept { return b != 0u; })
            : 0u;
        const keel::usize nFalse = nTotal - nTrue;
        Value cOut = Value::matrix(2u, 1u, ValueType::DOUBLE, mr);
        cOut.dataMut<keel::f64>()[0] = keel::as<keel::f64>(nFalse);
        cOut.dataMut<keel::f64>()[1] = keel::as<keel::f64>(nTrue);
        outs[0] = keel::move(cOut);
        if (outs.size() >= 2u) {
            Value grOut = Value::matrix(2u, 1u, ValueType::LOGICAL, mr);
            grOut.logicalSpanMut().data()[0] = 0u;
            grOut.logicalSpanMut().data()[1] = 1u;
            outs[1] = keel::move(grOut);
        }
        if (outs.size() >= 3u) {
            Value pOut = Value::matrix(2u, 1u, ValueType::DOUBLE, mr);
            const keel::f64 scale = (nTotal > 0u) ? (100.0 / keel::as<keel::f64>(nTotal)) : 0.0;
            pOut.dataMut<keel::f64>()[0] = keel::as<keel::f64>(nFalse) * scale;
            pOut.dataMut<keel::f64>()[1] = keel::as<keel::f64>(nTrue) * scale;
            outs[2] = keel::move(pOut);
        }
        return;
    }

    if (g.type() == ValueType::STRING || g.type() == ValueType::CELL) {
        keel::Array<keel::String> elems(sa);
        detail::mdExtractTextElements(g, "groupcounts", elems, sa);
        const auto res = stem::stats::groupcounts_str(elems.as_ref(), sa);
        outs[0] = fromCol(res.counts.as_ref(), mr);
        if (outs.size() >= 2u)
            outs[1] = detail::mdPackTextArray(res.groups.as_ref(), g.type(), /*asRow=*/false, /*empty0x0=*/false, mr);
        if (outs.size() >= 3u) outs[2] = fromCol(res.percents.as_ref(), mr);
        return;
    }

    argcheck::require(g, "groupcounts", "G", 1, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    const keel::usize nRows = g.dims().rows();
    const keel::usize nCols = (g.dims().ndim() >= 2) ? g.dims().cols() : 1u;
    if (!g.dims().isVector() && !g.isScalar() && nCols > 1u) {
        if (nRows == 0u) {
            outs[0] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
            if (outs.size() >= 2u) outs[1] = Value::matrix(0u, nCols, ValueType::DOUBLE, mr);
            if (outs.size() >= 3u) outs[2] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
            return;
        }
        keel::Array<keel::usize> groups(sa);
        keel::Array<keel::f64> uniqColmajor(sa);
        keel::usize nUnique = 0u;
        const auto gv = coerce::viewDouble(g, scratch);
        stem::stats::group_assign_multi_f64(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(gv.data(), nRows * nCols), nRows, nCols),
            groups, uniqColmajor, nUnique, sa);
        keel::Array<keel::f64> codes(groups.size(), sa);
        keel::transform(groups.as_ref(), [](keel::usize idx) noexcept {
            return (idx == 0u) ? keel::kNaN : keel::as<keel::f64>(idx);
        }, codes.as_mut_ref());
        const auto res = stem::stats::groupcounts_f64(codes.as_ref(), sa);
        outs[0] = fromCol(res.counts.as_ref(), mr);
        if (outs.size() >= 2u) {
            Value grOut = Value::matrixUninit(nUnique, nCols, ValueType::DOUBLE, mr);
            if (!uniqColmajor.empty())
                keel::copy_n(uniqColmajor.data(), uniqColmajor.size(), grOut.dataMut<keel::f64>());
            outs[1] = keel::move(grOut);
        }
        if (outs.size() >= 3u) outs[2] = fromCol(res.percents.as_ref(), mr);
        return;
    }

    const auto res = stem::stats::groupcounts_f64(coerce::viewDouble(g, scratch), sa);
    outs[0] = fromCol(res.counts.as_ref(), mr);
    if (outs.size() >= 2u) outs[1] = fromCol(res.groups.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = fromCol(res.percents.as_ref(), mr);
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

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();
    EncodedGroupKey key = encodeGroupKey(g, "groupsummary", sa);

    if (method.isFuncHandle()) {
        detail::mdGroupsummaryHandleRun(a, key.gNum, method, ctx, outs, mr);
    } else {
        if (!method.isText())
            throw Error("groupsummary: method must be a string or function handle",
                        0, 0, "groupsummary", "", "numkit:groupsummary:badMethod");
        const auto op = parseSummaryMethod(method.asStringRef());
        const keel::usize nRows = a.dims().rows();
        const keel::usize nCols = (a.dims().ndim() >= 2) ? a.dims().cols() : 1u;
        const auto res = stem::stats::groupsummary_f64(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(coerce::viewDouble(a, scratch).data(), nRows * nCols), nRows, nCols),
            coerce::viewDouble(key.gNum, scratch), op, sa);
        const auto &gs = *res;

        Value bOut = Value::matrixUninit(gs.n_groups, nCols, ValueType::DOUBLE, mr);
        if (!gs.values.empty())
            keel::copy_n(gs.values.data(), gs.values.size(), bOut.dataMut<keel::f64>());
        outs[0] = keel::move(bOut);
        if (outs.size() >= 2u) outs[1] = fromCol(gs.groups.as_ref(), mr);
        if (outs.size() >= 3u) outs[2] = fromCol(gs.counts.as_ref(), mr);
    }
    if (outs.size() >= 2u && key.isText) {
        if (outs[0].dims().rows() > key.uniqText.size())
            key.uniqText.push_back(keel::String(sa));
        outs[1] = detail::mdPackTextArray(key.uniqText.as_ref(), key.textType, false, false, mr);
    }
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
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    EncodedGroupKey key = encodeGroupKey(g, "grouptransform", scratch.allocator());

    if (method.isFuncHandle()) {
        detail::mdGrouptransformHandleRun(a, key.gNum, method, ctx, outs[0], mr);
    } else {
        if (!method.isText())
            throw Error("grouptransform: method must be a string or function handle",
                        0, 0, "grouptransform", "", "numkit:grouptransform:method");
        const auto op = parseTransformMethod(method.asStringRef());
        Value bOut = Value::matrixUninit(nRows, nCols, ValueType::DOUBLE, mr);
        keel::discard(stem::stats::grouptransform_f64(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(coerce::viewDouble(a, scratch).data(), nRows * nCols), nRows, nCols),
            coerce::viewDouble(key.gNum, scratch), op,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(bOut.dataMut<keel::f64>(), nRows * nCols), nRows, nCols),
            scratch.allocator()));
        outs[0] = keel::move(bOut);
    }

    if (outs.size() >= 2u) {
        if (key.isText) {
            outs[1] = g;
        } else {
            Value bg = Value::matrixUninit(nRows, 1u, ValueType::DOUBLE, mr);
            if (nRows > 0u) coerce::copyAsDouble(g, bg.dataMut<keel::f64>());
            outs[1] = keel::move(bg);
        }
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
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();
    EncodedGroupKey key = encodeGroupKey(g, "groupfilter", sa);
    detail::mdGroupfilterRun(a, key.gNum, method, ctx, outs, mr);
    if (key.isText && outs.size() >= 2u) {
        const keel::usize kRows = outs[1].numel();
        keel::Array<keel::String> strs(kRows, sa);
        if (kRows > 0u) {
            keel::transform(keel::ArrayRef<keel::f64>(outs[1].data<keel::f64>(), kRows),
                            [&](keel::f64 codeVal) {
                                const keel::usize idx = keel::is_nan(codeVal) ? 0u : keel::as<keel::usize>(codeVal);
                                return (idx >= 1u && idx <= key.uniqText.size())
                                    ? key.uniqText[idx - 1u].clone(sa)
                                    : keel::String(sa);
                            }, strs.as_mut_ref());
        }
        outs[1] = detail::mdPackTextArray(strs.as_ref(), key.textType, false, false, mr);
    }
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
        keel::fill_n(out.dataMut<keel::f64>(), cols, keel::kNaN);
        return out;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);
    stem::stats::vec2ind_f64(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(xv.data(), rows * cols), rows, cols),
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), cols));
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
                keel::MatRef<keel::c64>(coerce::viewComplex(w, scratch), r, q),
                keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(z.dataMut<keel::c64>(), q * q), q, q));
            return numkit::coerce::narrowDoubleToSingleIf(z, wantSingle, mr);
        }
        Value z = Value::matrixUninit(q, q, ValueType::DOUBLE, mr);
        stem::stats::nn_dist_self_f64(
            keel::MatRef<keel::f64>(coerce::viewDouble(w, scratch), r, q),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(z.dataMut<keel::f64>(), q * q), q, q));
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
            keel::MatRef<keel::c64>(coerce::viewComplex(w, scratch), s, r),
            keel::MatRef<keel::c64>(coerce::viewComplex(p, scratch), r, q),
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(z.dataMut<keel::c64>(), s * q), s, q));
        return z;
    }
    Value z = Value::matrixUninit(s, q, ValueType::DOUBLE, mr);
    stem::stats::nn_dist_cross_f64(
        keel::MatRef<keel::f64>(coerce::viewDouble(w, scratch), s, r),
        keel::MatRef<keel::f64>(coerce::viewDouble(p, scratch), r, q),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(z.dataMut<keel::f64>(), s * q), s, q));
    return z;
}

} // namespace numkit::math
