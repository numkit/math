// modules/math/src/sets.cpp
//
// Set operations: unique, ismember, setUnion, intersect, setdiff, setxor,
// allunique, numunique, ismembertol, uniquetol.

#include "math_data_internal.hpp"
#include "sets_internal.hpp"
#include <numkit/math.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <stem/stats.h>

namespace numkit::math {
namespace {

bool binarySetAsColumn(const Value &a, const Value &b, stem::stats::BinarySetOp op) noexcept
{
    if (op == stem::stats::BinarySetOp::Diff) return !detail::mdIsRowVec(a);
    if (a.isEmpty() && b.isEmpty()) return false;
    return (!a.isEmpty() && !detail::mdIsRowVec(a)) || (!b.isEmpty() && !detail::mdIsRowVec(b));
}

void uniqueTextImpl(const Value &x, bool stable, bool last,
                    keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool isRow = detail::mdIsRowVec(x) && x.dims().cols() > 1u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();
    keel::Array<keel::String> elems(sa);
    detail::mdExtractTextElements(x, "unique", elems, sa);
    const auto uniq = stem::stats::unique_indexed_str(elems.as_ref(), stable, last, sa);
    outs[0] = detail::mdPackTextArray(uniq.values.as_ref(), x.type(), isRow, x.isEmpty(), mr);
    if (outs.size() >= 2u) outs[1] = fromCol(uniq.ia_1based.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = fromCol(uniq.ic_1based.as_ref(), mr);
}

void uniqueRowsImpl(const Value &xIn, bool stable, bool last,
                    keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::mdValidateRowsOp(xIn, "unique", "A", 1);
    const ValueType origType = xIn.type();
    const Value x = numkit::coerce::widenToFloat64(xIn, mr);
    const keel::usize rows = x.dims().rows(), cols = x.dims().cols();
    if (rows == 0u) {
        outs[0] = numkit::coerce::narrowDoubleToType(Value::matrix(0u, cols, ValueType::DOUBLE, mr), origType, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::stats::unique_rows_f64(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(x.data<keel::f64>(), rows * cols), rows, cols),
        stable, last, outs.size() > 1u, scratch.allocator());
    outs[0] = numkit::coerce::narrowDoubleToType(
        detail::mdPackRowsMatrix(res.rows_colmajor.as_ref(), res.out_rows, res.cols, mr), origType, mr);
    if (outs.size() >= 2u) outs[1] = fromCol(res.ia_1based.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = fromCol(res.ic_1based.as_ref(), mr);
}

void setOpRowsImpl(const Value &aIn, const Value &bIn,
                   stem::stats::BinarySetOp op, keel::StringRef fn,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::mdValidateRowsOp(aIn, fn, "A", 1);
    detail::mdValidateRowsOp(bIn, fn, "B", 2);
    const ValueType outType = numkit::coerce::preservedSetOpType(aIn.type(), bIn.type());
    const Value a = numkit::coerce::widenToFloat64(aIn, mr), b = numkit::coerce::widenToFloat64(bIn, mr);
    const keel::usize ar = a.dims().rows(), ac = a.dims().cols();
    const keel::usize br = b.dims().rows(), bc = b.dims().cols();
    if (ar > 0u && br > 0u && ac != bc)
        throw Error(keel::format("{}: 'rows' inputs must have the same number of columns", fn),
                    0, 0, fn, "", keel::format("numkit:{}:rowsCols", fn));

    const keel::usize cols = (ar > 0u) ? ac : bc;
    const bool emptyRes = (op == stem::stats::BinarySetOp::Intersect || op == stem::stats::BinarySetOp::Diff)
        ? (ar == 0u) : (ar + br == 0u);
    if (emptyRes) {
        outs[0] = numkit::coerce::narrowDoubleToType(Value::matrix(0u, cols, ValueType::DOUBLE, mr), outType, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        if (outs.size() >= 3u && op != stem::stats::BinarySetOp::Diff) outs[2] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::stats::set_op_rows_f64(
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>((ar > 0u) ? a.data<keel::f64>() : nullptr, ar * ac), ar, ac),
        keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>((br > 0u) ? b.data<keel::f64>() : nullptr, br * bc), br, bc),
        op, outs.size() >= 2u, scratch.allocator());
    outs[0] = numkit::coerce::narrowDoubleToType(
        detail::mdPackRowsMatrix(res.rows_colmajor.as_ref(), res.out_rows, res.cols, mr), outType, mr);
    if (outs.size() >= 2u) outs[1] = fromCol(res.ia_1based.as_ref(), mr);
    if (outs.size() >= 3u && op != stem::stats::BinarySetOp::Diff) outs[2] = fromCol(res.ib_1based.as_ref(), mr);
}

void setOpTextImpl(const Value &a, const Value &b, stem::stats::BinarySetOp op,
                   bool stable, keel::StringRef fn, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const ValueType outType = (a.type() == ValueType::STRING || b.type() == ValueType::STRING)
        ? ValueType::STRING : ValueType::CELL;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();
    keel::Array<keel::String> va(sa), vb(sa);
    detail::mdExtractTextPair(a, b, fn, va, vb, sa);
    const auto res = stem::stats::set_op_str(va.as_ref(), vb.as_ref(), op, stable, sa);
    outs[0] = detail::mdPackTextArray(res.as_ref(), outType, !binarySetAsColumn(a, b, op), res.empty(), mr);
    if (outs.size() >= 2u) {
        const auto idx = stem::stats::set_op_indices_str(op, va.as_ref(), vb.as_ref(), res.as_ref(), outs.size() >= 3u, sa);
        outs[1] = fromCol(idx.ia_1based.as_ref(), mr);
        if (outs.size() >= 3u && op != stem::stats::BinarySetOp::Diff) outs[2] = fromCol(idx.ib_1based.as_ref(), mr);
    }
}

void setOpBinaryImpl(const Value &aIn, const Value &bIn, keel::ArrayRef<Value> opts,
                     stem::stats::BinarySetOp op, keel::StringRef fn,
                     keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (opts.size() > 2u) argcheck::checkNargin(2u + opts.size(), 2u, 4u, fn);

    bool useRows = false, stable = false, last = false;
    detail::mdParseSetFlags(opts, fn, true, false, useRows, stable, last);
    if (useRows) { setOpRowsImpl(aIn, bIn, op, fn, outs, mr); return; }
    if (detail::mdIsTextContainer(aIn) || detail::mdIsTextContainer(bIn)) {
        setOpTextImpl(aIn, bIn, op, stable, fn, outs, mr);
        return;
    }
    argcheck::require(aIn, fn, "A", 1, argcheck::kNumericLogicalChar);
    argcheck::require(bIn, fn, "B", 2, argcheck::kNumericLogicalChar);

    const ValueType outType = numkit::coerce::preservedSetOpType(aIn.type(), bIn.type());
    const Value a = numkit::coerce::widenToFloat64(aIn, mr), b = numkit::coerce::widenToFloat64(bIn, mr);
    const bool asCol = binarySetAsColumn(aIn, bIn, op);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (a.isComplex() || b.isComplex()) {
        const auto av = coerce::viewComplex(a, scratch), bv = coerce::viewComplex(b, scratch);
        const auto out = stem::stats::set_op_c64(av, bv, op, stable, scratch.allocator());
        Value res = out.empty()
            ? detail::mdEmptyBinarySetVec(aIn, bIn, op, asCol, ValueType::DOUBLE, mr)
            : orientVector(fromRow(out.as_ref(), mr), asCol, mr);
        outs[0] = detail::mdNarrowSetOp(keel::move(res), outType, mr);
        if (outs.size() >= 2u) {
            const auto idx = stem::stats::set_op_indices_c64(op, av, bv, out.as_ref(), outs.size() >= 3u, scratch.allocator());
            outs[1] = fromCol(idx.ia_1based.as_ref(), mr);
            if (outs.size() >= 3u && op != stem::stats::BinarySetOp::Diff) outs[2] = fromCol(idx.ib_1based.as_ref(), mr);
        }
        return;
    }

    const auto av = coerce::viewDouble(a, scratch), bv = coerce::viewDouble(b, scratch);
    const auto out = stem::stats::set_op_f64(av, bv, op, stable, scratch.allocator());
    Value res = out.empty()
        ? detail::mdEmptyBinarySetVec(aIn, bIn, op, asCol, ValueType::DOUBLE, mr)
        : orientVector(fromRow(out.as_ref(), mr), asCol, mr);
    if (outs.size() >= 2u) {
        const auto idx = stem::stats::set_op_indices_f64(op, av, bv, out.as_ref(), outs.size() >= 3u, scratch.allocator());
        outs[1] = fromCol(idx.ia_1based.as_ref(), mr);
        if (outs.size() >= 3u && op != stem::stats::BinarySetOp::Diff) outs[2] = fromCol(idx.ib_1based.as_ref(), mr);
    }
    outs[0] = numkit::coerce::narrowDoubleToType(keel::move(res), outType, mr);
}

} // namespace

void unique(const Value &xIn, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (opts.size() > 3u) argcheck::checkNargin(1u + opts.size(), 1u, 4u, "unique");

    bool useRows = false, stable = false, last = false;
    detail::mdParseSetFlags(opts, "unique", true, true, useRows, stable, last);
    if (useRows) { uniqueRowsImpl(xIn, stable, last, outs, mr); return; }
    if (detail::mdIsTextContainer(xIn)) { uniqueTextImpl(xIn, stable, last, outs, mr); return; }

    argcheck::require(xIn, "unique", "A", 1, argcheck::kNumericLogicalChar);
    const ValueType origType = xIn.type();
    const bool asCol = !detail::mdIsRowVec(xIn);
    if (xIn.isEmpty()) {
        outs[0] = detail::mdEmptySetVec(xIn, origType, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        return;
    }

    if (origType == ValueType::DOUBLE && !xIn.isComplex() && !xIn.isSparse() &&
        outs.size() == 1u && !(stable && last)) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto out = stem::stats::unique_f64(
            keel::ArrayRef<keel::f64>(xIn.data<keel::f64>(), xIn.numel()), stable, scratch.allocator());
        outs[0] = orientVector(fromRow(out.as_ref(), mr), asCol, mr);
        return;
    }

    const Value x = numkit::coerce::widenToFloat64(xIn, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isComplex()) {
        const auto res = stem::stats::unique_indexed_c64(
            keel::ArrayRef<keel::c64>(x.data<keel::c64>(), x.numel()), stable, last, scratch.allocator());
        outs[0] = detail::mdNarrowSetOp(orientVector(fromRow(res.values.as_ref(), mr), asCol, mr),
                                        origType, mr);
        if (outs.size() >= 2u) outs[1] = fromCol(res.ia_1based.as_ref(), mr);
        if (outs.size() >= 3u) outs[2] = fromCol(res.ic_1based.as_ref(), mr);
        return;
    }
    if (outs.size() == 1u && !(stable && last)) {
        const auto out = stem::stats::unique_f64(keel::ArrayRef<keel::f64>(x.data<keel::f64>(), x.numel()), stable, scratch.allocator());
        outs[0] = numkit::coerce::narrowDoubleToType(orientVector(fromRow(out.as_ref(), mr), asCol, mr), origType, mr);
        return;
    }
    const auto res = stem::stats::unique_indexed_f64(
        keel::ArrayRef<keel::f64>(x.data<keel::f64>(), x.numel()), stable, last, scratch.allocator());
    outs[0] = numkit::coerce::narrowDoubleToType(orientVector(fromRow(res.values.as_ref(), mr), asCol, mr), origType, mr);
    if (outs.size() >= 2u) outs[1] = fromCol(res.ia_1based.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = fromCol(res.ic_1based.as_ref(), mr);
}

Value unique(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{ Value out; unique(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }

void ismember(const Value &aIn, const Value &bIn, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (opts.size() > 2u) argcheck::checkNargin(2u + opts.size(), 2u, 4u, "ismember");

    bool useRows = false, stable = false, last = false;
    detail::mdParseSetFlags(opts, "ismember", false, false, useRows, stable, last);
    if (useRows) {
        detail::mdValidateRowsOp(aIn, "ismember", "A", 1);
        detail::mdValidateRowsOp(bIn, "ismember", "B", 2);
        const Value a = numkit::coerce::widenToFloat64(aIn, mr), b = numkit::coerce::widenToFloat64(bIn, mr);
        const keel::usize ar = a.dims().rows(), ac = a.dims().cols(), br = b.dims().rows(), bc = b.dims().cols();
        if (ar > 0u && br > 0u && ac != bc)
            throw Error("ismember: 'rows' inputs must have the same number of columns", 0, 0, "ismember", "", "numkit:ismember:rowsCols");
        Value tf = Value::matrix(ar, 1u, ValueType::LOGICAL, mr);
        Value loc = (outs.size() >= 2u) ? Value::matrix(ar, 1u, ValueType::DOUBLE, mr) : Value();
        keel::MutArrayRef<keel::f64> loRef = (outs.size() >= 2u && ar > 0u) ? keel::MutArrayRef<keel::f64>(loc.dataMut<keel::f64>(), ar) : keel::MutArrayRef<keel::f64>{};
        if (ar > 0u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            stem::stats::ismember_rows_f64(
                keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(a.data<keel::f64>(), ar * ac), ar, ac),
                keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>((br > 0u) ? b.data<keel::f64>() : nullptr, br * bc), br, bc),
                keel::MutArrayRef<keel::u8>(tf.logicalSpanMut().data(), ar), loRef, scratch.allocator());
        }
        outs[0] = keel::move(tf);
        if (outs.size() >= 2u) outs[1] = keel::move(loc);
        return;
    }

    if (detail::mdIsTextContainer(aIn) || detail::mdIsTextContainer(bIn)) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto *sa = scratch.allocator();
        keel::Array<keel::String> va(sa), vb(sa);
        detail::mdExtractTextPair(aIn, bIn, "ismember", va, vb, sa);
        const keel::usize na = va.size();
        const Dims outDims = (aIn.type() == ValueType::CHAR) ? Dims(1u, 1u) : aIn.dims();
        Value tf = Value::forDims(outDims, ValueType::LOGICAL, mr);
        Value loc = (outs.size() >= 2u) ? Value::forDims(outDims, ValueType::DOUBLE, mr) : Value();
        keel::MutArrayRef<keel::f64> loRef = (outs.size() >= 2u && na > 0u) ? keel::MutArrayRef<keel::f64>(loc.dataMut<keel::f64>(), na) : keel::MutArrayRef<keel::f64>{};
        if (na > 0u) stem::stats::ismember_str(va.as_ref(), vb.as_ref(), keel::MutArrayRef<keel::u8>(tf.logicalSpanMut().data(), na), loRef, sa);
        outs[0] = keel::move(tf);
        if (outs.size() >= 2u) outs[1] = keel::move(loc);
        return;
    }

    argcheck::require(aIn, "ismember", "A", 1, argcheck::kNumericLogicalChar);
    argcheck::require(bIn, "ismember", "B", 2, argcheck::kNumericLogicalChar);
    const keel::usize na = aIn.numel();
    Value tf = Value::like(aIn, ValueType::LOGICAL, mr);
    Value loc = (outs.size() >= 2u) ? Value::like(aIn, ValueType::DOUBLE, mr) : Value();
    keel::MutArrayRef<keel::f64> loRef = (outs.size() >= 2u && na > 0u) ? keel::MutArrayRef<keel::f64>(loc.dataMut<keel::f64>(), na) : keel::MutArrayRef<keel::f64>{};
    if (na > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (aIn.isComplex() || bIn.isComplex())
            stem::stats::ismember_c64(coerce::viewComplex(aIn, scratch), coerce::viewComplex(bIn, scratch), keel::MutArrayRef<keel::u8>(tf.logicalSpanMut().data(), na), loRef, scratch.allocator());
        else
            stem::stats::ismember_f64(coerce::viewDouble(aIn, scratch), coerce::viewDouble(bIn, scratch), keel::MutArrayRef<keel::u8>(tf.logicalSpanMut().data(), na), loRef, scratch.allocator());
    }
    outs[0] = keel::move(tf);
    if (outs.size() >= 2u) outs[1] = keel::move(loc);
}

Value ismember(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{ Value out; ismember(a, b, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }

void setUnion(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{ setOpBinaryImpl(a, b, opts, stem::stats::BinarySetOp::Union, "union", outs, mr); }
Value setUnion(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{ Value out; setUnion(a, b, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }

void intersect(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{ setOpBinaryImpl(a, b, opts, stem::stats::BinarySetOp::Intersect, "intersect", outs, mr); }
Value intersect(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{ Value out; intersect(a, b, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }

void setdiff(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{ setOpBinaryImpl(a, b, opts, stem::stats::BinarySetOp::Diff, "setdiff", outs, mr); }
Value setdiff(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{ Value out; setdiff(a, b, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }

void setxor(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{ setOpBinaryImpl(a, b, opts, stem::stats::BinarySetOp::Xor, "setxor", outs, mr); }
Value setxor(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{ Value out; setxor(a, b, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }

Value allunique(const Value &xIn, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.size() > 1u) argcheck::checkNargin(1u + opts.size(), 1u, 2u, "allunique");
    bool useRows = false, stable = false, last = false;
    detail::mdParseSetFlags(opts, "allunique", false, false, useRows, stable, last);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (useRows) {
        detail::mdValidateRowsOp(xIn, "allunique", "A", 1);
        const Value x = numkit::coerce::widenToFloat64(xIn, mr);
        const keel::usize rows = x.dims().rows(), cols = x.dims().cols();
        if (rows <= 1u) return Value::logicalScalar(true, mr);
        const auto res = stem::stats::unique_rows_f64(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(x.data<keel::f64>(), rows * cols), rows, cols),
            false, false, false, scratch.allocator());
        return Value::logicalScalar(res.out_rows == rows, mr);
    }
    if (detail::mdIsTextContainer(xIn)) {
        keel::Array<keel::String> elems(scratch.allocator());
        detail::mdExtractTextElements(xIn, "allunique", elems, scratch.allocator());
        return Value::logicalScalar(stem::stats::allunique_str(elems.as_ref(), scratch.allocator()), mr);
    }
    argcheck::require(xIn, "allunique", "A", 1, argcheck::kNumericLogicalChar);
    if (xIn.numel() <= 1u) return Value::logicalScalar(true, mr);
    if (xIn.isComplex()) return Value::logicalScalar(stem::stats::allunique_c64(coerce::viewComplex(xIn, scratch), scratch.allocator()), mr);
    return Value::logicalScalar(stem::stats::allunique_f64(coerce::viewDouble(xIn, scratch), scratch.allocator()), mr);
}

Value numunique(const Value &xIn, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.size() > 1u) argcheck::checkNargin(1u + opts.size(), 1u, 2u, "numunique");
    bool useRows = false, stable = false, last = false;
    detail::mdParseSetFlags(opts, "numunique", false, false, useRows, stable, last);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (useRows) {
        detail::mdValidateRowsOp(xIn, "numunique", "A", 1);
        const Value x = numkit::coerce::widenToFloat64(xIn, mr);
        const keel::usize rows = x.dims().rows(), cols = x.dims().cols();
        if (rows == 0u) return Value::scalar(0.0, mr);
        const auto res = stem::stats::unique_rows_f64(
            keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(x.data<keel::f64>(), rows * cols), rows, cols),
            false, false, false, scratch.allocator());
        return Value::scalar(keel::as<keel::f64>(res.out_rows), mr);
    }
    if (detail::mdIsTextContainer(xIn)) {
        keel::Array<keel::String> elems(scratch.allocator());
        detail::mdExtractTextElements(xIn, "numunique", elems, scratch.allocator());
        return Value::scalar(keel::as<keel::f64>(stem::stats::numunique_str(elems.as_ref(), scratch.allocator())), mr);
    }
    argcheck::require(xIn, "numunique", "A", 1, argcheck::kNumericLogicalChar);
    if (xIn.numel() == 0u) return Value::scalar(0.0, mr);
    if (xIn.isComplex()) return Value::scalar(keel::as<keel::f64>(stem::stats::numunique_c64(coerce::viewComplex(xIn, scratch), scratch.allocator())), mr);
    return Value::scalar(keel::as<keel::f64>(stem::stats::numunique_f64(coerce::viewDouble(xIn, scratch), scratch.allocator())), mr);
}

void ismembertol(const Value &aIn, const Value &bIn, keel::ArrayRef<Value> opts,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::requireNumericOrLogical(aIn, "ismembertol", "A", 1, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(bIn, "ismembertol", "B", 2, argcheck::Attr::Real);
    const keel::f64 defaultTol =
        (aIn.type() == ValueType::SINGLE && bIn.type() == ValueType::SINGLE) ? 1e-3 : 1e-6;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> dsBuf(scratch.allocator());
    keel::f64 tol = defaultTol;
    stem::stats::TolSetOptions tolOpts;
    detail::mdParseTolSetOpts(opts, "ismembertol", 3, defaultTol, aIn.dims().cols(), !aIn.isEmpty(), dsBuf, tol, tolOpts);

    if (tolOpts.by_rows) {
        if (aIn.dims().ndim() > 2 || bIn.dims().ndim() > 2)
            throw Error("ismembertol: 'ByRows' inputs must be 2-D matrices", 0, 0, "ismembertol", "", "numkit:ismembertol:rowsND");
        if (!aIn.isEmpty() && !bIn.isEmpty() && aIn.dims().cols() != bIn.dims().cols())
            throw Error("ismembertol: 'ByRows' inputs must have the same number of columns", 0, 0, "ismembertol", "", "numkit:ismembertol:rowsCols");
    }

    const Dims outD = tolOpts.by_rows ? Dims(aIn.dims().rows(), 1u) : aIn.dims();
    if (outD.numel() == 0u) {
        outs[0] = Value::forDims(outD, ValueType::LOGICAL, mr);
        if (outs.size() >= 2u) {
            outs[1] = tolOpts.output_all_indices
                ? detail::mdBuildTolAllIndicesCell(outD, {}, {}, mr)
                : Value::forDims(outD, ValueType::DOUBLE, mr);
        }
        return;
    }

    const Value a = numkit::coerce::widenToFloat64(aIn, mr);
    const Value b = numkit::coerce::widenToFloat64(bIn, mr);
    const auto res = stem::stats::ismembertol_opts_f64(
        coerce::viewDouble(a, scratch), aIn.dims().rows(), aIn.dims().cols(),
        coerce::viewDouble(b, scratch), bIn.dims().rows(), bIn.dims().cols(),
        tol, tolOpts, outs.size() >= 2u, scratch.allocator());

    Value tf = Value::forDimsUninit(outD, ValueType::LOGICAL, mr);
    keel::copy_n(res.tf.data(), res.tf.size(), tf.logicalSpanMut().data());
    outs[0] = keel::move(tf);
    if (outs.size() >= 2u) {
        if (tolOpts.output_all_indices) {
            outs[1] = detail::mdBuildTolAllIndicesCell(outD, res.all_offsets.as_ref(), res.all_indices_1based.as_ref(), mr);
        } else {
            Value loc = Value::forDimsUninit(outD, ValueType::DOUBLE, mr);
            keel::copy_n(res.loc_1based.data(), res.loc_1based.size(), loc.dataMut<keel::f64>());
            outs[1] = keel::move(loc);
        }
    }
}

Value ismembertol(const Value &a, const Value &b, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{ Value out; ismembertol(a, b, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }

void uniquetol(const Value &xIn, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::requireNumericOrLogical(xIn, "uniquetol", "A", 1, argcheck::Attr::Real);
    const keel::f64 defaultTol = (xIn.type() == ValueType::SINGLE) ? 1e-3 : 1e-6;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> dsBuf(scratch.allocator());
    keel::f64 tol = defaultTol;
    stem::stats::TolSetOptions tolOpts;
    detail::mdParseTolSetOpts(opts, "uniquetol", 2, defaultTol, xIn.dims().cols(), !xIn.isEmpty(), dsBuf, tol, tolOpts);

    if (tolOpts.by_rows && xIn.dims().ndim() > 2)
        throw Error("uniquetol: 'ByRows' input must be a 2-D matrix", 0, 0, "uniquetol", "", "numkit:uniquetol:rowsND");

    const ValueType origType = xIn.type();
    const bool asCol = !detail::mdIsRowVec(xIn);
    if ((tolOpts.by_rows ? xIn.dims().rows() : xIn.numel()) == 0u) {
        outs[0] = tolOpts.by_rows
            ? numkit::coerce::narrowDoubleToType(Value::matrix(0u, xIn.dims().cols(), ValueType::DOUBLE, mr), origType, mr)
            : detail::mdEmptySetVec(xIn, origType, mr);
        if (outs.size() >= 2u) {
            outs[1] = tolOpts.output_all_indices
                ? cells::create(0u, 1u, mr)
                : Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        }
        if (outs.size() >= 3u) outs[2] = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
        return;
    }

    const Value x = numkit::coerce::widenToFloat64(xIn, mr);
    const auto res = stem::stats::uniquetol_opts_f64(
        coerce::viewDouble(x, scratch), xIn.dims().rows(), xIn.dims().cols(),
        tol, tolOpts, outs.size() >= 2u, outs.size() >= 3u, scratch.allocator());

    Value valOut = tolOpts.by_rows
        ? detail::mdPackRowsMatrix(res.values.as_ref(), res.out_count, res.cols, mr)
        : orientVector(fromRow(res.values.as_ref(), mr), asCol, mr);
    outs[0] = numkit::coerce::narrowDoubleToType(keel::move(valOut), origType, mr);
    if (outs.size() >= 2u) {
        outs[1] = tolOpts.output_all_indices
            ? detail::mdBuildTolAllIndicesCell(Dims(res.out_count, 1u), res.all_offsets.as_ref(), res.all_ia_1based.as_ref(), mr)
            : fromCol(res.ia_1based.as_ref(), mr);
    }
    if (outs.size() >= 3u) outs[2] = fromCol(res.ic_1based.as_ref(), mr);
}

Value uniquetol(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{ Value out; uniquetol(x, opts, keel::MutArrayRef<Value>(&out, 1u), mr); return out; }

} // namespace numkit::math
