// src/reduce_logical.cpp
//
// Logical reductions (anyOf, allOf, any, all) delegating B x N x O scans to keel::vmath.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/vecdim.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::math {
namespace {

template <bool IsAny>
void runLogicalBno(const Value &x, keel::usize B, keel::usize sliceLen, keel::usize O, keel::u8 *dst)
{
    if (x.type() == ValueType::DOUBLE) {
        keel::vmath::reduce_any_all_bno_f64(x.data<keel::f64>(), B, sliceLen, O, IsAny, dst);
        return;
    }
    if (x.type() == ValueType::LOGICAL) {
        keel::vmath::reduce_any_all_bno_u8(x.logicalSpan().data(), B, sliceLen, O, IsAny, dst);
        return;
    }
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        keel::vmath::reduce_any_all_bno_c32(x.data<keel::c32>(), B, sliceLen, O, IsAny, dst);
        return;
    }
    if (x.type() == ValueType::COMPLEX) {
        keel::vmath::reduce_any_all_bno_c64(x.data<keel::c64>(), B, sliceLen, O, IsAny, dst);
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    keel::vmath::reduce_any_all_bno_f64(xv.data(), B, sliceLen, O, IsAny, dst);
}

template <bool IsAny>
Value logicalReduceImpl(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isSparse())
        return sparseAnyAll(x, dim, IsAny, mr);
    if (x.isEmpty())
        return emptyReductionResult(x, dim, ValueType::LOGICAL, IsAny ? 0.0 : 1.0, mr);
    if (x.isScalar()) {
        if (x.isComplex()) {
            const keel::c64 c = coerce::toComplex(x);
            if (keel::is_nan(c.real()) || keel::is_nan(c.imag()))
                return Value::logicalScalar(!IsAny, mr);
            return Value::logicalScalar(c.real() != 0.0 || c.imag() != 0.0, mr);
        }
        const keel::f64 v = x.toScalar();
        if (keel::is_nan(v))
            return Value::logicalScalar(!IsAny, mr);
        return Value::logicalScalar(v != 0.0, mr);
    }
    if (x.dims().isVector()) {
        keel::u8 res = 0u;
        runLogicalBno<IsAny>(x, 1u, x.numel(), 1u, &res);
        return Value::logicalScalar(res != 0u, mr);
    }

    const keel::i32 d = resolveDim(x, dim, IsAny ? "any" : "all");
    const auto &dd = x.dims();
    const auto ext = bnoExtentForDim(dd, d);

    if (dd.ndim() >= 4 && d >= 1 && d <= dd.ndim()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto shape = outShapeForDimND(x, d, scratch.allocator());
        Value out = Value::matrixNDUninit(
            shape.data(), keel::as<keel::i32>(shape.size()), ValueType::LOGICAL, mr);
        runLogicalBno<IsAny>(x, ext.B, ext.N, ext.O, out.logicalSpanMut().data());
        return out;
    }

    const auto outShape = outShapeForDim(x, d);
    Value out = createMatrixUninit(outShape, ValueType::LOGICAL, mr);
    runLogicalBno<IsAny>(x, ext.B, ext.N, ext.O, out.logicalSpanMut().data());
    return out;
}

template <typename RunDim>
Value applyAllAxes(Value cur, keel::i32 d, keel::i32 nd, RunDim &&runDim)
{
    if (d > nd) return cur;
    return applyAllAxes(runDim(cur, d), d + 1, nd, keel::forward<RunDim>(runDim));
}

template <typename RunDim>
Value applyDimSet(Value cur, keel::ArrayRef<keel::i32> dims, keel::usize idx, RunDim &&runDim)
{
    if (idx >= dims.size()) return cur;
    return applyDimSet(runDim(cur, dims[idx]), dims, idx + 1u, keel::forward<RunDim>(runDim));
}

template <bool IsAny, bool EmptyAllResult>
Value logicalReduceOpts(const Value &x, keel::ArrayRef<Value> opts,
                        keel::StringRef fnName, keel::Allocator *mr)
{
    if (opts.size() > 1u)
        argcheck::checkNargin(1u + opts.size(), 1u, 2u, fnName);

    auto runDim = [&](const Value &in, keel::i32 d) -> Value {
        return IsAny ? anyOf(in, d, mr) : allOf(in, d, mr);
    };

    if (!opts.empty() && !opts[0].isEmpty()) {
        const Value &opt0 = opts[0];
        if (opt0.isText()) {
            const keel::StringRef opt = opt0.asStringRef();
            if (opt.equals_ignore_ascii_case("all")) {
                if (x.isSparse())
                    return sparseAnyAll(x, -1, IsAny, mr);
                if (x.numel() == 0u)
                    return Value::logicalScalar(EmptyAllResult, mr);
                return applyAllAxes(x, 1, x.dims().ndim(), runDim);
            }
        }
        if (!opt0.isScalar() && opt0.isNumeric()) {
            if (opt0.isComplex())
                throw Error(keel::format("{}: dimension argument must be real", fnName),
                            0, 0, fnName, "", keel::format_small<96>("numkit:{}:dimNotReal", fnName));
            const vecdim::DimSet dims = vecdim::parseDimSet(opt0, fnName);
            return applyDimSet(x, keel::ArrayRef<keel::i32>(dims.data(), dims.size()), 0u, runDim);
        }
        const keel::i32 dim = argcheck::dimArg(opt0, fnName);
        return runDim(x, dim);
    }
    return runDim(x, 0);
}

} // namespace

Value anyOf(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return logicalReduceImpl<true>(x, dim, mr);
}

Value allOf(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return logicalReduceImpl<false>(x, dim, mr);
}

Value any(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return logicalReduceOpts<true, false>(x, opts, "any", mr);
}

Value all(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return logicalReduceOpts<false, true>(x, opts, "all", mr);
}

} // namespace numkit::math
