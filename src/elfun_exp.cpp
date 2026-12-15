// src/elfun_exp.cpp
//
// Exponentials, logarithms, and roots backed by keel::vmath.

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

#include "elfun_branch_cuts.hpp"
#include "elfun_dispatch.hpp"
#include "math_elfun_internal.hpp"

namespace numkit::math {

Value exp(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return exp(toFull(x, mr), hint, mr);
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::exp(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::exp(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::exp(in, out, n); },
        [](keel::f64 v) { return keel::exp(v); },
        [](const keel::c64 &c) { return keel::exp(c); },
        mr);
}

Value expm1(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::expm1(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::expm1(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::expm1(in, out, n); },
        [](keel::f64 v) { return keel::expm1(v); },
        [](const keel::c64 &c) { return keel::expm1(c); },
        mr);
}

Value log(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return log(toFull(x, mr), hint, mr);
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_log(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_log(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::log(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::log_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::log_real_to_complex(in, out, n); },
        [](const keel::c64 &c) { return keel::log(c); },
        mr);
}

Value log2(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_log2(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_log2(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::log2(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::log2_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::log2_real_to_complex(in, out, n); },
        [](const keel::c64 &c) { return keel::log2(c); },
        mr);
}

Value log10(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return log10(toFull(x, mr), hint, mr);
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_log10(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_log10(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::log10(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::log10_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::log10_real_to_complex(in, out, n); },
        [](const keel::c64 &c) { return keel::log10(c); },
        mr);
}

Value log1p(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_log1p(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_log1p(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::log1p(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::log1p_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::log1p_real_to_complex(in, out, n); },
        [](const keel::c64 &c) { return keel::log1p(c); },
        mr);
}

Value sqrt(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::SQRT, mr);
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_sqrt(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_sqrt(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::sqrt(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::sqrt_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::sqrt_real_to_complex(in, out, n); },
        [](const keel::c64 &c) { return keel::sqrt(c); },
        mr);
}

Value cbrt(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cbrt(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cbrt(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::cbrt(in, out, n); },
        [](keel::f64 v) { return keel::cbrt(v); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::cbrt(in, out, n); }, c);
        },
        mr);
}

Value pow2(const Value &y, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchRealOnlyUnary(
        y, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::exp2(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::exp2(in, out, n); },
        [](keel::f64 v) { return keel::exp2(v); },
        mr);
}

Value reallog(const Value &x, Value *hint, keel::Allocator *mr)
{
    auto scalarOp = [](keel::f64 v) {
        if (v < 0.0)
            throw Error("reallog produced complex result — use log(...) instead");
        return keel::log(v);
    };
    if (!x.isComplex()) {
        if (x.type() == ValueType::SINGLE) {
            if (x.numel() == 0u)
                return createLike(x, ValueType::SINGLE, mr);
            Value r = elfun_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
            if (!keel::vmath::try_log(x.data<keel::f32>(), r.dataMut<keel::f32>(), r.numel()))
                throw Error("reallog produced complex result — use log(...) instead");
            return r;
        }
        if (x.type() == ValueType::DOUBLE && !x.isScalar()) {
            if (x.numel() == 0u)
                return createLike(x, ValueType::DOUBLE, mr);
            Value r = elfun_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
            if (!keel::vmath::try_log(x.data<keel::f64>(), r.dataMut<keel::f64>(), r.numel()))
                throw Error("reallog produced complex result — use log(...) instead");
            return r;
        }
    }
    return unaryDouble(x, scalarOp, mr);
}

Value realsqrt(const Value &x, Value *hint, keel::Allocator *mr)
{
    auto scalarOp = [](keel::f64 v) {
        if (v < 0.0)
            throw Error("realsqrt produced complex result — use sqrt(...) instead");
        return keel::sqrt(v);
    };
    if (!x.isComplex()) {
        if (x.type() == ValueType::SINGLE) {
            if (x.numel() == 0u)
                return createLike(x, ValueType::SINGLE, mr);
            Value r = elfun_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
            if (!keel::vmath::try_sqrt(x.data<keel::f32>(), r.dataMut<keel::f32>(), r.numel()))
                throw Error("realsqrt produced complex result — use sqrt(...) instead");
            return r;
        }
        if (x.type() == ValueType::DOUBLE && !x.isScalar()) {
            if (x.numel() == 0u)
                return createLike(x, ValueType::DOUBLE, mr);
            Value r = elfun_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
            if (!keel::vmath::try_sqrt(x.data<keel::f64>(), r.dataMut<keel::f64>(), r.numel()))
                throw Error("realsqrt produced complex result — use sqrt(...) instead");
            return r;
        }
    }
    return unaryDouble(x, scalarOp, mr);
}

#define NUMKIT_MATH_UNARY_FWD(fn) \
    Value fn(const Value &x, keel::Allocator *mr) { return fn(x, nullptr, mr); }
NUMKIT_MATH_UNARY_FWD(exp)
NUMKIT_MATH_UNARY_FWD(expm1)
NUMKIT_MATH_UNARY_FWD(log)
NUMKIT_MATH_UNARY_FWD(log2)
NUMKIT_MATH_UNARY_FWD(log10)
NUMKIT_MATH_UNARY_FWD(log1p)
NUMKIT_MATH_UNARY_FWD(sqrt)
NUMKIT_MATH_UNARY_FWD(cbrt)
NUMKIT_MATH_UNARY_FWD(pow2)
NUMKIT_MATH_UNARY_FWD(reallog)
NUMKIT_MATH_UNARY_FWD(realsqrt)
#undef NUMKIT_MATH_UNARY_FWD

} // namespace numkit::math
