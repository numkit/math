// src/elfun_trig_primary.cpp
//
// Primary radian, degree, pi-scaled, and hyperbolic trigonometric functions.

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/value.hpp>

#include "elfun_branch_cuts.hpp"
#include "elfun_dispatch.hpp"
#include "math_elfun_internal.hpp"

namespace numkit::math {

Value sin(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::SIN, mr);
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sin(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sin(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::sin(in, out, n); },
        [](keel::f64 v) { return keel::sin(v); },
        [](const keel::c64 &c) { return keel::sin(c); },
        mr);
}

Value cos(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return cos(toFull(x, mr), hint, mr);
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cos(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cos(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::cos(in, out, n); },
        [](keel::f64 v) { return keel::cos(v); },
        [](const keel::c64 &c) { return keel::cos(c); },
        mr);
}

Value tan(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::TAN, mr);
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::tan(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::tan(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::tan(in, out, n); },
        [](keel::f64 v) { return keel::tan(v); },
        [](const keel::c64 &c) { return keel::tan(c); },
        mr);
}

Value asin(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_asin(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_asin(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::asin(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::asin_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::asin_real_to_complex(in, out, n); },
        [](const keel::c64 &c) { return keel::asin(c); },
        mr);
}

Value acos(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acos(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acos(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::acos(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::acos_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acos_real_to_complex(in, out, n); },
        [](const keel::c64 &c) { return keel::acos(c); },
        mr);
}

Value atan(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::atan(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::atan(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::atan_branch(in, out, n); },
        [](keel::f64 v) { return keel::atan(v); },
        [](const keel::c64 &c) { return keel::atan_branch(c); },
        mr);
}

Value atan2(const Value &y, const Value &x, keel::Allocator *mr)
{
    return elfun_detail::dispatchRealBinarySameOrBroadcast(
        y, x,
        [](const keel::f32 *yy, const keel::f32 *xx, keel::f32 *out, keel::usize n) {
            keel::vmath::atan2(yy, xx, out, n);
        },
        [](const keel::f64 *yy, const keel::f64 *xx, keel::f64 *out, keel::usize n) {
            keel::vmath::atan2(yy, xx, out, n);
        },
        [](keel::f64 yy, keel::f64 xx) { return keel::atan2(yy, xx); },
        mr);
}

Value hypot(const Value &a, const Value &b, keel::Allocator *mr)
{
    if (a.isComplex() || b.isComplex()) {
        return hypot(a.isComplex() ? abs(a, nullptr, mr) : a,
                     b.isComplex() ? abs(b, nullptr, mr) : b, mr);
    }
    return elfun_detail::dispatchRealBinarySameOrBroadcast(
        a, b,
        [](const keel::f32 *aa, const keel::f32 *bb, keel::f32 *out, keel::usize n) {
            keel::vmath::hypot(aa, bb, out, n);
        },
        [](const keel::f64 *aa, const keel::f64 *bb, keel::f64 *out, keel::usize n) {
            keel::vmath::hypot(aa, bb, out, n);
        },
        [](keel::f64 aa, keel::f64 bb) { return keel::hypot(aa, bb); },
        mr);
}

Value sinh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sinh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sinh(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::sinh(in, out, n); },
        [](keel::f64 v) { return keel::sinh(v); },
        [](const keel::c64 &c) { return keel::sinh(c); },
        mr);
}

Value cosh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cosh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cosh(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::cosh(in, out, n); },
        [](keel::f64 v) { return keel::cosh(v); },
        [](const keel::c64 &c) { return keel::cosh(c); },
        mr);
}

Value tanh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::tanh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::tanh(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::tanh(in, out, n); },
        [](keel::f64 v) { return keel::tanh(v); },
        [](const keel::c64 &c) { return keel::tanh(c); },
        mr);
}

Value asinh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::asinh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::asinh(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::asinh(in, out, n); },
        [](keel::f64 v) { return keel::asinh(v); },
        [](const keel::c64 &c) { return keel::asinh(c); },
        mr);
}

Value acosh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acosh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acosh(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::acosh(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::acosh_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acosh_real_to_complex(in, out, n); },
        [](const keel::c64 &c) { return keel::acosh(c); },
        mr);
}

Value atanh(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_atanh(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_atanh(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::atanh_branch(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::atanh_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::atanh_real_to_complex(in, out, n); },
        [](const keel::c64 &c) { return keel::atanh_branch(c); },
        mr);
}

Value sind(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sind(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sind(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::sind(in, out, n); },
        [](keel::f64 v) { return keel::sind(v); },
        [](const keel::c64 &c) { return keel::sind(c); },
        mr);
}

Value cosd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cosd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cosd(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::cosd(in, out, n); },
        [](keel::f64 v) { return keel::cosd(v); },
        [](const keel::c64 &c) { return keel::cosd(c); },
        mr);
}

Value tand(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::tand(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::tand(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::tand(in, out, n); },
        [](keel::f64 v) { return keel::tand(v); },
        [](const keel::c64 &c) { return keel::tand(c); },
        mr);
}

Value asind(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) {
            if (!keel::all_of(keel::ArrayRef<keel::f32>(in, n), [](keel::f32 v) { return !(v < -1.0f || v > 1.0f); }))
                return false;
            keel::vmath::asind(in, out, n);
            return true;
        },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) {
            if (!keel::all_of(keel::ArrayRef<keel::f64>(in, n), [](keel::f64 v) { return !(v < -1.0 || v > 1.0); }))
                return false;
            keel::vmath::asind(in, out, n);
            return true;
        },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::asind(in, out, n); },
        [](keel::f64 v) noexcept { return !(v < -1.0 || v > 1.0); },
        [](keel::f64 v) { return keel::asind(v); },
        [](keel::f64 v) { const auto z = keel::asin_real_to_complex(v); return keel::c64(keel::rad_to_deg(z.real()), keel::rad_to_deg(z.imag())); },
        [](const keel::c64 &c) { return keel::asind(c); },
        mr);
}

Value acosd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) {
            if (!keel::all_of(keel::ArrayRef<keel::f32>(in, n), [](keel::f32 v) { return !(v < -1.0f || v > 1.0f); }))
                return false;
            keel::vmath::acosd(in, out, n);
            return true;
        },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) {
            if (!keel::all_of(keel::ArrayRef<keel::f64>(in, n), [](keel::f64 v) { return !(v < -1.0 || v > 1.0); }))
                return false;
            keel::vmath::acosd(in, out, n);
            return true;
        },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::acosd(in, out, n); },
        [](keel::f64 v) noexcept { return !(v < -1.0 || v > 1.0); },
        [](keel::f64 v) { return keel::acosd(v); },
        [](keel::f64 v) { const auto z = keel::acos_real_to_complex(v); return keel::c64(keel::rad_to_deg(z.real()), keel::rad_to_deg(z.imag())); },
        [](const keel::c64 &c) { return keel::acosd(c); },
        mr);
}

Value atand(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::atand(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::atand(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::atand(in, out, n); },
        [](keel::f64 v) { return keel::atand(v); },
        [](const keel::c64 &c) { return keel::atand(c); },
        mr);
}

Value atan2d(const Value &y, const Value &x, keel::Allocator *mr)
{
    return elfun_detail::dispatchRealBinarySameOrBroadcast(
        y, x,
        [](const keel::f32 *yy, const keel::f32 *xx, keel::f32 *out, keel::usize n) {
            keel::vmath::atan2d(yy, xx, out, n);
        },
        [](const keel::f64 *yy, const keel::f64 *xx, keel::f64 *out, keel::usize n) {
            keel::vmath::atan2d(yy, xx, out, n);
        },
        [](keel::f64 yy, keel::f64 xx) { return keel::atan2d(yy, xx); },
        mr);
}

Value sinpi(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sinpi(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sinpi(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::sinpi(in, out, n); },
        [](keel::f64 v) { return keel::sinpi(v); },
        [](const keel::c64 &c) { return keel::sinpi(c); },
        mr);
}

Value cospi(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cospi(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cospi(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::cospi(in, out, n); },
        [](keel::f64 v) { return keel::cospi(v); },
        [](const keel::c64 &c) { return keel::cospi(c); },
        mr);
}

#define NUMKIT_MATH_UNARY_FWD(fn) \
    Value fn(const Value &x, keel::Allocator *mr) { return fn(x, nullptr, mr); }
NUMKIT_MATH_UNARY_FWD(sin)
NUMKIT_MATH_UNARY_FWD(cos)
NUMKIT_MATH_UNARY_FWD(tan)
NUMKIT_MATH_UNARY_FWD(asin)
NUMKIT_MATH_UNARY_FWD(acos)
NUMKIT_MATH_UNARY_FWD(atan)
NUMKIT_MATH_UNARY_FWD(sinh)
NUMKIT_MATH_UNARY_FWD(cosh)
NUMKIT_MATH_UNARY_FWD(tanh)
NUMKIT_MATH_UNARY_FWD(asinh)
NUMKIT_MATH_UNARY_FWD(acosh)
NUMKIT_MATH_UNARY_FWD(atanh)
NUMKIT_MATH_UNARY_FWD(sind)
NUMKIT_MATH_UNARY_FWD(cosd)
NUMKIT_MATH_UNARY_FWD(tand)
NUMKIT_MATH_UNARY_FWD(asind)
NUMKIT_MATH_UNARY_FWD(acosd)
NUMKIT_MATH_UNARY_FWD(atand)
NUMKIT_MATH_UNARY_FWD(sinpi)
NUMKIT_MATH_UNARY_FWD(cospi)
#undef NUMKIT_MATH_UNARY_FWD

} // namespace numkit::math
