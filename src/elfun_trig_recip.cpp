// src/elfun_trig_recip.cpp
//
// Reciprocal/inverse-reciprocal trigonometry, degree/radian conversions,
// and angle wrapping functions.

#include <keel/algo.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/value.hpp>

#include "elfun_branch_cuts.hpp"
#include "elfun_dispatch.hpp"
#include "math_elfun_internal.hpp"

namespace numkit::math {

Value sec(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sec(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sec(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::sec(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::cos(v); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::sec(in, out, n); }, c);
        },
        mr);
}

Value csc(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::csc(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::csc(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::csc(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::sin(v); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::csc(in, out, n); }, c);
        },
        mr);
}

Value cot(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cot(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cot(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::cot(in, out, n); },
        [](keel::f64 v) { return keel::cos(v) / keel::sin(v); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::cot(in, out, n); }, c);
        },
        mr);
}

Value sech(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sech(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sech(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::sech(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::cosh(v); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::sech(in, out, n); }, c);
        },
        mr);
}

Value csch(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::csch(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::csch(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::csch(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::sinh(v); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::csch(in, out, n); }, c);
        },
        mr);
}

Value coth(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::coth(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::coth(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::coth(in, out, n); },
        [](keel::f64 v) { return keel::cosh(v) / keel::sinh(v); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::coth(in, out, n); }, c);
        },
        mr);
}

Value secd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::secd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::secd(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::secd(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::cosd(v); },
        [](const keel::c64 &c) { return keel::secd(c); },
        mr);
}

Value cscd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cscd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cscd(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::cscd(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::sind(v); },
        [](const keel::c64 &c) { return keel::cscd(c); },
        mr);
}

Value cotd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cotd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cotd(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::cotd(in, out, n); },
        [](keel::f64 v) { return keel::cosd(v) / keel::sind(v); },
        [](const keel::c64 &c) { return keel::cotd(c); },
        mr);
}

Value asec(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_asec(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_asec(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::asec(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::asec_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::asec_real_to_complex(in, out, n); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::asec(in, out, n); }, c);
        },
        mr);
}

Value acsc(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acsc(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acsc(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::acsc(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::acsc_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acsc_real_to_complex(in, out, n); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acsc(in, out, n); }, c);
        },
        mr);
}

Value acot(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::acot(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::acot(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::acot(in, out, n); },
        [](keel::f64 v) { return keel::atan(1.0 / v); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acot(in, out, n); }, c);
        },
        mr);
}

Value asech(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_asech(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_asech(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::asech(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::asech_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::asech_real_to_complex(in, out, n); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::asech(in, out, n); }, c);
        },
        mr);
}

Value acsch(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::acsch(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::acsch(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::acsch(in, out, n); },
        [](keel::f64 v) { return keel::asinh(1.0 / v); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acsch(in, out, n); }, c);
        },
        mr);
}

Value acoth(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acoth(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acoth(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::acoth(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::acoth_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acoth_real_to_complex(in, out, n); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acoth(in, out, n); }, c);
        },
        mr);
}

Value asecd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_asecd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_asecd(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::asecd(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::asecd_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::asecd_real_to_complex(in, out, n); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::asecd(in, out, n); }, c);
        },
        mr);
}

Value acscd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainBatch(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acscd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acscd(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::acscd(in, out, n); },
        [](const keel::f32 *in, keel::c32 *out, keel::usize n) { keel::vmath::acscd_real_to_complex(in, out, n); },
        [](const keel::f64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acscd_real_to_complex(in, out, n); },
        [](const keel::c64 &c) {
            return elfun_detail::evalVmathCx1(
                [](const keel::c64 *in, keel::c64 *out, keel::usize n) { keel::vmath::acscd(in, out, n); }, c);
        },
        mr);
}

Value acotd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::acotd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::acotd(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::acotd(in, out, n); },
        [](keel::f64 v) { return keel::atand(1.0 / v); },
        [](const keel::c64 &c) { return keel::acotd(c); },
        mr);
}

Value deg2rad(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::deg_to_rad(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::deg_to_rad(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::deg_to_rad(in, out, n); },
        [](keel::f64 v) { return keel::deg_to_rad(v); },
        [](const keel::c64 &c) { return c * keel::deg_to_rad(1.0); },
        mr);
}

Value rad2deg(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::rad_to_deg(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::rad_to_deg(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::rad_to_deg(in, out, n); },
        [](keel::f64 v) { return keel::rad_to_deg(v); },
        [](const keel::c64 &c) { return c * keel::rad_to_deg(1.0); },
        mr);
}

Value wrapToPi(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::wrap_to_pi(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::wrap_to_pi(in, out, n); },
        [](keel::f64 v) { return keel::wrap_to_pi(v); },
        mr);
}

Value wrapTo2Pi(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::wrap_to_2pi(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::wrap_to_2pi(in, out, n); },
        [](keel::f64 v) { return keel::wrap_to_2pi(v); },
        mr);
}

Value wrapTo180(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::wrap_to_180(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::wrap_to_180(in, out, n); },
        [](keel::f64 v) { return keel::wrap_to_180(v); },
        mr);
}

Value wrapTo360(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::wrap_to_360(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::wrap_to_360(in, out, n); },
        [](keel::f64 v) { return keel::wrap_to_360(v); },
        mr);
}

#define NUMKIT_MATH_UNARY_FWD(fn) \
    Value fn(const Value &x, keel::Allocator *mr) { return fn(x, nullptr, mr); }
NUMKIT_MATH_UNARY_FWD(sec)
NUMKIT_MATH_UNARY_FWD(csc)
NUMKIT_MATH_UNARY_FWD(cot)
NUMKIT_MATH_UNARY_FWD(sech)
NUMKIT_MATH_UNARY_FWD(csch)
NUMKIT_MATH_UNARY_FWD(coth)
NUMKIT_MATH_UNARY_FWD(secd)
NUMKIT_MATH_UNARY_FWD(cscd)
NUMKIT_MATH_UNARY_FWD(cotd)
NUMKIT_MATH_UNARY_FWD(asec)
NUMKIT_MATH_UNARY_FWD(acsc)
NUMKIT_MATH_UNARY_FWD(acot)
NUMKIT_MATH_UNARY_FWD(asech)
NUMKIT_MATH_UNARY_FWD(acsch)
NUMKIT_MATH_UNARY_FWD(acoth)
NUMKIT_MATH_UNARY_FWD(asecd)
NUMKIT_MATH_UNARY_FWD(acscd)
NUMKIT_MATH_UNARY_FWD(acotd)
NUMKIT_MATH_UNARY_FWD(deg2rad)
NUMKIT_MATH_UNARY_FWD(rad2deg)
NUMKIT_MATH_UNARY_FWD(wrapToPi)
NUMKIT_MATH_UNARY_FWD(wrapTo2Pi)
NUMKIT_MATH_UNARY_FWD(wrapTo180)
NUMKIT_MATH_UNARY_FWD(wrapTo360)
#undef NUMKIT_MATH_UNARY_FWD

} // namespace numkit::math
