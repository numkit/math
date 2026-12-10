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
namespace {

inline bool inAsecDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || v <= -1.0 || v >= 1.0;
}

inline bool inAcscDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || v == 0.0 || v <= -1.0 || v >= 1.0;
}

inline bool inAsechDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || (v >= 0.0 && v <= 1.0);
}

inline bool inAcothDomain(keel::f64 v) noexcept
{
    return keel::is_nan(v) || v <= -1.0 || v >= 1.0;
}

inline keel::c64 asecRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v)) return keel::c64(v, 0.0);
    if (v <= -1.0 || v >= 1.0) return keel::c64(keel::acos(1.0 / v), 0.0);
    return elfun_detail::acosRealToComplex(1.0 / v);
}

inline keel::c64 acscRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v) || v == 0.0) return keel::c64(keel::asin(1.0 / v), 0.0);
    if (v <= -1.0 || v >= 1.0) return keel::c64(keel::asin(1.0 / v), 0.0);
    return elfun_detail::asinRealToComplex(1.0 / v);
}

inline keel::c64 asechRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v)) return keel::c64(v, 0.0);
    if (v >= 0.0 && v <= 1.0) return keel::c64(keel::acosh(1.0 / v), 0.0);
    return keel::acosh(keel::c64(1.0 / v, 0.0));
}

inline keel::c64 acothRealToComplex(keel::f64 v) noexcept
{
    if (keel::is_nan(v)) return keel::c64(v, 0.0);
    if (v <= -1.0 || v >= 1.0) return keel::c64(keel::atanh(1.0 / v), 0.0);
    return elfun_detail::atanhRealToComplex(1.0 / v);
}

} // namespace

Value sec(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sec(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sec(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::cos(v); },
        [](const keel::c64 &c) { return keel::c64(1.0, 0.0) / keel::cos(c); },
        mr);
}

Value csc(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::csc(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::csc(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::sin(v); },
        [](const keel::c64 &c) { return keel::c64(1.0, 0.0) / keel::sin(c); },
        mr);
}

Value cot(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cot(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cot(in, out, n); },
        [](keel::f64 v) { return keel::cos(v) / keel::sin(v); },
        [](const keel::c64 &c) { return keel::cos(c) / keel::sin(c); },
        mr);
}

Value sech(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sech(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sech(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::cosh(v); },
        [](const keel::c64 &c) { return keel::c64(1.0, 0.0) / keel::cosh(c); },
        mr);
}

Value csch(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::csch(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::csch(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::sinh(v); },
        [](const keel::c64 &c) { return keel::c64(1.0, 0.0) / keel::sinh(c); },
        mr);
}

Value coth(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::coth(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::coth(in, out, n); },
        [](keel::f64 v) { return keel::cosh(v) / keel::sinh(v); },
        [](const keel::c64 &c) { return keel::cosh(c) / keel::sinh(c); },
        mr);
}

Value secd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::secd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::secd(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::cosd(v); },
        [](const keel::c64 &c) { return keel::c64(1.0, 0.0) / keel::cos(c * keel::deg_to_rad(1.0)); },
        mr);
}

Value cscd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cscd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cscd(in, out, n); },
        [](keel::f64 v) { return 1.0 / keel::sind(v); },
        [](const keel::c64 &c) { return keel::c64(1.0, 0.0) / keel::sin(c * keel::deg_to_rad(1.0)); },
        mr);
}

Value cotd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::cotd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::cotd(in, out, n); },
        [](keel::f64 v) { return keel::cosd(v) / keel::sind(v); },
        [](const keel::c64 &c) { return keel::cos(c * keel::deg_to_rad(1.0)) / keel::sin(c * keel::deg_to_rad(1.0)); },
        mr);
}

Value asec(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_asec(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_asec(in, out, n); },
        inAsecDomain,
        [](keel::f64 v) { return keel::acos(1.0 / v); },
        asecRealToComplex,
        [](const keel::c64 &c) { return keel::acos(keel::c64(1.0, 0.0) / c); },
        mr);
}

Value acsc(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acsc(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acsc(in, out, n); },
        inAcscDomain,
        [](keel::f64 v) { return keel::asin(1.0 / v); },
        acscRealToComplex,
        [](const keel::c64 &c) { return keel::asin(keel::c64(1.0, 0.0) / c); },
        mr);
}

Value acot(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::acot(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::acot(in, out, n); },
        [](keel::f64 v) { return keel::atan(1.0 / v); },
        [](const keel::c64 &c) { return keel::atan(keel::c64(1.0, 0.0) / c); },
        mr);
}

Value asech(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_asech(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_asech(in, out, n); },
        inAsechDomain,
        [](keel::f64 v) { return keel::acosh(1.0 / v); },
        asechRealToComplex,
        [](const keel::c64 &c) { return keel::acosh(keel::c64(1.0, 0.0) / c); },
        mr);
}

Value acsch(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::acsch(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::acsch(in, out, n); },
        [](keel::f64 v) { return keel::asinh(1.0 / v); },
        [](const keel::c64 &c) { return keel::asinh(keel::c64(1.0, 0.0) / c); },
        mr);
}

Value acoth(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { return keel::vmath::try_acoth(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { return keel::vmath::try_acoth(in, out, n); },
        inAcothDomain,
        [](keel::f64 v) { return keel::atanh(1.0 / v); },
        acothRealToComplex,
        [](const keel::c64 &c) { return keel::atanh(keel::c64(1.0, 0.0) / c); },
        mr);
}

Value asecd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) {
            if (!keel::all_of(keel::ArrayRef<keel::f32>(in, n),
                              [](keel::f32 v) { return inAsecDomain(keel::as<keel::f64>(v)); }))
                return false;
            keel::vmath::asecd(in, out, n);
            return true;
        },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) {
            if (!keel::all_of(keel::ArrayRef<keel::f64>(in, n), inAsecDomain))
                return false;
            keel::vmath::asecd(in, out, n);
            return true;
        },
        inAsecDomain,
        [](keel::f64 v) { return keel::acosd(1.0 / v); },
        [](keel::f64 v) { return asecRealToComplex(v) * keel::rad_to_deg(1.0); },
        [](const keel::c64 &c) { return keel::acos(keel::c64(1.0, 0.0) / c) * keel::rad_to_deg(1.0); },
        mr);
}

Value acscd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTryDomainUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) {
            if (!keel::all_of(keel::ArrayRef<keel::f32>(in, n),
                              [](keel::f32 v) { return inAcscDomain(keel::as<keel::f64>(v)); }))
                return false;
            keel::vmath::acscd(in, out, n);
            return true;
        },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) {
            if (!keel::all_of(keel::ArrayRef<keel::f64>(in, n), inAcscDomain))
                return false;
            keel::vmath::acscd(in, out, n);
            return true;
        },
        inAcscDomain,
        [](keel::f64 v) { return keel::asind(1.0 / v); },
        [](keel::f64 v) { return acscRealToComplex(v) * keel::rad_to_deg(1.0); },
        [](const keel::c64 &c) { return keel::asin(keel::c64(1.0, 0.0) / c) * keel::rad_to_deg(1.0); },
        mr);
}

Value acotd(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::acotd(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::acotd(in, out, n); },
        [](keel::f64 v) { return keel::atand(1.0 / v); },
        [](const keel::c64 &c) { return keel::atan(keel::c64(1.0, 0.0) / c) * keel::rad_to_deg(1.0); },
        mr);
}

Value deg2rad(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::deg_to_rad(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::deg_to_rad(in, out, n); },
        [](keel::f64 v) { return keel::deg_to_rad(v); },
        [](const keel::c64 &c) { return c * keel::deg_to_rad(1.0); },
        mr);
}

Value rad2deg(const Value &x, Value *hint, keel::Allocator *mr)
{
    return elfun_detail::dispatchTotalUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::rad_to_deg(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::rad_to_deg(in, out, n); },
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
