// src/specfun.cpp
//
// Special mathematical functions in numkit::math delegating to stem::specfun.

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/value/value.hpp>
#include <stem/specfun.h>

#include "math_specfun_internal.hpp"

namespace numkit::math {

void airy(const Value &kOrZ, const Value &z, const Value &scale,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 k = 0;
    const Value *zPtr = &kOrZ;
    bool doScale = false;
    if (!z.isUnset()) {
        k = argcheck::expectedOneOf(
            argcheck::expectedReal(kOrZ, 1, "k", "airy"), {0, 1, 2, 3}, 1, "k", "airy");
        zPtr = &z;
        doScale = detail::msParseScaleFlag(scale, 3, "airy");
    }
    detail::msEmitWithIerr(detail::msEvalAiry(*zPtr, k, doScale, mr), outs, mr);
}

void besselh(const Value &nu, const Value &kOrZ, const Value &z, const Value &scale,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 k = 1;
    const Value *zPtr = &kOrZ;
    bool doScale = false;
    if (!z.isUnset()) {
        k = argcheck::expectedOneOf(
            argcheck::expectedReal(kOrZ, 2, "k", "besselh"), {1, 2}, 2, "k", "besselh");
        zPtr = &z;
        doScale = detail::msParseScaleFlag(scale, 4, "besselh");
    }
    const stem::specfun::HankelKind hk = (k == 1)
        ? stem::specfun::HankelKind::First
        : stem::specfun::HankelKind::Second;
    Value w = detail::msBroadcastBinary<true>(
        nu, *zPtr, "besselh", "nu", "Z",
        [hk, doScale](keel::f64 n, keel::f64 xv) {
            return stem::specfun::besselh(n, xv, hk, doScale);
        },
        mr);
    detail::msEmitWithIerr(keel::move(w), outs, mr);
}

void besseli(const Value &nu, const Value &z, const Value &scale,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool doScale = detail::msParseScaleFlag(scale, 3, "besseli");
    Value w = detail::msBroadcastBinary(
        nu, z, "besseli", "nu", "Z",
        [doScale](keel::f64 n, keel::f64 xv) { return stem::specfun::besseli(n, xv, doScale); },
        mr);
    detail::msEmitWithIerr(keel::move(w), outs, mr);
}

void besselj(const Value &nu, const Value &z, const Value &scale,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool doScale = detail::msParseScaleFlag(scale, 3, "besselj");
    Value w = detail::msBroadcastBinary(
        nu, z, "besselj", "nu", "Z",
        [doScale](keel::f64 n, keel::f64 xv) { return stem::specfun::besselj(n, xv, doScale); },
        mr);
    detail::msEmitWithIerr(keel::move(w), outs, mr);
}

void besselk(const Value &nu, const Value &z, const Value &scale,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool doScale = detail::msParseScaleFlag(scale, 3, "besselk");
    Value w = detail::msBroadcastBinary(
        nu, z, "besselk", "nu", "Z",
        [doScale](keel::f64 n, keel::f64 xv) { return stem::specfun::besselk(n, xv, doScale); },
        mr);
    detail::msEmitWithIerr(keel::move(w), outs, mr);
}

void bessely(const Value &nu, const Value &z, const Value &scale,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool doScale = detail::msParseScaleFlag(scale, 3, "bessely");
    Value w = detail::msBroadcastBinary(
        nu, z, "bessely", "nu", "Z",
        [doScale](keel::f64 n, keel::f64 xv) { return stem::specfun::bessely(n, xv, doScale); },
        mr);
    detail::msEmitWithIerr(keel::move(w), outs, mr);
}

Value beta(const Value &z, const Value &w, keel::Allocator *mr)
{
    return detail::msBroadcastBinary(
        z, w, "beta", "Z", "W",
        [](keel::f64 zz, keel::f64 ww) { return stem::specfun::beta(zz, ww); },
        mr);
}

Value betaln(const Value &z, const Value &w, keel::Allocator *mr)
{
    return detail::msBroadcastBinary(
        z, w, "betaln", "Z", "W",
        [](keel::f64 zz, keel::f64 ww) { return stem::specfun::betaln(zz, ww); },
        mr);
}

Value betainc(const Value &x, const Value &z, const Value &w, const Value &tail, keel::Allocator *mr)
{
    const keel::usize tailIdx = detail::msParseTail(tail, 4, "betainc", false);
    if (tailIdx == 1u) {
        return detail::msBroadcastTernary(
            x, z, w, "betainc", "X", "Z", "W",
            [](keel::f64 xi, keel::f64 zi, keel::f64 wi) { return stem::specfun::betainc_upper(xi, zi, wi); },
            mr);
    }
    return detail::msBroadcastTernary(
        x, z, w, "betainc", "X", "Z", "W",
        [](keel::f64 xi, keel::f64 zi, keel::f64 wi) { return stem::specfun::betainc(xi, zi, wi); },
        mr);
}

Value betaincinv(const Value &y, const Value &z, const Value &w, const Value &tail, keel::Allocator *mr)
{
    const keel::usize tailIdx = detail::msParseTail(tail, 4, "betaincinv", false);
    if (tailIdx == 1u) {
        return detail::msBroadcastTernary(
            y, z, w, "betaincinv", "Y", "Z", "W",
            [](keel::f64 yi, keel::f64 zi, keel::f64 wi) { return stem::specfun::betaincinv_upper(yi, zi, wi); },
            mr);
    }
    return detail::msBroadcastTernary(
        y, z, w, "betaincinv", "Y", "Z", "W",
        [](keel::f64 yi, keel::f64 zi, keel::f64 wi) { return stem::specfun::betaincinv(yi, zi, wi); },
        mr);
}

void ellipj(const Value &u, const Value &m, const Value &tol,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 tolVal = detail::msParseTol(tol, 3, "ellipj");
    if (outs.empty()) return;
    outs[0] = detail::msBroadcastBinary(
        u, m, "ellipj", "U", "M",
        [tolVal](keel::f64 ui, keel::f64 mi) { return stem::specfun::ellipj(ui, mi, tolVal).sn; },
        mr);
    if (outs.size() >= 2u) {
        outs[1] = detail::msBroadcastBinary(
            u, m, "ellipj", "U", "M",
            [tolVal](keel::f64 ui, keel::f64 mi) { return stem::specfun::ellipj(ui, mi, tolVal).cn; },
            mr);
    }
    if (outs.size() >= 3u) {
        outs[2] = detail::msBroadcastBinary(
            u, m, "ellipj", "U", "M",
            [tolVal](keel::f64 ui, keel::f64 mi) { return stem::specfun::ellipj(ui, mi, tolVal).dn; },
            mr);
    }
}

void ellipke(const Value &m, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 tolVal = detail::msParseTol(tol, 2, "ellipke");
    if (outs.empty()) return;
    outs[0] = detail::msMapRealUnary(
        m, "ellipke",
        [tolVal](keel::f64 v) { return stem::specfun::ellipke(v, tolVal).k; },
        mr);
    if (outs.size() >= 2u) {
        outs[1] = detail::msMapRealUnary(
            m, "ellipke",
            [tolVal](keel::f64 v) { return stem::specfun::ellipke(v, tolVal).e; },
            mr);
    }
}

Value erf(const Value &x, keel::Allocator *mr)
{
    return detail::msDispatchSimdUnary(
        x, "erf",
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { stem::specfun::erf(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { stem::specfun::erf(in, out, n); },
        [](keel::f64 v) { return stem::specfun::erf(v); },
        mr);
}

Value erfc(const Value &x, keel::Allocator *mr)
{
    return detail::msDispatchSimdUnary(
        x, "erfc",
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { stem::specfun::erfc(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { stem::specfun::erfc(in, out, n); },
        [](keel::f64 v) { return stem::specfun::erfc(v); },
        mr);
}

Value erfcx(const Value &x, keel::Allocator *mr)
{
    return detail::msDispatchSimdUnary(
        x, "erfcx",
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { stem::specfun::erfcx(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { stem::specfun::erfcx(in, out, n); },
        [](keel::f64 v) { return stem::specfun::erfcx(v); },
        mr);
}

Value erfinv(const Value &x, keel::Allocator *mr)
{
    return detail::msMapRealUnary(x, "erfinv", [](keel::f64 v) { return stem::specfun::erfinv(v); }, mr);
}

Value erfcinv(const Value &x, keel::Allocator *mr)
{
    return detail::msMapRealUnary(x, "erfcinv", [](keel::f64 v) { return stem::specfun::erfcinv(v); }, mr);
}

Value expint(const Value &x, keel::Allocator *mr)
{
    return detail::msMapRealUnary(x, "expint", [](keel::f64 v) { return stem::specfun::expint(v); }, mr);
}

Value gamma(const Value &x, keel::Allocator *mr)
{
    return detail::msDispatchSimdUnary(
        x, "gamma",
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { stem::specfun::gamma(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { stem::specfun::gamma(in, out, n); },
        [](keel::f64 v) { return stem::specfun::gamma(v); },
        mr);
}

Value gammaln(const Value &x, keel::Allocator *mr)
{
    return detail::msDispatchSimdUnary(
        x, "gammaln",
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { stem::specfun::gammaln(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { stem::specfun::gammaln(in, out, n); },
        [](keel::f64 v) { return stem::specfun::gammaln(v); },
        mr);
}

Value gammainc(const Value &x, const Value &a, const Value &tail, keel::Allocator *mr)
{
    const keel::usize tailIdx = detail::msParseTail(tail, 3, "gammainc", true);
    if (tailIdx == 1u) {
        return detail::msBroadcastBinary(
            x, a, "gammainc", "X", "A",
            [](keel::f64 xi, keel::f64 ai) { return stem::specfun::gammainc_upper(xi, ai); }, mr);
    }
    if (tailIdx == 2u) {
        return detail::msBroadcastBinary(
            x, a, "gammainc", "X", "A",
            [](keel::f64 xi, keel::f64 ai) { return stem::specfun::gammainc_scaledlower(xi, ai); }, mr);
    }
    if (tailIdx == 3u) {
        return detail::msBroadcastBinary(
            x, a, "gammainc", "X", "A",
            [](keel::f64 xi, keel::f64 ai) { return stem::specfun::gammainc_scaledupper(xi, ai); }, mr);
    }
    return detail::msBroadcastBinary(
        x, a, "gammainc", "X", "A",
        [](keel::f64 xi, keel::f64 ai) { return stem::specfun::gammainc(xi, ai); }, mr);
}

Value gammaincinv(const Value &y, const Value &a, const Value &tail, keel::Allocator *mr)
{
    const keel::usize tailIdx = detail::msParseTail(tail, 3, "gammaincinv", false);
    if (tailIdx == 1u) {
        return detail::msBroadcastBinary(
            y, a, "gammaincinv", "Y", "A",
            [](keel::f64 yi, keel::f64 ai) { return stem::specfun::gammaincinv_upper(yi, ai); }, mr);
    }
    return detail::msBroadcastBinary(
        y, a, "gammaincinv", "Y", "A",
        [](keel::f64 yi, keel::f64 ai) { return stem::specfun::gammaincinv(yi, ai); }, mr);
}

Value legendre(const Value &n, const Value &x, const Value &normalize, keel::Allocator *mr)
{
    const keel::f64 nv = argcheck::expectedReal(n, 1, "n", "legendre");
    const keel::i32 ni = argcheck::expectedInteger(nv, 1, "n", "legendre");
    argcheck::expectedNonNegative(nv, 1, "n", "legendre");
    stem::specfun::LegendreNorm norm = stem::specfun::LegendreNorm::Unnorm;
    if (!normalize.isUnset()) {
        const keel::usize idx = argcheck::expectedChoice(
            normalize, {"unnorm", "sch", "norm"}, 3, "normalize", "legendre");
        norm = keel::from_underlying<stem::specfun::LegendreNorm>(keel::as<keel::u8>(idx));
    }
    return detail::msEvalLegendre(ni, x, norm, mr);
}

Value psi(const Value &kOrX, const Value &x, keel::Allocator *mr)
{
    if (x.isUnset()) {
        return detail::msMapRealUnary(kOrX, "psi", [](keel::f64 v) { return stem::specfun::psi(v); }, mr);
    }
    const keel::f64 kv = argcheck::expectedReal(kOrX, 1, "k", "psi");
    const keel::i32 k = argcheck::expectedInteger(kv, 1, "k", "psi");
    argcheck::expectedNonNegative(kv, 1, "k", "psi");
    detail::msValidateReal(x, "psi", "X", 2);
    return numkit::mapUnaryDouble(
        x, [k](keel::f64 v) { return stem::specfun::psi(k, v); }, mr, true);
}

Value heaviside(const Value &x, keel::Allocator *mr)
{
    return detail::msMapRealUnary(x, "heaviside", [](keel::f64 v) { return stem::specfun::heaviside(v); }, mr);
}

Value sinint(const Value &x, keel::Allocator *mr)
{
    return detail::msMapRealUnary(x, "sinint", [](keel::f64 v) { return stem::specfun::sinint(v); }, mr);
}

Value cosint(const Value &x, keel::Allocator *mr)
{
    return detail::msEvalCosint(x, mr);
}

Value lambertw(const Value &kOrX, const Value &x, keel::Allocator *mr)
{
    if (x.isUnset()) {
        detail::msValidateReal(kOrX, "lambertw", "X", 1);
        return numkit::mapUnaryDouble(
            kOrX, [](keel::f64 v) { return stem::specfun::lambertw(v); }, mr, true);
    }
    const keel::i32 k = argcheck::expectedInteger(
        argcheck::expectedReal(kOrX, 1, "k", "lambertw"), 1, "k", "lambertw");
    detail::msValidateReal(x, "lambertw", "X", 2);
    return numkit::mapUnaryDouble(
        x, [k](keel::f64 v) { return stem::specfun::lambertw(k, v); }, mr, true);
}

} // namespace numkit::math
