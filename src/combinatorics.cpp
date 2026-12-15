// src/combinatorics.cpp
//
// Combinatorics, number theory, and sparse/graph permutation functions in numkit::math.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <stem/specfun.h>

#include "combinatorics_internal.hpp"
#include "math_specfun_internal.hpp"

namespace numkit::math {

Value factor(const Value &n, keel::Allocator *mr)
{
    detail::msValidateReal(n, "factor", "n", 1);
    const ValueType targetType = n.type();
    const keel::f64 nv = argcheck::expectedReal(n, 1, "n", "factor");
    if (!keel::is_finite(nv) || nv < 0.0 || nv != keel::floor(nv)
        || nv > keel::as<keel::f64>(keel::Limits<keel::u64>::kMax)) {
        throw Error("factor: argument must be a non-negative integer scalar.",
                    0, 0, "factor", "", "numkit:factor:badArg");
    }
    const keel::u64 u = keel::as<keel::u64>(nv);
    if (u == 0u) return detail::mcCastOutputClass(Value::scalar(0.0, mr), targetType, mr);
    if (u == 1u) return detail::mcCastOutputClass(Value::scalar(1.0, mr), targetType, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto factorsRes = stem::specfun::factor_u64(u, scratch.allocator());
    return detail::mcCastOutputClass(
        fromVector(factorsRes->as_ref(), true, ValueType::DOUBLE, mr), targetType, mr);
}

Value factorial(const Value &n, keel::Allocator *mr)
{
    if (n.isComplex()) {
        throw Error("factorial: complex inputs are not supported.",
                    0, 0, "factorial", "", "numkit:factorial:complex");
    }
    detail::msValidateReal(n, "factorial", "N", 1);
    const bool wantSingle = (n.type() == ValueType::SINGLE);
    if (n.isEmpty()) {
        return Value::forDims(n.dims(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    }
    Value out = Value::forDimsUninit(n.dims(), ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> nv = coerce::viewDouble(n, scratch);
    if (!stem::specfun::try_factorial_batch(
            nv, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n.numel()))) {
        throw Error("factorial: entries must be non-negative integers.",
                    0, 0, "factorial", "", "numkit:factorial:badArg");
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

void gcd(const Value &a, const Value &b, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const ValueType rt = detail::mcPickIntMathType(a, b, "gcd");
    Dims outD;
    detail::msBroadcastShape(a.dims(), b.dims(), outD, "gcd");
    if (outs.empty()) return;

    if (outs.size() == 1u) {
        if (outD.numel() == 0u) {
            outs[0] = Value::forDims(outD, rt, mr);
            return;
        }
        if (rt == ValueType::DOUBLE) {
            outs[0] = detail::mcRunIntGcdOrLcm<keel::f64>(a, b, rt, outD, false, "gcd", mr);
            return;
        }
        outs[0] = detail::mcDispatchIntType(rt, [&](auto tag) {
            return detail::mcRunIntGcdOrLcm<decltype(tag)>(a, b, rt, outD, false, "gcd", mr);
        });
        return;
    }

    if (isUnsignedIntegerType(rt)) {
        throw Error("gcd: multi-output Bezout coefficients require signed integer or double inputs.",
                    0, 0, "gcd", "", "numkit:gcd:unsupportedType");
    }
    if (outD.numel() == 0u) {
        outs[0] = Value::forDims(outD, rt, mr);
        outs[1] = Value::forDims(outD, rt, mr);
        if (outs.size() >= 3u) outs[2] = Value::forDims(outD, rt, mr);
        return;
    }
    if (rt == ValueType::DOUBLE) {
        detail::mcRunExtGcd<keel::f64>(a, b, ValueType::DOUBLE, outD, outs, mr);
        return;
    }
    detail::mcDispatchIntType(rt, [&](auto tag) {
        using T = decltype(tag);
        if constexpr (!keel::IsUnsigned<T>) {
            detail::mcRunExtGcd<T>(a, b, rt, outD, outs, mr);
        }
    });
}

Value isprime(const Value &x, keel::Allocator *mr)
{
    if (x.isComplex()) {
        throw Error("isprime: complex inputs are not supported.",
                    0, 0, "isprime", "", "numkit:isprime:complex");
    }
    detail::msValidateReal(x, "isprime", "X", 1);
    if (x.isEmpty()) return Value::forDims(x.dims(), ValueType::LOGICAL, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    detail::mcValidateNonNegIntArray(x, "isprime", scratch);
    if (x.isScalar()) {
        keel::u8 flag = 0u;
        const keel::f64 sv = x.toScalar();
        stem::specfun::is_prime_f64_batch({&sv, 1u}, {&flag, 1u});
        return Value::logicalScalar(flag != 0u, mr);
    }
    Value out = Value::forDimsUninit(x.dims(), ValueType::LOGICAL, mr);
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    stem::specfun::is_prime_f64_batch(xv, keel::MutArrayRef<keel::u8>(out.logicalSpanMut().data(), x.numel()));
    return out;
}

Value lcm(const Value &a, const Value &b, keel::Allocator *mr)
{
    const ValueType rt = detail::mcPickIntMathType(a, b, "lcm");
    Dims outD;
    detail::msBroadcastShape(a.dims(), b.dims(), outD, "lcm");
    if (outD.numel() == 0u) return Value::forDims(outD, rt, mr);
    if (rt == ValueType::DOUBLE) {
        return detail::mcRunIntGcdOrLcm<keel::f64>(a, b, rt, outD, true, "lcm", mr);
    }
    return detail::mcDispatchIntType(rt, [&](auto tag) {
        return detail::mcRunIntGcdOrLcm<decltype(tag)>(a, b, rt, outD, true, "lcm", mr);
    });
}

Value nchoosek(const Value &vOrN, const Value &k, keel::Allocator *mr)
{
    detail::msValidateReal(vOrN, "nchoosek", "v", 1);
    const keel::f64 kv = argcheck::expectedReal(k, 2, "k", "nchoosek");
    if (!keel::is_finite(kv) || kv < 0.0 || kv != keel::floor(kv)) {
        throw Error("nchoosek: K must be a non-negative integer.",
                    0, 0, "nchoosek", "", "numkit:nchoosek:badArg");
    }
    if (!vOrN.isChar() && vOrN.isScalar()) {
        const keel::f64 nv = argcheck::expectedReal(vOrN, 1, "n", "nchoosek");
        if (!keel::is_finite(nv) || nv < 0.0 || nv != keel::floor(nv)) {
            throw Error("nchoosek: arguments must be non-negative integers.",
                        0, 0, "nchoosek", "", "numkit:nchoosek:badArg");
        }
        if (kv > nv) {
            throw Error("nchoosek: k must satisfy 0 <= k <= n.",
                        0, 0, "nchoosek", "", "numkit:nchoosek:kTooLarge");
        }
        return Value::scalar(
            stem::specfun::nchoosek(keel::as<keel::u64>(nv), keel::as<keel::u64>(kv)), mr);
    }

    if (!vOrN.isEmpty() && !vOrN.dims().isVector()) {
        throw Error("nchoosek: first argument must be a scalar or vector.",
                    0, 0, "nchoosek", "", "numkit:nchoosek:notVector");
    }
    const keel::usize n = vOrN.numel();
    if (kv > keel::as<keel::f64>(n)) {
        throw Error("nchoosek: K must satisfy 0 <= K <= numel(V).",
                    0, 0, "nchoosek", "", "numkit:nchoosek:kTooLarge");
    }
    const keel::usize ku = keel::as<keel::usize>(kv);
    if (ku == 0u) return detail::mcGatherTypedRows(vOrN, {}, 1u, 0u, mr);

    const auto rowRes = stem::specfun::nchoosek_row_count(n, ku);
    if (!rowRes) {
        throw Error("nchoosek: result size exceeds supported range.",
                    0, 0, "nchoosek", "", "numkit:nchoosek:tooLarge");
    }
    const keel::usize R = *rowRes;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> idxBuf(R * ku, scratch.allocator());
    const keel::MutMatRef<keel::usize> idxMut(idxBuf.as_mut_ref(), R, ku);
    keel::discard(stem::specfun::nchoosek_index_table(n, ku, idxMut, scratch.allocator()));
    return detail::mcGatherTypedRows(
        vOrN, keel::MatRef<keel::usize>(idxBuf.as_ref(), R, ku), R, ku, mr);
}

Value perms(const Value &v, keel::Allocator *mr)
{
    if (v.isComplex()) {
        throw Error("perms: complex inputs are not supported.",
                    0, 0, "perms", "", "numkit:perms:complex");
    }
    detail::msValidateReal(v, "perms", "v", 1);
    if (v.isEmpty()) return detail::mcGatherTypedRows(v, {}, 1u, 0u, mr);
    const keel::usize n = v.numel();
    if (n > stem::specfun::kPermsMaxN) {
        throw Error("perms: numel(v) > 11 is not supported (n! is too large).",
                    0, 0, "perms", "", "numkit:perms:tooLarge");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize totalRows = keel::as<keel::usize>(stem::specfun::factorial_u64(n));
    keel::Array<keel::usize> idxBuf(totalRows * n, scratch.allocator());
    const keel::MutMatRef<keel::usize> idxMut(idxBuf.as_mut_ref(), totalRows, n);
    keel::discard(stem::specfun::perms_index_table(n, idxMut, scratch.allocator()));
    return detail::mcGatherTypedRows(
        v, keel::MatRef<keel::usize>(idxBuf.as_ref(), totalRows, n), totalRows, n, mr);
}

Value primes(const Value &n, keel::Allocator *mr)
{
    detail::msValidateReal(n, "primes", "n", 1);
    const bool wantSingle = (n.type() == ValueType::SINGLE);
    const keel::f64 nv = argcheck::expectedReal(n, 1, "n", "primes");
    if (!keel::is_finite(nv) || nv < 2.0) {
        return Value::matrix(1u, 0u, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    }
    const keel::u64 N = keel::as<keel::u64>(keel::floor(nv));
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u64> ps = stem::specfun::primes_up_to(N, scratch.allocator());
    return numkit::coerce::narrowDoubleToSingleIf(
        fromVector(ps.as_ref(), true, ValueType::DOUBLE, mr), wantSingle, mr);
}

Value colperm(const Value &s, keel::Allocator *mr)
{
    argcheck::require(s, "colperm", "S", 1, argcheck::kNumericLogicalChar, argcheck::Attr::None);
    const auto &d = s.dims();
    if (d.ndim() > 2) {
        throw Error("colperm: input must be 2-D.", 0, 0, "colperm", "", "numkit:colperm:rank");
    }
    const keel::usize rows = d.rows();
    const keel::usize cols = d.cols();
    if (cols == 0u) return Value::matrix(1u, 0u, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> order(cols, scratch.allocator());
    if (s.isComplex()) {
        keel::discard(stem::specfun::colperm_order(
            keel::MatRef<keel::c64>(coerce::viewComplex(s, scratch), rows, cols),
            order.as_mut_ref(), scratch.allocator()));
    } else {
        const keel::ArrayRef<keel::f64> sv = coerce::viewDouble(s, scratch);
        keel::discard(stem::specfun::colperm_order(
            keel::MatRef<keel::f64>(sv, rows, cols), order.as_mut_ref(), scratch.allocator()));
    }
    return fromIndices0Based(order.as_ref(), true, mr);
}

Value symrcm(const Value &s, keel::Allocator *mr)
{
    argcheck::require(s, "symrcm", "S", 1, argcheck::kNumericLogicalChar, argcheck::Attr::None);
    const auto &d = s.dims();
    if (d.ndim() != 2 || d.rows() != d.cols()) {
        throw Error("symrcm: S must be a square 2-D matrix.",
                    0, 0, "symrcm", "", "numkit:symrcm:notSquare");
    }
    const keel::usize n = d.rows();
    if (n == 0u) return Value::matrix(1u, 0u, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> order(n, scratch.allocator());
    if (s.isComplex()) {
        keel::discard(stem::specfun::symrcm_order(
            keel::MatRef<keel::c64>(coerce::viewComplex(s, scratch), n, n),
            order.as_mut_ref(), scratch.allocator()));
    } else {
        const keel::ArrayRef<keel::f64> sd = coerce::viewDouble(s, scratch);
        keel::discard(stem::specfun::symrcm_order(
            keel::MatRef<keel::f64>(sd, n, n), order.as_mut_ref(), scratch.allocator()));
    }
    return fromIndices0Based(order.as_ref(), true, mr);
}

} // namespace numkit::math
