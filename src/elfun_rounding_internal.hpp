// PRIVATE (src-level) internal helpers for rounding TieBreaker and digits modes.
// Never part of the public <numkit/math.hpp> API.
#pragma once

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

#include "elfun_dispatch.hpp"

namespace numkit::math::detail {

enum class RoundTieMode : keel::u8 { FromZero = 0, Even, ToZero, PlusInf, MinusInf };

inline RoundTieMode parseRoundTieMode(const Value &v)
{
    if (!v.isText())
        throw Error("round: 'TieBreaker' value must be text.",
                    0, 0, "round", "", "numkit:round:badTieBreaker");
    const keel::String s = v.toString();
    const keel::StringRef sr(s);
    if (sr.equals_ignore_ascii_case("fromzero"))  return RoundTieMode::FromZero;
    if (sr.equals_ignore_ascii_case("even"))      return RoundTieMode::Even;
    if (sr.equals_ignore_ascii_case("tozero"))    return RoundTieMode::ToZero;
    if (sr.equals_ignore_ascii_case("plusinf"))   return RoundTieMode::PlusInf;
    if (sr.equals_ignore_ascii_case("minusinf"))  return RoundTieMode::MinusInf;
    throw Error(keel::format("round: unrecognized TieBreaker '{}'.", s.as_ref()),
                0, 0, "round", "", "numkit:round:badTieBreaker");
}

inline keel::f64 roundScalarTie(keel::f64 v, RoundTieMode mode) noexcept
{
    if (!keel::is_finite(v) || v == 0.0 || keel::abs(v) >= 4503599627370496.0)
        return v;
    if (mode == RoundTieMode::FromZero)
        return keel::round(v);

    const keel::f64 t = keel::trunc(v);
    const keel::f64 af = keel::abs(v - t);
    if (af > 0.5)
        return t + keel::copysign(1.0, v);
    if (af < 0.5)
        return t;

    switch (mode) {
    case RoundTieMode::FromZero:
        return t + keel::copysign(1.0, v);
    case RoundTieMode::ToZero:
        return t;
    case RoundTieMode::PlusInf:
        return (v > 0.0) ? (t + 1.0) : (t == 0.0 ? 0.0 : t);
    case RoundTieMode::MinusInf:
        return (v < 0.0) ? (t - 1.0) : (t == 0.0 ? 0.0 : t);
    case RoundTieMode::Even: {
        const keel::f64 ae = keel::fmod(keel::abs(t), 2.0);
        if (ae == 0.0)
            return (t == 0.0) ? 0.0 : t;
        return t + keel::copysign(1.0, v);
    }
    }
    return keel::round(v);
}

inline keel::f64 roundNScalarTie(keel::f64 v, keel::i32 n, bool significant, RoundTieMode mode) noexcept
{
    if (!keel::is_finite(v))
        return v;
    if (v == 0.0)
        return significant ? 0.0 : v;
    const keel::i32 digits = significant
        ? (n - keel::as<keel::i32>(keel::floor(keel::log10(keel::abs(v)))) - 1)
        : n;
    if (digits == 0)
        return roundScalarTie(v, mode);
    if (digits > 0) {
        const keel::f64 f = keel::pow(10.0, digits);
        return roundScalarTie(v * f, mode) / f;
    }
    const keel::f64 f = keel::pow(10.0, -digits);
    return roundScalarTie(v / f, mode) * f;
}

inline Value roundWithOptions(const Value &x, bool hasDigits, keel::i32 digits,
                              bool significant, RoundTieMode mode, keel::Allocator *mr)
{
    auto scalarOp = [hasDigits, digits, significant, mode](keel::f64 v) {
        return hasDigits ? roundNScalarTie(v, digits, significant, mode) : roundScalarTie(v, mode);
    };
    if (isIntegerType(x.type())) {
        if (!hasDigits || (!significant && digits >= 0))
            return copyIntegerSameClass(x, mr);
        Value d = unaryDouble(toDoubleArray(x, mr), scalarOp, mr);
        return Value::convertSaturateRound(d, x.type(), mr);
    }
    if (x.isComplex()) {
        return elfun_detail::dispatchComplexScalarLoop(
            x, nullptr,
            [&](const keel::c64 &z) { return keel::c64(scalarOp(z.real()), scalarOp(z.imag())); },
            mr);
    }
    const bool isSingle = (x.type() == ValueType::SINGLE);
    if (x.isSparse()) {
        if (!hasDigits && mode == RoundTieMode::FromZero)
            return numkit::sparseUnary(x, numkit::SparseUnaryOp::ROUND, mr);
        return unaryDouble(x.toFull(mr), scalarOp, mr);
    }
    Value res = unaryDouble(x, scalarOp, mr);
    return isSingle ? numkit::narrowDoubleToSingle(res, mr) : res;
}

} // namespace numkit::math::detail
