// PRIVATE (src-level) internal helpers for rounding TieBreaker and digits modes.
// Never part of the public <numkit/math.hpp> API.
#pragma once

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

#include "elfun_dispatch.hpp"

namespace numkit::math::detail {

inline keel::RoundTieMode parseRoundTieMode(const Value &v)
{
    if (!v.isText())
        throw Error("round: 'TieBreaker' value must be text.",
                    0, 0, "round", "", "numkit:round:badTieBreaker");
    const keel::String s = v.toString();
    const keel::StringRef sr(s);
    if (sr.equals_ignore_ascii_case("fromzero"))  return keel::RoundTieMode::FromZero;
    if (sr.equals_ignore_ascii_case("even"))      return keel::RoundTieMode::Even;
    if (sr.equals_ignore_ascii_case("tozero"))    return keel::RoundTieMode::ToZero;
    if (sr.equals_ignore_ascii_case("plusinf"))   return keel::RoundTieMode::PlusInf;
    if (sr.equals_ignore_ascii_case("minusinf"))  return keel::RoundTieMode::MinusInf;
    throw Error(keel::format("round: unrecognized TieBreaker '{}'.", s.as_ref()),
                0, 0, "round", "", "numkit:round:badTieBreaker");
}

template <typename T>
inline void runRoundTieOrDigits(const T *src, T *dst, keel::usize n,
                                bool hasDigits, keel::i32 digits,
                                bool significant, keel::RoundTieMode mode) noexcept
{
    if (n == 0u) return;
    if (hasDigits)
        keel::vmath::round_digits_tie(src, dst, n, digits, significant, mode);
    else
        keel::vmath::round_tie(src, dst, n, mode);
}

inline Value roundWithOptions(const Value &x, bool hasDigits, keel::i32 digits,
                              bool significant, keel::RoundTieMode mode, keel::Allocator *mr)
{
    if (isIntegerType(x.type())) {
        if (!hasDigits || (!significant && digits >= 0))
            return copyIntegerSameClass(x, mr);
        if (x.isScalar()) {
            const keel::f64 rounded = keel::round_digits_tie(x.toScalar(), digits, significant, mode);
            return numkit::coerce::convertSaturateRound(Value::scalar(rounded, mr), x.type(), mr);
        }
        Value d = numkit::coerce::toDoubleValue(x, mr);
        runRoundTieOrDigits(d.data<keel::f64>(), d.dataMut<keel::f64>(), d.numel(), true, digits, significant, mode);
        return numkit::coerce::convertSaturateRound(d, x.type(), mr);
    }
    if (x.isComplex()) {
        if (x.type() == ValueType::COMPLEX_SINGLE) {
            Value r = elfun_detail::allocOrSteal(x, ValueType::COMPLEX_SINGLE, nullptr, mr);
            runRoundTieOrDigits(x.data<keel::c32>(), r.dataMut<keel::c32>(), r.numel(),
                                hasDigits, digits, significant, mode);
            return elfun_detail::finishComplexResult(keel::move(r), mr);
        }
        if (x.isScalar()) {
            const keel::c64 z = numkit::coerce::toComplex(x);
            keel::c64 out{};
            runRoundTieOrDigits(&z, &out, 1u, hasDigits, digits, significant, mode);
            return numkit::coerce::narrowComplex(Value::complexScalar(out, mr), mr);
        }
        Value r = elfun_detail::allocOrSteal(x, ValueType::COMPLEX, nullptr, mr);
        runRoundTieOrDigits(x.data<keel::c64>(), r.dataMut<keel::c64>(), r.numel(),
                            hasDigits, digits, significant, mode);
        return elfun_detail::finishComplexResult(keel::move(r), mr);
    }
    if (x.isSparse()) {
        if (!hasDigits && mode == keel::RoundTieMode::FromZero)
            return numkit::sparseUnary(x, numkit::SparseUnaryOp::ROUND, mr);
        Value r = toFull(x, mr);
        runRoundTieOrDigits(r.data<keel::f64>(), r.dataMut<keel::f64>(), r.numel(),
                            hasDigits, digits, significant, mode);
        return r;
    }
    if (x.type() == ValueType::SINGLE) {
        Value r = elfun_detail::allocOrSteal(x, ValueType::SINGLE, nullptr, mr);
        runRoundTieOrDigits(x.data<keel::f32>(), r.dataMut<keel::f32>(), r.numel(),
                            hasDigits, digits, significant, mode);
        return r;
    }
    if (x.isScalar()) {
        const keel::f64 v = x.toScalar();
        return Value::scalar(
            hasDigits ? keel::round_digits_tie(v, digits, significant, mode) : keel::round_tie(v, mode),
            mr);
    }
    Value r = elfun_detail::allocOrSteal(x, ValueType::DOUBLE, nullptr, mr);
    const keel::usize n = r.numel();
    if (n == 0u) return r;
    if (x.type() == ValueType::DOUBLE) {
        runRoundTieOrDigits(x.data<keel::f64>(), r.dataMut<keel::f64>(), n, hasDigits, digits, significant, mode);
    } else {
        keel::f64 *dst = r.dataMut<keel::f64>();
        numkit::coerce::copyAsDouble(x, dst);
        runRoundTieOrDigits(dst, dst, n, hasDigits, digits, significant, mode);
    }
    return r;
}

} // namespace numkit::math::detail
