// src/elfun_rounding.cpp
//
// Magnitude, sign, rounding (abs, floor, ceil, round, fix, sign, subplus).

#include <keel/algo.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

#include "elfun_dispatch.hpp"
#include "elfun_rounding_internal.hpp"
#include "math_elfun_internal.hpp"

namespace numkit::math {
namespace {

template <typename F32BatchFn, typename F64BatchFn, typename CxBatchFn,
          typename ScalarF64Fn, typename CxScalarFn>
Value roundLikeDispatchHint(const Value &x, Value *hint,
                            F32BatchFn f32Fn, F64BatchFn f64Fn, CxBatchFn cxBatchFn,
                            ScalarF64Fn scalarFn, CxScalarFn cxScalarFn, keel::Allocator *mr)
{
    if (isIntegerType(x.type()))
        return copyIntegerSameClass(x, mr);
    return elfun_detail::dispatchTotalSimdCxUnary(
        x, hint, f32Fn, f64Fn, cxBatchFn, scalarFn, cxScalarFn, mr);
}

} // namespace

Value abs(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::ABS, mr);
    if (isIntegerType(x.type()))
        return absIntegerSaturate(x, mr);

    if (x.type() == ValueType::COMPLEX_SINGLE) {
        Value r = elfun_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
        if (r.numel() > 0u)
            keel::vmath::abs<keel::c32>(x.data<keel::c32>(), r.dataMut<keel::f32>(), r.numel());
        return r;
    }
    if (x.type() == ValueType::COMPLEX) {
        if (x.isScalar())
            return Value::scalar(keel::abs(coerce::toComplex(x)), mr);
        Value r = elfun_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        if (r.numel() > 0u)
            keel::vmath::abs<keel::c64>(x.data<keel::c64>(), r.dataMut<keel::f64>(), r.numel());
        return r;
    }

    if (x.type() == ValueType::SINGLE) {
        Value r = elfun_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
        if (r.numel() > 0u)
            keel::vmath::abs(x.data<keel::f32>(), r.dataMut<keel::f32>(), r.numel());
        return r;
    }

    if (x.type() == ValueType::LOGICAL || x.type() == ValueType::CHAR) {
        Value r = elfun_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        const keel::usize n = r.numel();
        if (n == 0u)
            return r;
        keel::f64 *out = r.dataMut<keel::f64>();
        if (x.type() == ValueType::LOGICAL) {
            keel::vmath::logical_to_float<keel::f64>(x.logicalSpan().data(), out, n);
        } else {
            keel::transform(
                keel::ArrayRef<keel::u8>(reinterpret_cast<const keel::u8 *>(x.data<char>()), n),
                [](keel::u8 c) { return keel::as<keel::f64>(c); },
                keel::MutArrayRef<keel::f64>(out, n));
        }
        return r;
    }

    if (x.isScalar())
        return Value::scalar(keel::abs(x.toScalar()), mr);

    Value r = elfun_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    if (r.numel() > 0u)
        keel::vmath::abs(x.data<keel::f64>(), r.dataMut<keel::f64>(), r.numel());
    return r;
}

Value floor(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::FLOOR, mr);
    return roundLikeDispatchHint(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::floor(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::floor(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::floor(in, out, n); },
        [](keel::f64 v) { return keel::floor(v); },
        [](const keel::c64 &z) { return keel::c64(keel::floor(z.real()), keel::floor(z.imag())); },
        mr);
}

Value ceil(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::CEIL, mr);
    return roundLikeDispatchHint(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::ceil(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::ceil(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::ceil(in, out, n); },
        [](keel::f64 v) { return keel::ceil(v); },
        [](const keel::c64 &z) { return keel::c64(keel::ceil(z.real()), keel::ceil(z.imag())); },
        mr);
}

Value round(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::ROUND, mr);
    return roundLikeDispatchHint(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::round(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::round(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::round(in, out, n); },
        [](keel::f64 v) { return keel::round(v); },
        [](const keel::c64 &z) { return keel::c64(keel::round(z.real()), keel::round(z.imag())); },
        mr);
}

Value fix(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::FIX, mr);
    return roundLikeDispatchHint(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::trunc(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::trunc(in, out, n); },
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::trunc(in, out, n); },
        [](keel::f64 v) { return keel::trunc(v); },
        [](const keel::c64 &z) { return keel::c64(keel::trunc(z.real()), keel::trunc(z.imag())); },
        mr);
}

Value roundN(const Value &x, keel::i32 n, bool significant, keel::Allocator *mr)
{
    return detail::roundWithOptions(x, true, n, significant, keel::RoundTieMode::FromZero, mr);
}

Value round(const Value &x, const Value &n, const Value &type, keel::Allocator *mr)
{
    if (n.isUnset() && type.isUnset())
        return round(x, nullptr, mr);
    if (!n.isUnset() && n.isEmpty() && type.isUnset())
        return round(x, nullptr, mr);
    const keel::i32 digits = argcheck::expectedInteger(
        argcheck::expectedReal(n, 2u, "digits", "round"), 2u, "digits", "round");
    bool significant = false;
    if (!type.isUnset() && type.isText()) {
        keel::String s = type.toString();
        s.to_ascii_lower_in_place();
        if      (s == "significant") significant = true;
        else if (s == "decimals")    significant = false;
        else
            throw Error("round: type must be 'decimals' or 'significant'",
                         0, 0, "round", "", "numkit:round:badType");
    } else if (!type.isUnset()) {
        throw Error("round: type must be 'decimals' or 'significant'",
                    0, 0, "round", "", "numkit:round:badType");
    }
    if (significant && digits < 1)
        throw Error("round: N must be >= 1 for 'significant'",
                     0, 0, "round", "", "numkit:round:badN");
    return roundN(x, digits, significant, mr);
}

Value round(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.empty())
        return round(x, nullptr, mr);

    bool hasDigits = false;
    keel::i32 digits = 0;
    bool significant = false;
    keel::RoundTieMode mode = keel::RoundTieMode::FromZero;

    keel::usize idx = 0u;
    if (!opts[idx].isText()) {
        if (!opts[idx].isEmpty()) {
            hasDigits = true;
            digits = argcheck::expectedInteger(
                argcheck::expectedReal(opts[idx], 2u, "digits", "round"), 2u, "digits", "round");
        }
        ++idx;
    }

    if (hasDigits && idx < opts.size()) {
        if (!opts[idx].isText())
            throw Error("round: type must be 'decimals' or 'significant'",
                        0, 0, "round", "", "numkit:round:badType");
        const keel::String flag = opts[idx].toString();
        const keel::StringRef fr(flag);
        if (!fr.equals_ignore_ascii_case("TieBreaker")) {
            if (fr.equals_ignore_ascii_case("significant"))      significant = true;
            else if (fr.equals_ignore_ascii_case("decimals"))  significant = false;
            else
                throw Error("round: type must be 'decimals' or 'significant'",
                            0, 0, "round", "", "numkit:round:badType");
            ++idx;
        }
    }

    if (significant && digits < 1)
        throw Error("round: N must be >= 1 for 'significant'",
                    0, 0, "round", "", "numkit:round:badN");

    static constexpr keel::StringRef kNvNames[] = {"TieBreaker"};
    argcheck::forEachNvPair<keel::StringRef>(
        opts, idx, kNvNames, "round", "numkit:round:badOption",
        [&](keel::usize, const Value &v) { mode = detail::parseRoundTieMode(v); });

    if (!hasDigits && mode == keel::RoundTieMode::FromZero)
        return round(x, nullptr, mr);
    return detail::roundWithOptions(x, hasDigits, digits, significant, mode, mr);
}

Value sign(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::SIGN, mr);
    auto signOp = [](keel::f64 v) {
        return keel::is_nan(v) ? v : (v > 0.0) ? 1.0 : (v < 0.0 ? -1.0 : 0.0);
    };
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        Value out = elfun_detail::allocOrSteal(x, ValueType::COMPLEX_SINGLE, hint, mr);
        if (out.numel() > 0u)
            keel::vmath::sign<keel::c32>(x.data<keel::c32>(), out.dataMut<keel::c32>(), out.numel());
        return out;
    }
    if (x.type() == ValueType::COMPLEX) {
        if (x.isScalar()) {
            const keel::c64 z = coerce::toComplex(x);
            const keel::f64 m = keel::abs(z);
            return Value::complexScalar(m == 0.0 ? keel::c64(0.0, 0.0) : z / m, mr);
        }
        Value out = elfun_detail::allocOrSteal(x, ValueType::COMPLEX, hint, mr);
        if (out.numel() > 0u)
            keel::vmath::sign<keel::c64>(x.data<keel::c64>(), out.dataMut<keel::c64>(), out.numel());
        return out;
    }
    if (isIntegerType(x.type())) {
        Value d = unaryDouble(coerce::toDoubleValue(x, mr), signOp, mr);
        return coerce::convertSaturateRound(d, x.type(), mr);
    }
    return elfun_detail::dispatchRealOnlyUnary(
        x, hint,
        [](const keel::f32 *in, keel::f32 *out, keel::usize n) { keel::vmath::sign(in, out, n); },
        [](const keel::f64 *in, keel::f64 *out, keel::usize n) { keel::vmath::sign(in, out, n); },
        signOp,
        mr);
}

Value subplus(const Value &x, Value *hint, keel::Allocator *mr)
{
    auto spOp = [](keel::f64 v) { return keel::is_nan(v) ? v : keel::max(v, 0.0); };
    if (x.type() == ValueType::DOUBLE && !x.isScalar()) {
        Value r = elfun_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        keel::vmath::subplus_f64(x.data<keel::f64>(), r.dataMut<keel::f64>(), r.numel());
        return r;
    }
    return unaryDouble(x, spOp, mr);
}

#define NUMKIT_MATH_UNARY_FWD(fn) \
    Value fn(const Value &x, keel::Allocator *mr) { return fn(x, nullptr, mr); }
NUMKIT_MATH_UNARY_FWD(abs)
NUMKIT_MATH_UNARY_FWD(floor)
NUMKIT_MATH_UNARY_FWD(ceil)
NUMKIT_MATH_UNARY_FWD(round)
NUMKIT_MATH_UNARY_FWD(fix)
NUMKIT_MATH_UNARY_FWD(sign)
NUMKIT_MATH_UNARY_FWD(subplus)
#undef NUMKIT_MATH_UNARY_FWD

} // namespace numkit::math
