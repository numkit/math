// src/ops_pow.cpp
//
// Elementwise power (.^) over numkit::Value.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::math {
namespace {

bool powNeedsComplex(const Value &a, const Value &b)
{
    if (a.type() != ValueType::DOUBLE || b.type() != ValueType::DOUBLE)
        return false;
    auto negBase = [](keel::f64 x) { return x < 0.0; };
    auto fracExp = [](keel::f64 y) { return y != keel::floor(y); };
    if (a.isScalar() && b.isScalar())
        return negBase(a.toScalar()) && fracExp(b.toScalar());
    if (b.isScalar()) {
        if (!fracExp(b.toScalar())) return false;
        return keel::any_of(keel::ArrayRef<keel::f64>(a.data<keel::f64>(), a.numel()), negBase);
    }
    if (a.isScalar()) {
        if (!negBase(a.toScalar())) return false;
        return keel::any_of(keel::ArrayRef<keel::f64>(b.data<keel::f64>(), b.numel()), fracExp);
    }
    if (a.dims() == b.dims()) {
        return keel::vmath::any_pow_complex_f64(a.data<keel::f64>(), 1u, b.data<keel::f64>(), 1u, a.numel());
    }
    return false;
}

} // namespace

Value elementPower(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return elementPower(a.isLogical() ? coerce::toDoubleValue(a, p) : a,
                            b.isLogical() ? coerce::toDoubleValue(b, p) : b, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return elementPower(a.isChar() ? coerce::toDoubleValue(a, p) : a,
                            b.isChar() ? coerce::toDoubleValue(b, p) : b, p);
    if (a.isComplex() || b.isComplex()) {
        if (!(a.isScalar() && b.isScalar())) {
            const bool outSingle = a.type() == ValueType::COMPLEX_SINGLE || a.type() == ValueType::SINGLE ||
                                   b.type() == ValueType::COMPLEX_SINGLE || b.type() == ValueType::SINGLE;
            keel::ArenaTemp scratch = keel::get_scratch(p);
            if (outSingle) {
                if (a.isComplex() && b.isScalar()) {
                    const keel::c32 sb = coerce::toComplexSingle(b);
                    if (sb.imag() == 0.0f) {
                        const keel::f32 er = sb.real();
                        if (er == 2.0f)  return times(a, a, p);
                        if (er == 3.0f)  return times(times(a, a, p), a, p);
                        if (er == -1.0f) return rdivide(Value::scalar(1.0, p), a, p);
                        if (er == 0.5f) {
                            const auto av = coerce::viewComplexSingle(a, scratch);
                            auto r = createLikeUninit(a, ValueType::COMPLEX_SINGLE, p);
                            keel::vmath::sqrt<keel::c32>(av.data(), r.dataMut<keel::c32>(), a.numel());
                            return coerce::narrowComplex(r, p);
                        }
                    }
                    const auto av = coerce::viewComplexSingle(a, scratch);
                    auto r = createLikeUninit(a, ValueType::COMPLEX_SINGLE, p);
                    keel::vmath::pow_scalar<keel::c32>(av.data(), sb, r.dataMut<keel::c32>(), a.numel());
                    return coerce::narrowComplex(r, p);
                }
                if (a.isScalar() && b.isComplex()) {
                    const auto bv = coerce::viewComplexSingle(b, scratch);
                    auto r = createLikeUninit(b, ValueType::COMPLEX_SINGLE, p);
                    keel::vmath::scalar_pow<keel::c32>(coerce::toComplexSingle(a), bv.data(), r.dataMut<keel::c32>(), b.numel());
                    return coerce::narrowComplex(r, p);
                }
                if (a.isComplex() && b.isComplex() && a.dims() == b.dims()) {
                    const auto av = coerce::viewComplexSingle(a, scratch);
                    const auto bv = coerce::viewComplexSingle(b, scratch);
                    auto r = createLikeUninit(a, ValueType::COMPLEX_SINGLE, p);
                    keel::vmath::pow<keel::c32>(av.data(), bv.data(), r.dataMut<keel::c32>(), a.numel());
                    return coerce::narrowComplex(r, p);
                }
            } else {
                if (a.isComplex() && b.isScalar()) {
                    const keel::c64 sb = b.toComplexScalar();
                    if (sb.imag() == 0.0) {
                        const keel::f64 er = sb.real();
                        if (er == 2.0)  return times(a, a, p);
                        if (er == 3.0)  return times(times(a, a, p), a, p);
                        if (er == -1.0) return rdivide(Value::scalar(1.0, p), a, p);
                        if (er == 0.5) {
                            auto r = createLikeUninit(a, ValueType::COMPLEX, p);
                            keel::vmath::sqrt<keel::c64>(a.data<keel::c64>(), r.dataMut<keel::c64>(), a.numel());
                            return coerce::narrowComplex(r, p);
                        }
                    }
                    auto r = createLikeUninit(a, ValueType::COMPLEX, p);
                    keel::vmath::pow_scalar<keel::c64>(a.data<keel::c64>(), sb, r.dataMut<keel::c64>(), a.numel());
                    return coerce::narrowComplex(r, p);
                }
                if (a.isScalar() && b.isComplex()) {
                    auto r = createLikeUninit(b, ValueType::COMPLEX, p);
                    keel::vmath::scalar_pow<keel::c64>(a.toComplexScalar(), b.data<keel::c64>(), r.dataMut<keel::c64>(), b.numel());
                    return coerce::narrowComplex(r, p);
                }
                if (a.isComplex() && b.isComplex() && a.dims() == b.dims()) {
                    auto r = createLikeUninit(a, ValueType::COMPLEX, p);
                    keel::vmath::pow<keel::c64>(a.data<keel::c64>(), b.data<keel::c64>(), r.dataMut<keel::c64>(), a.numel());
                    return coerce::narrowComplex(r, p);
                }
            }
        }
        return elementwiseComplex(
            a, b, [](const keel::c64 &x, const keel::c64 &y) { return keel::pow(x, y); }, p);
    }
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        if (b.isScalar()) {
            const keel::f64 e = b.toScalar();
            if (e == 1.0)  return a;
            if (e == 2.0)  return times(a, a, p);
            if (e == 3.0)  return times(times(a, a, p), a, p);
            if (e == 4.0)  { Value sq = times(a, a, p); return times(sq, sq, p); }
            if (e == -1.0) return rdivide(Value::scalar(1.0, p), a, p);
            if (e == -2.0) { Value sq = times(a, a, p); return rdivide(Value::scalar(1.0, p), sq, p); }
        }
        if (powNeedsComplex(a, b)) {
            Value ca = a, cb = b;
            coerce::promoteToComplex(ca, p);
            coerce::promoteToComplex(cb, p);
            return elementPower(ca, cb, p);
        }
        if (!(a.isScalar() && b.isScalar())) {
            if (b.isScalar()) {
                const keel::f64 e = b.toScalar();
                if (e == 0.5) {
                    auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                    keel::vmath::sqrt(a.data<keel::f64>(), r.dataMut<keel::f64>(), a.numel());
                    return r;
                }
                if (e == -0.5) {
                    auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                    keel::vmath::sqrt(a.data<keel::f64>(), r.dataMut<keel::f64>(), a.numel());
                    return rdivide(Value::scalar(1.0, p), r, p);
                }
                if (e == (1.0 / 3.0)) {
                    auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                    keel::vmath::cbrt(a.data<keel::f64>(), r.dataMut<keel::f64>(), a.numel());
                    return r;
                }
                auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                keel::vmath::pow_scalar(a.data<keel::f64>(), e, r.dataMut<keel::f64>(), a.numel());
                return r;
            }
            if (a.isScalar()) {
                auto r = createLikeUninit(b, ValueType::DOUBLE, p);
                keel::vmath::scalar_pow(a.toScalar(), b.data<keel::f64>(), r.dataMut<keel::f64>(), b.numel());
                return r;
            }
            if (a.dims() == b.dims()) {
                auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                keel::vmath::pow(a.data<keel::f64>(), b.data<keel::f64>(), r.dataMut<keel::f64>(), a.numel());
                return r;
            }
        }
        return elementwiseDouble(a, b, [](keel::f64 x, keel::f64 y) { return keel::pow(x, y); }, p);
    }
    if (a.type() == ValueType::SINGLE
        && (b.type() == ValueType::DOUBLE || b.type() == ValueType::SINGLE)
        && b.isScalar()) {
        const keel::f64 e = b.toScalar();
        if (e == 1.0)  return a;
        if (e == 2.0)  return times(a, a, p);
        if (e == 3.0)  return times(times(a, a, p), a, p);
        if (e == 4.0)  { Value sq = times(a, a, p); return times(sq, sq, p); }
        if (!a.isScalar()) {
            const keel::f32 *af = a.data<keel::f32>();
            const keel::usize n = a.numel();
            if (e == 0.5) {
                auto r = createLikeUninit(a, ValueType::SINGLE, p);
                if (keel::vmath::try_sqrt(af, r.dataMut<keel::f32>(), n))
                    return r;
            }
            const keel::f32 ef = keel::as<keel::f32>(e);
            if (e == keel::floor(e)
                || keel::all_of(keel::ArrayRef<keel::f32>(af, n), [](keel::f32 v) { return !(v < 0.0f); })) {
                auto r = createLikeUninit(a, ValueType::SINGLE, p);
                keel::vmath::pow_scalar<keel::f32>(af, ef, r.dataMut<keel::f32>(), n);
                return r;
            }
        }
    }
    if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE
        && !a.isScalar() && !b.isScalar() && a.dims() == b.dims()) {
        const keel::f32 *af = a.data<keel::f32>();
        const keel::usize n = a.numel();
        if (keel::all_of(keel::ArrayRef<keel::f32>(af, n), [](keel::f32 v) { return v >= 0.0f; })) {
            auto r = createLikeUninit(a, ValueType::SINGLE, p);
            keel::vmath::pow(af, b.data<keel::f32>(), r.dataMut<keel::f32>(), n);
            return r;
        }
    }
    if (isIntegerType(a.type()) || isIntegerType(b.type())) {
        const ValueType target = resolveIntegerPairType(a, b);
        if (b.isComplex())
            throw Error("Integers can only be raised to positive integral powers.",
                        0, 0, "power", "", "numkit:power:complexExponent");
        if (b.isScalar()) {
            const keel::f64 eb = b.toScalar();
            if (!keel::is_finite(eb) || keel::floor(eb) != eb || eb < 0.0)
                throw Error("Integers can only be raised to positive integral powers.",
                            0, 0, "power", "", "numkit:power:integerNegativePower");
        } else if (isIntegerType(b.type())) {
            dispatchIntegerType(b.type(), [&](auto tag) {
                using T = decltype(tag);
                if constexpr (keel::IsSigned<T>) {
                    if (!keel::all_of(keel::ArrayRef<T>(b.data<T>(), b.numel()),
                                      [](T y) { return y >= T{0}; })) {
                        throw Error("Integers can only be raised to positive integral powers.",
                                    0, 0, "power", "", "numkit:power:integerNegativePower");
                    }
                }
            });
        } else {
            throw Error("Integers can only be raised to positive integral powers.",
                        0, 0, "power", "", "numkit:power:nonScalarDoublePower");
        }
        if (a.type() == ValueType::DOUBLE && (a.isComplex() || !a.isScalar()))
            throw Error("Integers can only be combined with integers of the same class, or scalar double values.");
        keel::unused(target);
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) -> decltype(x) {
            using T = decltype(x);
            if constexpr (keel::IsIntegral<T>) {
                return satIntPow(x, y);
            } else {
                return keel::as<T>(keel::pow(keel::as<keel::f64>(x), keel::as<keel::f64>(y)));
            }
        }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for .^", 0, 0, "elementPower", "",
                 "numkit:elementPower:unsupportedTypes");
}

Value power(const Value &a, const Value &b, keel::Allocator *mr)
{
    if (a.isSparse() || b.isSparse()) {
        Value r = numkit::sparseBinary(a, b, numkit::SparseBinaryOp::POWER, mr);
        if (!r.isUnset()) return r;
        return elementPower(a.isSparse() ? toFull(a, mr) : a, b.isSparse() ? toFull(b, mr) : b, mr);
    }
    return elementPower(a, b, mr);
}

} // namespace numkit::math
