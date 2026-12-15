// src/ops_unary.cpp
//
// Unary operators (-, +, ~), 2-D transpose/ctranspose, and idivide.

#include <keel/arena.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::math {

Value uminus(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::UMINUS, p);
    if (x.isEmpty()) {
        ValueType outType = (x.isChar() || x.isLogical()) ? ValueType::DOUBLE : x.type();
        return createLike(x, outType, p);
    }
    if (x.isComplex())
        return unaryComplex(x, [](keel::c64 v) { return -v; }, p);
    if (x.type() == ValueType::DOUBLE)
        return unaryDouble(x, [](keel::f64 v) { return -v; }, p);
    if (x.type() == ValueType::SINGLE)
        return unaryTyped<keel::f32>(x, ValueType::SINGLE, [](keel::f32 v) { return -v; }, p);
    if (x.isLogical() || x.isChar())
        return unaryDouble(coerce::toDoubleValue(x, p), [](keel::f64 v) { return -v; }, p);
    if (isIntegerType(x.type())) {
        return dispatchIntegerType(x.type(), [&](auto tag) {
            using T = decltype(tag);
            if constexpr (keel::IsSigned<T>) {
                return unaryTyped<T>(x, x.type(), [](T v) { return keel::sat_neg(v); }, p);
            } else {
                return unaryTyped<T>(x, x.type(), [](T) { return T{0}; }, p);
            }
        });
    }
    throw Error("Unsupported unary -", 0, 0, "uminus", "", "numkit:uminus:unsupportedTypes");
}

Value uplus(const Value &x, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::UPLUS, mr);
    argcheck::require(x, "uplus", "A", 1, argcheck::kNumericLogicalChar);
    if (x.isLogical() || x.isChar())
        return coerce::toDoubleValue(x, mr);
    return x;
}

Value logical_not(const Value &x, keel::Allocator *mr)
{
    auto nanErr = [] {
        throw Error("NaN values cannot be converted to logicals.");
    };
    keel::Allocator *p = mr;
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::NOT, p);
    if (x.isComplex())
        throw Error("Complex values cannot be converted to logicals.");
    argcheck::require(x, "not", "A", 1, argcheck::kNumericLogicalChar);
    if (x.isLogical()) {
        if (x.isScalar())
            return Value::logicalScalar(!x.toBool(), p);
        auto r = createLike(x, ValueType::LOGICAL, p);
        keel::vmath::logical_not_u8(x.logicalSpan().data(), r.logicalSpanMut().data(), x.numel());
        return r;
    }
    if (x.type() == ValueType::DOUBLE) {
        if (x.isScalar()) {
            const keel::f64 v = x.toScalar();
            if (keel::is_nan(v)) nanErr();
            return Value::logicalScalar(v == 0.0, p);
        }
        auto r = createLike(x, ValueType::LOGICAL, p);
        if (!keel::vmath::logical_not_f64(x.data<keel::f64>(), r.logicalSpanMut().data(), x.numel()))
            nanErr();
        return r;
    }
    if (x.isScalar()) {
        const keel::f64 v = x.toScalar();
        if (keel::is_nan(v)) nanErr();
        return Value::logicalScalar(v == 0.0, p);
    }
    auto r = createLike(x, ValueType::LOGICAL, p);
    keel::ArenaTemp scratch = keel::get_scratch(p);
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    if (!keel::vmath::logical_not_f64(xv.data(), r.logicalSpanMut().data(), x.numel()))
        nanErr();
    return r;
}

Value transposeNC(const Value &x, keel::Allocator *mr)
{
    return numkit::transpose2D(x, "transpose", mr);
}

Value ctranspose(const Value &x, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseTranspose(x, true, mr);
    Value r = numkit::transpose2D(x, "ctranspose", mr);
    if (r.type() == ValueType::COMPLEX && r.numel() > 0u) {
        if (r.isScalar())
            return Value::complexScalar(keel::conj(coerce::toComplex(r)), mr);
        keel::vmath::conj<keel::c64>(r.data<keel::c64>(), r.dataMut<keel::c64>(), r.numel());
    } else if (r.type() == ValueType::COMPLEX_SINGLE && r.numel() > 0u) {
        keel::vmath::conj<keel::c32>(r.data<keel::c32>(), r.dataMut<keel::c32>(), r.numel());
    }
    return r;
}

Value idivide(const Value &a, const Value &b, keel::StringRef mode, keel::Allocator *mr)
{
    const ValueType t0 = a.type();
    const ValueType t1 = b.type();
    const bool int0 = isIntegerType(t0);
    const bool int1 = isIntegerType(t1);
    const bool dbl0 = (t0 == ValueType::DOUBLE);
    const bool dbl1 = (t1 == ValueType::DOUBLE);

    if (!int0 && !int1)
        throw Error("At least one argument must belong to an integer class.");

    ValueType resultType;
    if (int0 && int1) {
        if (t0 != t1)
            throw Error("Integers can only be combined with integers of the same class, or scalar doubles.");
        resultType = t0;
    } else if (int0) {
        if (!dbl1 || !b.isScalar())
            throw Error("Integers can only be combined with integers of the same class, or scalar doubles.");
        resultType = t0;
    } else {
        if (!dbl0 || !a.isScalar())
            throw Error("Integers can only be combined with integers of the same class, or scalar doubles.");
        resultType = t1;
    }

    const Value da = numkit::toDouble(a, mr);
    const Value db = numkit::toDouble(b, mr);
    Value q = math::rdivide(da, db, mr);

    if (mode.empty() || mode.equals_ignore_ascii_case("fix"))
        q = math::fix(q, mr);
    else if (mode.equals_ignore_ascii_case("floor"))
        q = math::floor(q, mr);
    else if (mode.equals_ignore_ascii_case("ceil"))
        q = math::ceil(q, mr);
    else if (mode.equals_ignore_ascii_case("round"))
        q = math::round(q, mr);
    else
        throw Error("idivide: opt must be 'fix', 'floor', 'ceil', or 'round'");

    return numkit::cast(q, mtypeName(resultType), mr);
}

Value idivide(const Value &a, const Value &b, const Value &opt, keel::Allocator *mr)
{
    keel::String mode = keel::String::from("fix");
    if (!opt.isUnset() && opt.isText())
        mode = opt.toString();
    return idivide(a, b, keel::StringRef(mode), mr);
}

} // namespace numkit::math
