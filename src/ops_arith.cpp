// src/ops_arith.cpp
//
// Elementwise binary arithmetic (+, -, .*, ./, .\) over numkit::Value.

#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit::math {
namespace {

inline bool sameShapeDoubleFastPath(const Value &a, const Value &b)
{
    return !a.isScalar() && !b.isScalar() && a.dims() == b.dims();
}

Value toPlusStringOperand(const Value &v, keel::Allocator *mr)
{
    if (v.isString()) return v;
    if (v.isChar()) return strings::scalar(v.asStringRef(), mr);
    if (v.isNumeric() || v.isLogical()) return numkit::toString(v, mr);
    throw Error("Unsupported types for +", 0, 0, "plus", "", "numkit:plus:unsupportedTypes");
}

Value plusStrings(const Value &a, const Value &b, keel::Allocator *mr)
{
    const Value sa = toPlusStringOperand(a, mr);
    const Value sb = toPlusStringOperand(b, mr);
    Dims outD;
    validateBroadcastDimsOrThrow(sa, sb, outD, "plus");
    const keel::usize total = outD.numel();
    if (total == 0u) return allocStringForDims(outD, mr);
    if (sa.isScalar() && sb.isScalar()) {
        if (strings::isMissing(sa, 0u) || strings::isMissing(sb, 0u))
            return strings::missing(mr);
        return strings::scalar(
            keel::format("{}{}", strings::elemRef(sa, 0u), strings::elemRef(sb, 0u)).as_ref(), mr);
    }
    Value out = allocStringForDims(outD, mr);
    forEachBroadcastND(sa.dims(), sb.dims(), outD, [&](keel::usize outIdx, keel::usize ia, keel::usize ib) {
        if (strings::isMissing(sa, ia) || strings::isMissing(sb, ib)) {
            strings::setMissing(out, outIdx);
        } else {
            strings::elemSet(out, outIdx,
                keel::format("{}{}", strings::elemRef(sa, ia), strings::elemRef(sb, ib)).as_ref());
        }
    });
    return out;
}

template <class ScalarOp>
Value binaryDoubleFast(const Value &a, const Value &b, keel::vmath::BinaryOp op,
                       ScalarOp scalarOp, keel::Allocator *p)
{
    if (a.isScalar() && b.isScalar())
        return Value::scalar(scalarOp(a.toScalar(), b.toScalar()), p);
    if (sameShapeDoubleFastPath(a, b)) {
        auto r = createLikeUninit(a, ValueType::DOUBLE, p);
        const keel::f64 *da = a.data<keel::f64>();
        const keel::f64 *db = b.data<keel::f64>();
        keel::f64 *dst = r.dataMut<keel::f64>();
        const keel::usize n = a.numel();
        switch (op) {
        case keel::vmath::BinaryOp::Add: keel::vmath::add<keel::f64>(da, db, dst, n); break;
        case keel::vmath::BinaryOp::Sub: keel::vmath::sub<keel::f64>(da, db, dst, n); break;
        case keel::vmath::BinaryOp::Mul: keel::vmath::mul<keel::f64>(da, db, dst, n); break;
        case keel::vmath::BinaryOp::Div: keel::vmath::div<keel::f64>(da, db, dst, n); break;
        }
        return r;
    }
    Dims outD;
    validateBroadcastDimsOrThrow(a, b, outD, "binaryDoubleFast");
    if (outD.numel() == 0u)
        return createForDims(outD, ValueType::DOUBLE, p);
    const auto cb = coalesceValueBroadcast(a.dims(), b.dims(), outD);
    if (cb.ndim <= 2) {
        keel::usize outR = 1u, outC = 1u;
        keel::usize effAR = 1u, effAC = 1u;
        keel::usize effBR = 1u, effBC = 1u;
        if (cb.ndim == 1) {
            outR  = cb.dim[0];
            effAR = (cb.stride_a[0] == 1u) ? outR : 1u;
            effBR = (cb.stride_b[0] == 1u) ? outR : 1u;
        } else if (cb.ndim == 2) {
            outR  = cb.dim[0];
            outC  = cb.dim[1];
            effAR = (cb.stride_a[0] == 1u) ? outR : 1u;
            effAC = (cb.stride_a[1] == 0u) ? 1u : outC;
            effBR = (cb.stride_b[0] == 1u) ? outR : 1u;
            effBC = (cb.stride_b[1] == 0u) ? 1u : outC;
        }
        auto r = createForDimsUninit(outD, ValueType::DOUBLE, p);
        keel::vmath::broadcast_2d_colmajor<keel::f64>(op, a.data<keel::f64>(), effAR, effAC,
                                                      b.data<keel::f64>(), effBR, effBC,
                                                      r.dataMut<keel::f64>(), outR, outC);
        return r;
    }
    auto r = createForDimsUninit(outD, ValueType::DOUBLE, p);
    runValueBroadcast(a.data<keel::f64>(), a.dims(),
                      b.data<keel::f64>(), b.dims(),
                      r.dataMut<keel::f64>(), outD, scalarOp);
    return r;
}

inline bool tryGetComplexOperandRaw(const Value &v, const void *&ptr,
                                    keel::vmath::MixedOperandTag &tag) noexcept
{
    if (v.type() == ValueType::COMPLEX) {
        ptr = v.data<keel::c64>();
        tag = keel::vmath::MixedOperandTag::Complex;
        return true;
    }
    if (v.type() == ValueType::COMPLEX_SINGLE) {
        ptr = v.data<keel::c32>();
        tag = keel::vmath::MixedOperandTag::Complex32;
        return true;
    }
    if (v.type() == ValueType::DOUBLE) {
        ptr = v.data<keel::f64>();
        tag = keel::vmath::MixedOperandTag::Double;
        return true;
    }
    if (v.type() == ValueType::SINGLE) {
        ptr = v.data<keel::f32>();
        tag = keel::vmath::MixedOperandTag::Single;
        return true;
    }
    return false;
}

template <class ScalarOp>
Value binaryComplexFast(const Value &a, const Value &b, keel::vmath::BinaryOp op,
                        ScalarOp scalarOp, keel::Allocator *p)
{
    const bool outSingle = a.type() == ValueType::COMPLEX_SINGLE || a.type() == ValueType::SINGLE ||
                           b.type() == ValueType::COMPLEX_SINGLE || b.type() == ValueType::SINGLE;

    const void *pa = nullptr;
    const void *pb = nullptr;
    keel::vmath::MixedOperandTag ta = keel::vmath::MixedOperandTag::Complex;
    keel::vmath::MixedOperandTag tb = keel::vmath::MixedOperandTag::Complex;
    if (!tryGetComplexOperandRaw(a, pa, ta) || !tryGetComplexOperandRaw(b, pb, tb))
        return elementwiseComplex(a, b, scalarOp, p);

    if (a.isScalar() && b.isScalar()) {
        const keel::c64 ca = a.isComplex() ? coerce::toComplex(a) : keel::c64(a.toScalar(), 0.0);
        const keel::c64 cb = b.isComplex() ? coerce::toComplex(b) : keel::c64(b.toScalar(), 0.0);
        const keel::c64 res = scalarOp(ca, cb);
        if (res.imag() == 0.0) {
            if (outSingle) {
                Value sr = Value::matrixUninit(1u, 1u, ValueType::SINGLE, p);
                sr.dataMut<keel::f32>()[0] = keel::as<keel::f32>(res.real());
                return sr;
            }
            return Value::scalar(res.real(), p);
        }
        if (outSingle)
            return Value::complexSingleScalar(keel::as<keel::f32>(res.real()),
                                              keel::as<keel::f32>(res.imag()), p);
        return Value::complexScalar(res, p);
    }

    if (!a.isScalar() && !b.isScalar() && a.dims() == b.dims()) {
        const keel::usize n = a.numel();
        if (outSingle) {
            auto r = createLikeUninit(a, ValueType::COMPLEX_SINGLE, p);
            const bool anyImag = keel::vmath::broadcast_mixed_complex32_2d(
                op, pa, ta, n, 1u, pb, tb, n, 1u, r.dataMut<keel::c32>(), n, 1u);
            return anyImag ? r : coerce::narrowComplex(r, p);
        }
        auto r = createLikeUninit(a, ValueType::COMPLEX, p);
        const bool anyImag = keel::vmath::broadcast_mixed_complex_2d(
            op, pa, ta, n, 1u, pb, tb, n, 1u, r.dataMut<keel::c64>(), n, 1u);
        return anyImag ? r : coerce::narrowComplex(r, p);
    }

    Dims outD;
    validateBroadcastDimsOrThrow(a, b, outD, "binaryComplexFast");
    if (outD.numel() == 0u)
        return createForDims(outD, outSingle ? ValueType::SINGLE : ValueType::DOUBLE, p);
    const auto cb = coalesceValueBroadcast(a.dims(), b.dims(), outD);

    auto run2D = [&](auto *dst, auto fn2d) -> bool {
        keel::usize outR = 1u, outC = 1u;
        keel::usize effAR = 1u, effAC = 1u;
        keel::usize effBR = 1u, effBC = 1u;
        if (cb.ndim == 1) {
            outR  = cb.dim[0];
            effAR = (cb.stride_a[0] == 1u) ? outR : 1u;
            effBR = (cb.stride_b[0] == 1u) ? outR : 1u;
        } else if (cb.ndim == 2) {
            outR  = cb.dim[0];
            outC  = cb.dim[1];
            effAR = (cb.stride_a[0] == 1u) ? outR : 1u;
            effAC = (cb.stride_a[1] == 0u) ? 1u : outC;
            effBR = (cb.stride_b[0] == 1u) ? outR : 1u;
            effBC = (cb.stride_b[1] == 0u) ? 1u : outC;
        }
        return fn2d(op, pa, ta, effAR, effAC, pb, tb, effBR, effBC, dst, outR, outC);
    };

    auto runND = [&](auto *dst, auto fnNd) -> bool {
        keel::usize bufA[Dims::kMaxRank];
        keel::usize bufB[Dims::kMaxRank];
        keel::usize bufOut[Dims::kMaxRank];
        const keel::usize nA = keel::as<keel::usize>(a.dims().ndim());
        const keel::usize nB = keel::as<keel::usize>(b.dims().ndim());
        const keel::usize nO = keel::as<keel::usize>(outD.ndim());
        a.dims().toPaddedArray(keel::MutArrayRef<keel::usize>(bufA, nA), 1u);
        b.dims().toPaddedArray(keel::MutArrayRef<keel::usize>(bufB, nB), 1u);
        outD.toPaddedArray(keel::MutArrayRef<keel::usize>(bufOut, nO), 1u);
        return fnNd(op,
                    pa, ta, keel::ArrayRef<keel::usize>(bufA, nA),
                    pb, tb, keel::ArrayRef<keel::usize>(bufB, nB),
                    dst, keel::ArrayRef<keel::usize>(bufOut, nO));
    };

    if (outSingle) {
        auto r = createForDimsUninit(outD, ValueType::COMPLEX_SINGLE, p);
        const bool anyImag = (cb.ndim <= 2)
            ? run2D(r.dataMut<keel::c32>(), keel::vmath::broadcast_mixed_complex32_2d)
            : runND(r.dataMut<keel::c32>(), keel::vmath::broadcast_mixed_complex32_nd);
        return anyImag ? r : coerce::narrowComplex(r, p);
    }
    auto r = createForDimsUninit(outD, ValueType::COMPLEX, p);
    const bool anyImag = (cb.ndim <= 2)
        ? run2D(r.dataMut<keel::c64>(), keel::vmath::broadcast_mixed_complex_2d)
        : runND(r.dataMut<keel::c64>(), keel::vmath::broadcast_mixed_complex_nd);
    return anyImag ? r : coerce::narrowComplex(r, p);
}

} // namespace

Value plus(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isString() || b.isString())
        return plusStrings(a, b, p);
    if (a.isSparse() || b.isSparse())
        return numkit::sparseBinary(a, b, numkit::SparseBinaryOp::PLUS, p);
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return plus(a.isLogical() ? coerce::toDoubleValue(a, p) : a,
                    b.isLogical() ? coerce::toDoubleValue(b, p) : b, p);
    if (a.isComplex() || b.isComplex())
        return binaryComplexFast(a, b, keel::vmath::BinaryOp::Add,
                                 [](keel::c64 x, keel::c64 y) { return x + y; }, p);
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        return binaryDoubleFast(a, b, keel::vmath::BinaryOp::Add,
                                [](keel::f64 x, keel::f64 y) { return x + y; }, p);
    }
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return plus(a.isChar() ? coerce::toDoubleValue(a, p) : a,
                    b.isChar() ? coerce::toDoubleValue(b, p) : b, p);
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return keel::sat_add(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for +", 0, 0, "plus", "", "numkit:plus:unsupportedTypes");
}

Value minus(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isSparse() || b.isSparse())
        return numkit::sparseBinary(a, b, numkit::SparseBinaryOp::MINUS, p);
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return minus(a.isLogical() ? coerce::toDoubleValue(a, p) : a,
                     b.isLogical() ? coerce::toDoubleValue(b, p) : b, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return minus(a.isChar() ? coerce::toDoubleValue(a, p) : a,
                     b.isChar() ? coerce::toDoubleValue(b, p) : b, p);
    if (a.isComplex() || b.isComplex())
        return binaryComplexFast(a, b, keel::vmath::BinaryOp::Sub,
                                 [](keel::c64 x, keel::c64 y) { return x - y; }, p);
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        return binaryDoubleFast(a, b, keel::vmath::BinaryOp::Sub,
                                [](keel::f64 x, keel::f64 y) { return x - y; }, p);
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return keel::sat_sub(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for -", 0, 0, "minus", "", "numkit:minus:unsupportedTypes");
}

Value times(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isSparse() || b.isSparse())
        return numkit::sparseBinary(a, b, numkit::SparseBinaryOp::TIMES, p);
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return times(a.isLogical() ? coerce::toDoubleValue(a, p) : a,
                     b.isLogical() ? coerce::toDoubleValue(b, p) : b, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return times(a.isChar() ? coerce::toDoubleValue(a, p) : a,
                     b.isChar() ? coerce::toDoubleValue(b, p) : b, p);
    if (a.isComplex() || b.isComplex())
        return binaryComplexFast(a, b, keel::vmath::BinaryOp::Mul,
                                 [](keel::c64 x, keel::c64 y) { return x * y; }, p);
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        return binaryDoubleFast(a, b, keel::vmath::BinaryOp::Mul,
                                [](keel::f64 x, keel::f64 y) { return x * y; }, p);
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return keel::sat_mul(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for .*", 0, 0, "times", "", "numkit:times:unsupportedTypes");
}

Value rdivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isSparse() || b.isSparse()) {
        Value r = numkit::sparseBinary(a, b, numkit::SparseBinaryOp::RDIVIDE, p);
        if (!r.isUnset()) return r;
        return rdivide(a.isSparse() ? toFull(a, p) : a, b.isSparse() ? toFull(b, p) : b, p);
    }
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return rdivide(a.isLogical() ? coerce::toDoubleValue(a, p) : a,
                       b.isLogical() ? coerce::toDoubleValue(b, p) : b, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return rdivide(a.isChar() ? coerce::toDoubleValue(a, p) : a,
                       b.isChar() ? coerce::toDoubleValue(b, p) : b, p);
    if (a.isComplex() || b.isComplex())
        return binaryComplexFast(a, b, keel::vmath::BinaryOp::Div,
                                 [](keel::c64 x, keel::c64 y) { return x / y; }, p);
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        return binaryDoubleFast(a, b, keel::vmath::BinaryOp::Div,
                                [](keel::f64 x, keel::f64 y) { return x / y; }, p);
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) { return keel::sat_div_round(x, y); }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for ./", 0, 0, "rdivide", "",
                 "numkit:rdivide:unsupportedTypes");
}

Value ldivide(const Value &a, const Value &b, keel::Allocator *mr)
{
    return rdivide(b, a, mr);
}

} // namespace numkit::math
