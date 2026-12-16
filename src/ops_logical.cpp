// src/ops_logical.cpp
//
// Elementwise logical binary operators (logical_and, logical_or, logical_xor).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::math {
namespace {

[[noreturn]] inline void throwLogicalNanError()
{
    throw Error("NaN values cannot be converted to logicals.");
}

keel::ArrayRef<keel::u8> viewLogicalChecked(const Value &v, keel::ArenaTemp &scratch)
{
    const keel::usize n = v.numel();
    if (v.isLogical())
        return keel::ArrayRef<keel::u8>(v.logicalSpan().data(), n);
    if (v.type() == ValueType::DOUBLE) {
        if (keel::any_of(keel::ArrayRef<keel::f64>(v.data<keel::f64>(), n),
                         [](keel::f64 x) { return keel::is_nan(x); })) {
            throwLogicalNanError();
        }
        return coerce::viewLogicalBytes(v, scratch);
    }
    if (v.type() == ValueType::SINGLE) {
        if (keel::any_of(keel::ArrayRef<keel::f32>(v.data<keel::f32>(), n),
                         [](keel::f32 x) { return keel::is_nan(x); })) {
            throwLogicalNanError();
        }
        return coerce::viewLogicalBytes(v, scratch);
    }
    if (v.type() == ValueType::COMPLEX) {
        auto out = scratch.alloc_slice<keel::u8>(n);
        if (!keel::vmath::logical_truth_c64(v.data<keel::c64>(), out.data(), n))
            throwLogicalNanError();
        return out.as_ref();
    }
    if (v.type() == ValueType::COMPLEX_SINGLE) {
        auto out = scratch.alloc_slice<keel::u8>(n);
        if (!keel::vmath::logical_truth_c32(v.data<keel::c32>(), out.data(), n))
            throwLogicalNanError();
        return out.as_ref();
    }
    return coerce::viewLogicalBytes(v, scratch);
}

bool scalarTruth(const Value &v)
{
    if (v.isComplex()) {
        const keel::c64 c = coerce::toComplex(v);
        if (keel::is_nan(c.real()) || keel::is_nan(c.imag()))
            throwLogicalNanError();
        return c.real() != 0.0 || c.imag() != 0.0;
    }
    if (v.isLogical())
        return v.logicalSpan().data()[0] != 0u;
    const keel::f64 x = v.toScalar();
    if (keel::is_nan(x))
        throwLogicalNanError();
    return x != 0.0;
}

template <typename Op>
Value logicalBinary(keel::StringRef opName, keel::vmath::LogicalBinOp vop, Op op,
                    keel::Allocator *mr, const Value &a, const Value &b)
{
    if (a.isComplex() || b.isComplex())
        throw Error("Complex values cannot be converted to logicals.");
    argcheck::require(a, opName, "A", 1, argcheck::kNumericLogicalChar);
    argcheck::require(b, opName, "B", 2, argcheck::kNumericLogicalChar);
    if (a.isScalar() && b.isScalar())
        return Value::logicalScalar(op(scalarTruth(a), scalarTruth(b)), mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isScalar()) {
        const keel::u8 av = scalarTruth(a) ? 1u : 0u;
        const auto bb = viewLogicalChecked(b, scratch);
        auto r = createLike(b, ValueType::LOGICAL, mr);
        keel::vmath::logical_binary_u8(vop, &av, 0u, bb.data(), 1u, r.logicalSpanMut().data(), bb.size());
        return r;
    }
    if (b.isScalar()) {
        const keel::u8 bv = scalarTruth(b) ? 1u : 0u;
        const auto aa = viewLogicalChecked(a, scratch);
        auto r = createLike(a, ValueType::LOGICAL, mr);
        keel::vmath::logical_binary_u8(vop, aa.data(), 1u, &bv, 0u, r.logicalSpanMut().data(), aa.size());
        return r;
    }
    if (a.dims() == b.dims()) {
        const auto aa = viewLogicalChecked(a, scratch);
        const auto bb = viewLogicalChecked(b, scratch);
        auto r = createLike(a, ValueType::LOGICAL, mr);
        keel::vmath::logical_binary_u8(vop, aa.data(), 1u, bb.data(), 1u, r.logicalSpanMut().data(), aa.size());
        return r;
    }
    Dims outD;
    if (!broadcastDimsND(a.dims(), b.dims(), outD))
        throw Error(keel::format("Matrix dimensions must agree for {}. a=[{}x{}], b=[{}x{}]",
                                 opName, a.dims().rows(), a.dims().cols(), b.dims().rows(), b.dims().cols()),
                    0, 0, opName, "", "numkit:binary_ops:dimMismatch");
    auto r = createForDims(outD, ValueType::LOGICAL, mr);
    if (outD.numel() == 0u)
        return r;
    const auto aa = viewLogicalChecked(a, scratch);
    const auto bb = viewLogicalChecked(b, scratch);
    runValueBroadcast(aa.data(), a.dims(), bb.data(), b.dims(), r.logicalSpanMut().data(), outD,
                      [&op](keel::u8 x, keel::u8 y) -> keel::u8 {
                          return op(x != 0u, y != 0u) ? 1u : 0u;
                      });
    return r;
}

} // namespace

Value logical_and(const Value &a, const Value &b, keel::Allocator *mr)
{
    if (a.isSparse() || b.isSparse())
        return numkit::sparseBinary(a, b, numkit::SparseBinaryOp::AND, mr);
    return logicalBinary("&", keel::vmath::LogicalBinOp::And,
                         [](bool x, bool y) { return x && y; }, mr, a, b);
}

Value logical_or(const Value &a, const Value &b, keel::Allocator *mr)
{
    if (a.isSparse() || b.isSparse())
        return numkit::sparseBinary(a, b, numkit::SparseBinaryOp::OR, mr);
    return logicalBinary("|", keel::vmath::LogicalBinOp::Or,
                         [](bool x, bool y) { return x || y; }, mr, a, b);
}

Value logical_xor(const Value &a, const Value &b, keel::Allocator *mr)
{
    if (a.isSparse() || b.isSparse())
        return numkit::sparseBinary(a, b, numkit::SparseBinaryOp::XOR, mr);
    return logicalBinary("xor", keel::vmath::LogicalBinOp::Xor,
                         [](bool x, bool y) { return (x || y) && !(x && y); }, mr, a, b);
}

} // namespace numkit::math
