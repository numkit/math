// src/ops_cmp.cpp
//
// Value-level relational comparisons with SIMD fast paths via keel::vmath.

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::math {
namespace {

enum class CmpKind : keel::u8 { Eq, Ne, Lt, Gt, LE, GE };

inline bool isRealComparable(const Value &v) noexcept
{
    return (v.isNumeric() || v.isLogical()) && !v.isComplex();
}

inline bool compatibleShape(const Value &a, const Value &b) noexcept
{
    if (a.isScalar() || b.isScalar())
        return true;
    return a.dims() == b.dims();
}

inline bool isU8Like(const Value &v) noexcept
{
    const ValueType t = v.type();
    return t == ValueType::UINT8 || t == ValueType::LOGICAL;
}

inline const keel::u8 *u8LikeData(const Value &v)
{
    return (v.type() == ValueType::LOGICAL) ? v.logicalSpan().data() : v.data<keel::u8>();
}

inline bool isSupportedScalar(const Value &v, keel::f64 &outS) noexcept
{
    if (!v.isScalar() || v.isComplex())
        return false;
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::SINGLE
        || t == ValueType::LOGICAL || t == ValueType::UINT8
        || t == ValueType::INT8 || t == ValueType::INT16
        || t == ValueType::INT32 || t == ValueType::UINT16
        || t == ValueType::UINT32) {
        outS = v.toScalar();
        return true;
    }
    return false;
}

constexpr keel::vmath::CmpOp toVmathCmp(CmpKind op) noexcept
{
    switch (op) {
    case CmpKind::Eq: return keel::vmath::CmpOp::Eq;
    case CmpKind::Ne: return keel::vmath::CmpOp::Ne;
    case CmpKind::Lt: return keel::vmath::CmpOp::Lt;
    case CmpKind::Gt: return keel::vmath::CmpOp::Gt;
    case CmpKind::LE: return keel::vmath::CmpOp::Le;
    case CmpKind::GE: return keel::vmath::CmpOp::Ge;
    }
    return keel::vmath::CmpOp::Eq;
}

Value runArrayVsScalar(keel::vmath::CmpOp op, const Value &arr, const Value &scl, keel::Allocator *mr)
{
    keel::f64 s = 0.0;
    if (!isSupportedScalar(scl, s))
        return Value{};

    const keel::usize n = arr.numel();
    const ValueType at = arr.type();

    if (at == ValueType::DOUBLE) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_vs<keel::f64>(op, arr.data<keel::f64>(), s, r.logicalSpanMut().data(), n);
        return r;
    }
    if (at == ValueType::SINGLE) {
        if (scl.type() == ValueType::SINGLE) {
            auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
            if (n > 0u)
                keel::vmath::cmp_vs<keel::f32>(op, arr.data<keel::f32>(), scl.data<keel::f32>()[0], r.logicalSpanMut().data(), n);
            return r;
        }
        const keel::f32 sf = keel::as<keel::f32>(s);
        if (keel::is_nan(s) || keel::as<keel::f64>(sf) == s) {
            auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
            if (n > 0u)
                keel::vmath::cmp_vs<keel::f32>(op, arr.data<keel::f32>(), sf, r.logicalSpanMut().data(), n);
            return r;
        }
        return Value{};
    }
    if (isU8Like(arr)) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_int_vs_f64<keel::u8>(op, u8LikeData(arr), s, r.logicalSpanMut().data(), n);
        return r;
    }
    if (at == ValueType::INT32) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_int_vs_f64<keel::i32>(op, arr.data<keel::i32>(), s, r.logicalSpanMut().data(), n);
        return r;
    }
    return Value{};
}

Value dispatchFast(CmpKind op, const Value &a, const Value &b, keel::Allocator *mr)
{
    if (!isRealComparable(a) || !isRealComparable(b))
        return Value{};
    if (!compatibleShape(a, b))
        return Value{};
    if (a.isScalar() && b.isScalar())
        return Value{};

    const keel::vmath::CmpOp vop = toVmathCmp(op);
    if (b.isScalar())
        return runArrayVsScalar(vop, a, b, mr);
    if (a.isScalar())
        return runArrayVsScalar(keel::vmath::flip_cmp(vop), b, a, mr);

    const keel::usize n = a.numel();
    const ValueType at = a.type();
    const ValueType bt = b.type();

    if (at == ValueType::DOUBLE && bt == ValueType::DOUBLE) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_vv<keel::f64>(vop, a.data<keel::f64>(), b.data<keel::f64>(), r.logicalSpanMut().data(), n);
        return r;
    }
    if (at == ValueType::SINGLE && bt == ValueType::SINGLE) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_vv<keel::f32>(vop, a.data<keel::f32>(), b.data<keel::f32>(), r.logicalSpanMut().data(), n);
        return r;
    }
    if (isU8Like(a) && isU8Like(b)) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_vv<keel::u8>(vop, u8LikeData(a), u8LikeData(b), r.logicalSpanMut().data(), n);
        return r;
    }
    if (at == ValueType::INT32 && bt == ValueType::INT32) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_vv<keel::i32>(vop, a.data<keel::i32>(), b.data<keel::i32>(), r.logicalSpanMut().data(), n);
        return r;
    }
    return Value{};
}

inline bool applyCmpKind(CmpKind c, keel::f64 x, keel::f64 y)
{
    switch (c) {
    case CmpKind::Eq: return x == y;
    case CmpKind::Ne: return x != y;
    case CmpKind::Lt: return x <  y;
    case CmpKind::Gt: return x >  y;
    case CmpKind::LE: return x <= y;
    case CmpKind::GE: return x >= y;
    }
    return false;
}

Value compareImpl(CmpKind c, const Value &a, const Value &b, keel::Allocator *mr)
{
    if (a.type() == ValueType::EMPTY || b.type() == ValueType::EMPTY) {
        const Value &aa = (a.type() == ValueType::EMPTY) ? Value::Empty : a;
        const Value &bb = (b.type() == ValueType::EMPTY) ? Value::Empty : b;
        return compareImpl(c, aa, bb, mr);
    }
    if (a.isString() || b.isString()) {
        auto toStrVal = [mr](const Value &v) -> Value {
            if (v.isString()) return v;
            if (v.isChar()) return strings::scalar(v.asStringRef(), mr);
            throw Error("Comparison between string and non-string is not supported",
                        0, 0, "compare", "", "numkit:compare:stringType");
        };
        const Value sa = toStrVal(a), sb = toStrVal(b);
        auto cmpPair = [c](const Value &va, keel::usize ia, const Value &vb, keel::usize ib) -> bool {
            if (strings::isMissing(va, ia) || strings::isMissing(vb, ib))
                return c == CmpKind::Ne;
            const keel::StringRef xa = strings::elemRef(va, ia);
            const keel::StringRef xb = strings::elemRef(vb, ib);
            const keel::usize minLen = keel::min(xa.size(), xb.size());
            keel::i32 cmpRes = (minLen > 0u) ? keel::mem_cmp(xa.data(), xb.data(), minLen) : 0;
            if (cmpRes == 0)
                cmpRes = (xa.size() < xb.size()) ? -1 : (xa.size() > xb.size() ? 1 : 0);
            switch (c) {
            case CmpKind::Eq: return cmpRes == 0;
            case CmpKind::Ne: return cmpRes != 0;
            case CmpKind::Lt: return cmpRes <  0;
            case CmpKind::Gt: return cmpRes >  0;
            case CmpKind::LE: return cmpRes <= 0;
            case CmpKind::GE: return cmpRes >= 0;
            }
            return false;
        };
        Dims outD;
        validateBroadcastDimsOrThrow(sa, sb, outD, "compareImpl");
        const keel::usize total = outD.numel();
        if (total == 0u)
            return createForDims(outD, ValueType::LOGICAL, mr);
        if (sa.isScalar() && sb.isScalar())
            return Value::logicalScalar(cmpPair(sa, 0u, sb, 0u), mr);
        Value out = createForDimsUninit(outD, ValueType::LOGICAL, mr);
        keel::u8 *dst = out.logicalSpanMut().data();
        forEachBroadcastND(sa.dims(), sb.dims(), outD, [&](keel::usize outIdx, keel::usize ia, keel::usize ib) {
            dst[outIdx] = cmpPair(sa, ia, sb, ib) ? 1u : 0u;
        });
        return out;
    }

    if (a.isComplex() || b.isComplex()) {
        auto cmpC = [c](keel::c64 x, keel::c64 y) -> bool {
            switch (c) {
            case CmpKind::Eq: return x.real() == y.real() && x.imag() == y.imag();
            case CmpKind::Ne: return !(x.real() == y.real() && x.imag() == y.imag());
            case CmpKind::Lt: return x.real() <  y.real();
            case CmpKind::Gt: return x.real() >  y.real();
            case CmpKind::LE: return x.real() <= y.real();
            case CmpKind::GE: return x.real() >= y.real();
            }
            return false;
        };
        if (a.isScalar() && b.isScalar())
            return Value::logicalScalar(cmpC(coerce::toComplex(a), coerce::toComplex(b)), mr);
        const keel::vmath::CmpOp vop = toVmathCmp(c);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (a.isScalar()) {
            const keel::c64 ca = coerce::toComplex(a);
            const auto bv = coerce::viewComplex(b, scratch);
            auto r = createLikeUninit(b, ValueType::LOGICAL, mr);
            keel::vmath::cmp_complex_vv<keel::c64>(
                vop, &ca, 0u, bv.data(), 1u, r.logicalSpanMut().data(), b.numel());
            return r;
        }
        if (b.isScalar()) {
            const keel::c64 cb = coerce::toComplex(b);
            const auto av = coerce::viewComplex(a, scratch);
            auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
            keel::vmath::cmp_complex_vv<keel::c64>(
                vop, av.data(), 1u, &cb, 0u, r.logicalSpanMut().data(), a.numel());
            return r;
        }
        if (a.dims() != b.dims())
            throw Error(keel::format("Matrix dimensions must agree for comparison. a=[{}x{}], b=[{}x{}]",
                                     a.dims().rows(), a.dims().cols(), b.dims().rows(), b.dims().cols()),
                        0, 0, "compareImpl", "", "numkit:compare:dimMismatch");
        const auto av = coerce::viewComplex(a, scratch);
        const auto bv = coerce::viewComplex(b, scratch);
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        keel::vmath::cmp_complex_vv<keel::c64>(
            vop, av.data(), 1u, bv.data(), 1u, r.logicalSpanMut().data(), a.numel());
        return r;
    }

    {
        Value r = dispatchFast(c, a, b, mr);
        if (!r.isUnset()) return r;
    }

    if (a.isScalar() && b.isScalar())
        return Value::logicalScalar(applyCmpKind(c, a.toScalar(), b.toScalar()), mr);

    if (a.isScalar() && b.isEmpty())
        return createLike(b, ValueType::LOGICAL, mr);
    if (b.isScalar() && a.isEmpty())
        return createLike(a, ValueType::LOGICAL, mr);

    Dims outD;
    if (!broadcastDimsND(a.dims(), b.dims(), outD)) {
        if (a.dims().ndim() >= 4 || b.dims().ndim() >= 4)
            throw Error("ND dimensions must broadcast for comparison: each axis must match or be 1",
                        0, 0, "compare", "", "numkit:dimagree");
        if (a.dims().is3D() || b.dims().is3D())
            throw Error("3D dimensions must broadcast for comparison: each axis must match or be 1",
                        0, 0, "compare", "", "numkit:dimagree");
        throw Error(keel::format("Matrix dimensions must agree for comparison. a=[{}x{}], b=[{}x{}]",
                                 a.dims().rows(), a.dims().cols(), b.dims().rows(), b.dims().cols()),
                    0, 0, "compare", "", "numkit:compare:dimMismatch");
    }
    if (outD.numel() == 0u)
        return createForDims(outD, ValueType::LOGICAL, mr);

    auto r = createForDimsUninit(outD, ValueType::LOGICAL, mr);
    keel::u8 *dst = r.logicalSpanMut().data();
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        runValueBroadcast(a.data<keel::f64>(), a.dims(), b.data<keel::f64>(), b.dims(), dst, outD,
                          [c](keel::f64 x, keel::f64 y) -> keel::u8 {
                              return applyCmpKind(c, x, y) ? 1u : 0u;
                          });
        return r;
    }
    if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
        runValueBroadcast(a.data<keel::f32>(), a.dims(), b.data<keel::f32>(), b.dims(), dst, outD,
                          [c](keel::f32 x, keel::f32 y) -> keel::u8 {
                              return applyCmpKind(c, keel::as<keel::f64>(x), keel::as<keel::f64>(y)) ? 1u : 0u;
                          });
        return r;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto av = coerce::viewDouble(a, scratch);
    const auto bv = coerce::viewDouble(b, scratch);
    runValueBroadcast(av.data(), a.dims(), bv.data(), b.dims(), dst, outD,
                      [c](keel::f64 x, keel::f64 y) -> keel::u8 {
                          return applyCmpKind(c, x, y) ? 1u : 0u;
                      });
    return r;
}

} // namespace

Value eq(const Value &a, const Value &b, keel::Allocator *mr) { if (a.isSparse() || b.isSparse()) return numkit::sparseBinary(a, b, numkit::SparseBinaryOp::EQ, mr); return compareImpl(CmpKind::Eq, a, b, mr); }
Value ne(const Value &a, const Value &b, keel::Allocator *mr) { if (a.isSparse() || b.isSparse()) return numkit::sparseBinary(a, b, numkit::SparseBinaryOp::NE, mr); return compareImpl(CmpKind::Ne, a, b, mr); }
Value lt(const Value &a, const Value &b, keel::Allocator *mr) { if (a.isSparse() || b.isSparse()) return numkit::sparseBinary(a, b, numkit::SparseBinaryOp::LT, mr); return compareImpl(CmpKind::Lt, a, b, mr); }
Value gt(const Value &a, const Value &b, keel::Allocator *mr) { if (a.isSparse() || b.isSparse()) return numkit::sparseBinary(a, b, numkit::SparseBinaryOp::GT, mr); return compareImpl(CmpKind::Gt, a, b, mr); }
Value le(const Value &a, const Value &b, keel::Allocator *mr) { if (a.isSparse() || b.isSparse()) return numkit::sparseBinary(a, b, numkit::SparseBinaryOp::LE, mr); return compareImpl(CmpKind::LE, a, b, mr); }
Value ge(const Value &a, const Value &b, keel::Allocator *mr) { if (a.isSparse() || b.isSparse()) return numkit::sparseBinary(a, b, numkit::SparseBinaryOp::GE, mr); return compareImpl(CmpKind::GE, a, b, mr); }

} // namespace numkit::math
