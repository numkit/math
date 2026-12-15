// src/elfun_complex.cpp
//
// Complex unaries (real, imag, conj, angle), constructors (complex, isreal),
// phase unwrapping (unwrap), and conjugate-pair sorting (cplxpair).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

#include "elfun_dispatch.hpp"
#include "math_elfun_internal.hpp"

namespace numkit::math {

Value real(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::REAL, mr);
    if (!x.isComplex())
        return x;
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        auto r = elfun_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
        const keel::usize n = r.numel();
        if (n == 0u)
            return r;
        keel::vmath::real<keel::c32>(x.data<keel::c32>(), r.dataMut<keel::f32>(), n);
        return r;
    }
    if (x.isScalar())
        return Value::scalar(coerce::toComplex(x).real(), mr);
    auto r = elfun_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    if (r.numel() > 0u)
        keel::vmath::real<keel::c64>(x.data<keel::c64>(), r.dataMut<keel::f64>(), r.numel());
    return r;
}

Value imag(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::IMAG, mr);
    if (!x.isComplex()) {
        if (x.type() == ValueType::SINGLE)
            return createLike(x, ValueType::SINGLE, mr);
        if (x.isScalar())
            return Value::scalar(0.0, mr);
        return createLike(x, ValueType::DOUBLE, mr);
    }
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        auto r = elfun_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
        const keel::usize n = r.numel();
        if (n == 0u)
            return r;
        keel::vmath::imag<keel::c32>(x.data<keel::c32>(), r.dataMut<keel::f32>(), n);
        return r;
    }
    if (x.isScalar())
        return Value::scalar(coerce::toComplex(x).imag(), mr);
    auto r = elfun_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
    if (r.numel() > 0u)
        keel::vmath::imag<keel::c64>(x.data<keel::c64>(), r.dataMut<keel::f64>(), r.numel());
    return r;
}

Value conj(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isSparse())
        return numkit::sparseUnary(x, numkit::SparseUnaryOp::CONJ, mr);
    if (!x.isComplex())
        return x;
    return elfun_detail::dispatchComplexBatch(
        x, hint,
        [](const auto *in, auto *out, keel::usize n) { keel::vmath::conj(in, out, n); },
        [](const keel::c64 &c) { return keel::conj(c); },
        mr);
}

Value angle(const Value &x, Value *hint, keel::Allocator *mr)
{
    if (x.isComplex()) {
        if (x.type() == ValueType::COMPLEX_SINGLE) {
            auto r = elfun_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
            const keel::usize n = r.numel();
            if (n == 0u)
                return r;
            keel::vmath::arg<keel::c32>(x.data<keel::c32>(), r.dataMut<keel::f32>(), n);
            return r;
        }
        if (x.isScalar())
            return Value::scalar(keel::arg(coerce::toComplex(x)), mr);
        auto r = elfun_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        if (r.numel() > 0u)
            keel::vmath::arg<keel::c64>(x.data<keel::c64>(), r.dataMut<keel::f64>(), r.numel());
        return r;
    }
    if (x.type() == ValueType::SINGLE) {
        auto r = elfun_detail::allocOrSteal(x, ValueType::SINGLE, hint, mr);
        keel::vmath::atan2_zero_num_f32(x.data<keel::f32>(), r.dataMut<keel::f32>(), r.numel());
        return r;
    }
    if (x.type() == ValueType::DOUBLE && !x.isScalar()) {
        auto r = elfun_detail::allocOrSteal(x, ValueType::DOUBLE, hint, mr);
        keel::vmath::atan2_zero_num_f64(x.data<keel::f64>(), r.dataMut<keel::f64>(), r.numel());
        return r;
    }
    return unaryDouble(x, [](keel::f64 v) { return keel::atan2(0.0, v); }, mr);
}

Value real(const Value &x, keel::Allocator *mr)  { return real(x, nullptr, mr); }
Value imag(const Value &x, keel::Allocator *mr)  { return imag(x, nullptr, mr); }
Value conj(const Value &x, keel::Allocator *mr)  { return conj(x, nullptr, mr); }
Value angle(const Value &x, keel::Allocator *mr) { return angle(x, nullptr, mr); }

Value complex(const Value &re, keel::Allocator *mr)
{
    if (re.isComplex())
        return re;
    const bool outSingle = (re.type() == ValueType::SINGLE);
    if (re.isScalar() && !outSingle)
        return Value::complexScalar(re.toScalar(), 0.0, mr);
    const keel::usize n = re.numel();
    if (outSingle) {
        if (n == 0u)
            return createLike(re, ValueType::COMPLEX_SINGLE, mr);
        auto r = createLikeUninit(re, ValueType::COMPLEX_SINGLE, mr);
        keel::vmath::pack_complex_strided<keel::f32>(
            re.data<keel::f32>(), 1u, nullptr, 0u, r.dataMut<keel::c32>(), n);
        return r;
    }
    if (n == 0u)
        return createLike(re, ValueType::COMPLEX, mr);
    auto r = createLikeUninit(re, ValueType::COMPLEX, mr);
    keel::c64 *dst = r.dataMut<keel::c64>();
    if (re.type() == ValueType::DOUBLE) {
        keel::vmath::pack_complex_strided<keel::f64>(
            re.data<keel::f64>(), 1u, nullptr, 0u, dst, n);
        return r;
    }
    coerce::copyAsComplex(re, {dst, n});
    return r;
}

Value complex(const Value &re, const Value &im, keel::Allocator *mr)
{
    if (im.isUnset())
        return complex(re, mr);
    if (re.isComplex() || im.isComplex())
        throw Error("complex: inputs must be real.", 0, 0, "complex", "", "numkit:complex:complexInput");
    argcheck::require(re, "complex", "A", 1, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    argcheck::require(im, "complex", "B", 2, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    const bool outSingle = (re.type() == ValueType::SINGLE || im.type() == ValueType::SINGLE);
    if (re.isScalar() && im.isScalar()) {
        if (outSingle)
            return Value::complexSingleScalar(keel::as<keel::f32>(re.toScalar()),
                                              keel::as<keel::f32>(im.toScalar()), mr);
        return Value::complexScalar(re.toScalar(), im.toScalar(), mr);
    }
    const Value &shape = re.isScalar() ? im : re;
    if (!re.isScalar() && !im.isScalar() && re.dims() != im.dims())
        throw Error("complex: real and imaginary parts must have matching dimensions",
                     0, 0, "complex", "", "numkit:complex:dimagree");
    const keel::usize n = shape.numel();
    const bool reSc = re.isScalar();
    const bool imSc = im.isScalar();
    if (outSingle) {
        if (n == 0u)
            return createLike(shape, ValueType::COMPLEX_SINGLE, mr);
        auto r = createLikeUninit(shape, ValueType::COMPLEX_SINGLE, mr);
        keel::c32 *dst = r.dataMut<keel::c32>();
        const keel::f32 reS = reSc ? keel::as<keel::f32>(re.toScalar()) : 0.0f;
        const keel::f32 imS = imSc ? keel::as<keel::f32>(im.toScalar()) : 0.0f;
        if ((re.type() == ValueType::SINGLE || reSc) && (im.type() == ValueType::SINGLE || imSc)) {
            keel::vmath::pack_complex_strided<keel::f32>(
                reSc ? &reS : re.data<keel::f32>(), reSc ? 0u : 1u,
                imSc ? &imS : im.data<keel::f32>(), imSc ? 0u : 1u,
                dst, n);
            return r;
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::f64 reS64 = reSc ? re.toScalar() : 0.0;
        const keel::f64 imS64 = imSc ? im.toScalar() : 0.0;
        const keel::ArrayRef<keel::f64> rev = reSc ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(re, scratch);
        const keel::ArrayRef<keel::f64> imv = imSc ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(im, scratch);
        keel::vmath::pack_complex_f64_to_c32(
            reSc ? &reS64 : rev.data(), reSc ? 0u : 1u,
            imSc ? &imS64 : imv.data(), imSc ? 0u : 1u,
            dst, n);
        return r;
    }
    if (n == 0u)
        return createLike(shape, ValueType::COMPLEX, mr);
    auto r = createLikeUninit(shape, ValueType::COMPLEX, mr);
    keel::c64 *dst = r.dataMut<keel::c64>();
    const keel::f64 reS = reSc ? re.toScalar() : 0.0;
    const keel::f64 imS = imSc ? im.toScalar() : 0.0;
    if ((re.type() == ValueType::DOUBLE || reSc) && (im.type() == ValueType::DOUBLE || imSc)) {
        keel::vmath::pack_complex_strided<keel::f64>(
            reSc ? &reS : re.data<keel::f64>(), reSc ? 0u : 1u,
            imSc ? &imS : im.data<keel::f64>(), imSc ? 0u : 1u,
            dst, n);
        return r;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> rev = reSc ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(re, scratch);
    const keel::ArrayRef<keel::f64> imv = imSc ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(im, scratch);
    keel::vmath::pack_complex_strided<keel::f64>(
        reSc ? &reS : rev.data(), reSc ? 0u : 1u,
        imSc ? &imS : imv.data(), imSc ? 0u : 1u,
        dst, n);
    return r;
}

Value cplxpair(const Value &x, keel::f64 tol, keel::i32 dim, keel::Allocator *mr)
{
    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    if (x.isEmpty())
        return createLike(x, isSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    if (keel::is_nan(tol) || tol < 0.0 || tol >= 1.0) {
        throw Error("cplxpair: tolerance must be a real scalar in [0, 1)",
                    0, 0, "cplxpair", "", "numkit:cplxpair:WrongTol");
    }

    const keel::i32 d = resolveDim(x, dim, "cplxpair");
    const auto ext = bnoExtentForDim(x.dims(), d);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto cxIn = coerce::viewComplex(x, scratch);
    Value out = createLikeUninit(x, ValueType::COMPLEX, mr);
    if (!keel::vmath::cplxpair_bno_c64(
            cxIn.data(), ext.B, ext.N, ext.O, tol, out.dataMut<keel::c64>(), scratch.allocator())) {
        throw Error("cplxpair: complex numbers could not be paired into complex conjugate pairs",
                    0, 0, "cplxpair", "", "numkit:cplxpair:ComplexValuesPaired");
    }
    Value res = coerce::narrowComplex(out, mr);
    return isSingle ? coerce::narrowDoubleToSingle(res, mr) : res;
}

Value cplxpair(const Value &x, keel::Allocator *mr)
{
    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    const keel::f64 epsVal = isSingle
        ? keel::as<keel::f64>(keel::Limits<keel::f32>::kEpsilon)
        : keel::Limits<keel::f64>::kEpsilon;
    return cplxpair(x, 100.0 * epsVal, 0, mr);
}

Value cplxpair(const Value &x, const Value &tol, const Value &dim, keel::Allocator *mr)
{
    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    const keel::f64 epsVal = isSingle
        ? keel::as<keel::f64>(keel::Limits<keel::f32>::kEpsilon)
        : keel::Limits<keel::f64>::kEpsilon;
    const keel::f64 tolVal = (tol.isUnset() || tol.isEmpty())
        ? (100.0 * epsVal)
        : argcheck::expectedReal(tol, 2u, "tol", "cplxpair");
    const keel::i32 dimVal = (dim.isUnset() || dim.isEmpty())
        ? 0
        : argcheck::dimArg(dim, "cplxpair");
    return cplxpair(x, tolVal, dimVal, mr);
}

Value isreal(const Value &x, keel::Allocator *mr)
{
    const bool realData = (x.isNumeric() || x.isLogical() || x.isChar()) && !x.isComplex();
    return Value::logicalScalar(realData, mr);
}

Value unwrap(const Value &p, keel::f64 tol, keel::i32 dim, keel::Allocator *mr)
{
    argcheck::require(p, "unwrap", "P", 1, argcheck::kRealFloat | argcheck::ClsLog | argcheck::ClsChr, argcheck::Attr::Real);
    const bool isSingle = (p.type() == ValueType::SINGLE);
    if (p.isEmpty())
        return isSingle ? createLike(p, ValueType::SINGLE, mr) : coerce::toDoubleValue(p, mr);

    const keel::i32 d = (dim <= 0) ? resolveDim(p, 0, "unwrap") : dim;
    Value out = coerce::toDoubleValue(p, mr);
    if (keel::as<keel::usize>(d) > keel::as<keel::usize>(out.dims().ndim()))
        return isSingle ? coerce::narrowDoubleToSingle(out, mr) : out;
    const auto ext = bnoExtentForDim(out.dims(), d);
    if (ext.N <= 1u || ext.B == 0u || ext.O == 0u)
        return isSingle ? coerce::narrowDoubleToSingle(out, mr) : out;
    keel::vmath::unwrap_bno_f64(out.dataMut<keel::f64>(), ext.B, ext.N, ext.O, keel::abs(tol));
    return isSingle ? coerce::narrowDoubleToSingle(out, mr) : out;
}

Value unwrap(const Value &p, const Value &tol, const Value &dim, keel::Allocator *mr)
{
    const keel::f64 tolVal = (tol.isUnset() || tol.isEmpty())
        ? keel::kPi
        : argcheck::expectedReal(tol, 2u, "tol", "unwrap");
    const keel::i32 dimVal = (dim.isUnset() || dim.isEmpty())
        ? 0
        : argcheck::dimArg(dim, "unwrap");
    return unwrap(p, tolVal, dimVal, mr);
}

} // namespace numkit::math
