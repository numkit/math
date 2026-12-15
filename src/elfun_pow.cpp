// src/elfun_pow.cpp
//
// Multi-output log2, pow2(f, e), nthroot, pow, and realpow.

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

#include "elfun_dispatch.hpp"
#include "math_elfun_internal.hpp"

namespace numkit::math {

void log2(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty())
        return;
    if (outs.size() == 1u) {
        outs[0] = log2(x, &outs[0], mr);
        return;
    }

    const keel::usize n = x.numel();
    if (n == 0u) {
        if (x.type() == ValueType::COMPLEX_SINGLE) {
            outs[0] = createLike(x, ValueType::COMPLEX_SINGLE, mr);
        } else if (x.type() == ValueType::COMPLEX) {
            outs[0] = createLike(x, ValueType::COMPLEX, mr);
        } else if (x.type() == ValueType::SINGLE) {
            outs[0] = createLike(x, ValueType::SINGLE, mr);
        } else {
            outs[0] = createLike(x, ValueType::DOUBLE, mr);
        }
        outs[1] = createLike(x, (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE)
                                   ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        return;
    }

    if (x.type() == ValueType::COMPLEX_SINGLE) {
        Value f = elfun_detail::allocOrSteal(x, ValueType::COMPLEX_SINGLE, &outs[0], mr);
        Value e = createLikeUninit(x, ValueType::DOUBLE, mr);
        keel::vmath::frexp_c32(x.data<keel::c32>(), f.dataMut<keel::c32>(), e.dataMut<keel::f64>(), n);
        outs[0] = elfun_detail::finishComplexResult(keel::move(f), mr);
        outs[1] = numkit::coerce::narrowDoubleToSingle(e, mr);
        return;
    }
    if (x.type() == ValueType::COMPLEX) {
        if (x.isScalar()) {
            const keel::c64 z = coerce::toComplex(x);
            keel::c64 fv{};
            keel::f64 ev = 0.0;
            keel::vmath::frexp_c64(&z, &fv, &ev, 1u);
            outs[0] = coerce::narrowComplex(Value::complexScalar(fv, mr), mr);
            outs[1] = Value::scalar(ev, mr);
            return;
        }
        Value f = elfun_detail::allocOrSteal(x, ValueType::COMPLEX, &outs[0], mr);
        Value e = createLikeUninit(x, ValueType::DOUBLE, mr);
        keel::vmath::frexp_c64(x.data<keel::c64>(), f.dataMut<keel::c64>(), e.dataMut<keel::f64>(), n);
        outs[0] = elfun_detail::finishComplexResult(keel::move(f), mr);
        outs[1] = keel::move(e);
        return;
    }

    if (x.type() == ValueType::SINGLE) {
        Value f = elfun_detail::allocOrSteal(x, ValueType::SINGLE, &outs[0], mr);
        Value e = createLikeUninit(x, ValueType::DOUBLE, mr);
        keel::vmath::frexp_f32(x.data<keel::f32>(), f.dataMut<keel::f32>(), e.dataMut<keel::f64>(), n);
        outs[0] = keel::move(f);
        outs[1] = numkit::coerce::narrowDoubleToSingle(e, mr);
        return;
    }

    if (x.isScalar()) {
        const keel::f64 v = x.toScalar();
        keel::i32 ei = 0;
        const keel::f64 fv = keel::is_finite(v) ? keel::frexp(v, &ei) : v;
        outs[0] = Value::scalar(fv, mr);
        outs[1] = Value::scalar(keel::as<keel::f64>(ei), mr);
        return;
    }

    Value f = elfun_detail::allocOrSteal(x, ValueType::DOUBLE, &outs[0], mr);
    Value e = createLikeUninit(x, ValueType::DOUBLE, mr);
    keel::f64 *fd = f.dataMut<keel::f64>();
    keel::f64 *ed = e.dataMut<keel::f64>();
    if (x.type() == ValueType::DOUBLE) {
        keel::vmath::frexp_f64(x.data<keel::f64>(), fd, ed, n);
    } else {
        coerce::copyAsDouble(x, fd);
        keel::vmath::frexp_f64(fd, fd, ed, n);
    }
    outs[0] = keel::move(f);
    outs[1] = keel::move(e);
}

Value pow2(const Value &f, const Value &e, keel::Allocator *mr)
{
    if (e.isUnset())
        return pow2(f, nullptr, mr);
    if (!f.isEmpty() && !e.isEmpty() && !f.isComplex() && !e.isComplex() && e.isScalar()) {
        const keel::f64 ef = keel::floor(e.toScalar());
        if (f.type() == ValueType::DOUBLE && e.type() == ValueType::DOUBLE &&
            ef >= -1021.0 && ef <= 1022.0) {
            const keel::f64 scale = keel::ldexp(1.0, keel::as<keel::i32>(ef));
            if (f.isScalar())
                return Value::scalar(f.toScalar() * scale, mr);
            Value r = createLikeUninit(f, ValueType::DOUBLE, mr);
            keel::vmath::scale<keel::f64>(f.data<keel::f64>(), scale, r.dataMut<keel::f64>(), f.numel());
            return r;
        }
        if (f.type() == ValueType::SINGLE &&
            (e.type() == ValueType::SINGLE || e.type() == ValueType::DOUBLE) &&
            ef >= -125.0 && ef <= 126.0) {
            const keel::f32 scale = keel::as<keel::f32>(keel::ldexp(1.0, keel::as<keel::i32>(ef)));
            Value r = createLikeUninit(f, ValueType::SINGLE, mr);
            keel::vmath::scale<keel::f32>(f.data<keel::f32>(), scale, r.dataMut<keel::f32>(), f.numel());
            return r;
        }
    }
    return elementwiseDouble(f, e,
        [](keel::f64 ff, keel::f64 ee) {
            return keel::ldexp(ff, keel::as<keel::i32>(keel::floor(ee)));
        }, mr);
}

Value nthroot(const Value &x, const Value &n, keel::Allocator *mr)
{
    argcheck::require(x, "nthroot", "X", 1, argcheck::kRealFloat | argcheck::ClsLog | argcheck::ClsChr, argcheck::Attr::Real);
    argcheck::require(n, "nthroot", "N", 2, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    const bool outSingle = (x.type() == ValueType::SINGLE || n.type() == ValueType::SINGLE);
    if (x.isEmpty() || n.isEmpty())
        return emptyResultForBinary(x, n, outSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    if (x.isScalar() && n.isScalar()) {
        keel::f64 out = 0.0;
        if (!keel::nthroot_odd_checked(x.toScalar(), n.toScalar(), out))
            throw Error("nthroot: if X is negative, N must be an odd integer.",
                        0, 0, "nthroot", "", "numkit:nthroot:NegXNotOddInt");
        if (outSingle) {
            Value r = Value::matrixUninit(1u, 1u, ValueType::SINGLE, mr);
            r.dataMut<keel::f32>()[0] = keel::as<keel::f32>(out);
            return r;
        }
        return Value::scalar(out, mr);
    }

    Dims outD;
    if (x.isScalar()) outD = n.dims();
    else if (n.isScalar() || x.dims() == n.dims()) outD = x.dims();
    else validateBroadcastDimsOrThrow(x, n, outD, "nthroot");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    const keel::ArrayRef<keel::f64> nv = coerce::viewDouble(n, scratch);
    Value res = createForDimsUninit(outD, ValueType::DOUBLE, mr);
    bool ok = false;
    if (x.dims() == n.dims()) {
        ok = keel::vmath::try_nthroot_f64(xv.data(), 1u, nv.data(), 1u, res.dataMut<keel::f64>(), outD.numel());
    } else if (n.isScalar()) {
        ok = keel::vmath::try_nthroot_f64(xv.data(), 1u, nv.data(), 0u, res.dataMut<keel::f64>(), outD.numel());
    } else if (x.isScalar()) {
        ok = keel::vmath::try_nthroot_f64(xv.data(), 0u, nv.data(), 1u, res.dataMut<keel::f64>(), outD.numel());
    } else {
        keel::usize bufX[Dims::kMaxRank], bufN[Dims::kMaxRank], bufOut[Dims::kMaxRank];
        const keel::usize nX = keel::as<keel::usize>(x.dims().ndim());
        const keel::usize nN = keel::as<keel::usize>(n.dims().ndim());
        const keel::usize nO = keel::as<keel::usize>(outD.ndim());
        x.dims().toPaddedArray(keel::MutArrayRef<keel::usize>(bufX, nX), 1u);
        n.dims().toPaddedArray(keel::MutArrayRef<keel::usize>(bufN, nN), 1u);
        outD.toPaddedArray(keel::MutArrayRef<keel::usize>(bufOut, nO), 1u);
        ok = keel::vmath::try_nthroot_nd_f64(
            xv.data(), keel::ArrayRef<keel::usize>(bufX, nX),
            nv.data(), keel::ArrayRef<keel::usize>(bufN, nN),
            res.dataMut<keel::f64>(), keel::ArrayRef<keel::usize>(bufOut, nO));
    }
    if (!ok)
        throw Error("nthroot: if X is negative, N must be an odd integer.",
                    0, 0, "nthroot", "", "numkit:nthroot:NegXNotOddInt");
    return numkit::coerce::narrowDoubleToSingleIf(res, outSingle, mr);
}

Value pow(const Value &x, const Value &y, keel::Allocator *mr)
{
    if (!x.isComplex() && !y.isComplex()
        && x.type() == ValueType::DOUBLE && y.type() == ValueType::DOUBLE
        && !x.isEmpty() && !y.isEmpty()) {
        const bool xs = x.isScalar();
        const bool ys = y.isScalar();
        if (xs && ys)
            return Value::scalar(keel::pow(x.toScalar(), y.toScalar()), mr);
        if (!xs && ys) {
            const keel::f64 expVal = y.toScalar();
            if (x.data<keel::f64>()[0] >= 0.0 || expVal == keel::floor(expVal)) {
                Value r = createLikeUninit(x, ValueType::DOUBLE, mr);
                keel::vmath::pow_scalar(x.data<keel::f64>(), expVal, r.dataMut<keel::f64>(), x.numel());
                return r;
            }
        }
        if (xs && !ys && x.toScalar() >= 0.0) {
            Value r = createLikeUninit(y, ValueType::DOUBLE, mr);
            keel::vmath::scalar_pow(x.toScalar(), y.data<keel::f64>(), r.dataMut<keel::f64>(), y.numel());
            return r;
        }
        if (!xs && !ys && x.dims() == y.dims()) {
            Value r = createLikeUninit(x, ValueType::DOUBLE, mr);
            keel::vmath::pow(x.data<keel::f64>(), y.data<keel::f64>(), r.dataMut<keel::f64>(), x.numel());
            return r;
        }
    }
    return elementwiseDouble(x, y, [](keel::f64 xx, keel::f64 yy) { return keel::pow(xx, yy); }, mr);
}

Value realpow(const Value &x, const Value &y, keel::Allocator *mr)
{
    auto checkPair = [](keel::f64 xx, keel::f64 yy) {
        if (xx < 0.0 && yy != keel::floor(yy)) {
            throw Error("realpow produced complex result — use power(.^) instead");
        }
        return keel::pow(xx, yy);
    };
    return elementwiseDouble(x, y, checkPair, mr);
}

} // namespace numkit::math
