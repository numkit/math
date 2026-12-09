// PRIVATE (src-level) internal helpers for modules/math quad & geom domains.
// Never part of the public <numkit/math.hpp> API.

#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <stem/geom.h>
#include <stem/quad.h>

#include <numkit/math.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::math::detail {

struct MqPluginFnBridge {
    PluginContext *ctx;
    const Value *fn;

    void operator()(keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou, keel::Allocator *) const
    {
        ctx->callFunctionHandleInto(*fn, ar, {}, ou);
    }
};

inline keel::i32 mq_firstNonSingletonDim(const Dims &d) noexcept
{
    for (keel::i32 k = 0; k < d.ndim(); ++k) {
        if (d.dim(k) > 1u) return k + 1;
    }
    return 1;
}

inline void mq_axisStrides(const Dims &d, keel::i32 dim1Based, keel::usize &inner,
                           keel::usize &axisLen, keel::usize &outer) noexcept
{
    const keel::i32 dim0 = dim1Based - 1;
    axisLen = d.dim(dim0);
    inner = 1u;
    for (keel::i32 k = 0; k < dim0; ++k) inner *= d.dim(k);
    outer = d.trailingProduct(dim0 + 1);
}

inline void mq_splitComplex(const Value &f, Value &reOut, Value &imOut, keel::Allocator *mr)
{
    reOut = Value::forDimsUninit(f.dims(), ValueType::DOUBLE, mr);
    imOut = Value::forDimsUninit(f.dims(), ValueType::DOUBLE, mr);
    const keel::usize n = f.numel();
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::c64> cd = f.viewComplex(scratch);
        keel::vmath::real(cd.data(), reOut.doubleDataMut(), n);
        keel::vmath::imag(cd.data(), imOut.doubleDataMut(), n);
    }
}

inline Value mq_combineComplex(const Value &re, const Value &im, keel::Allocator *mr)
{
    Value out = Value::forDimsUninit(re.dims(), ValueType::COMPLEX, mr);
    const keel::usize n = out.numel();
    if (n > 0u) {
        keel::vmath::pack_complex<keel::f64>(re.doubleData(), im.doubleData(), out.complexDataMut(), n);
    }
    return out;
}

inline void mq_fillGk15Nodes(keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.size() >= 1u) {
        Value xk = Value::matrixUninit(1u, 15u, ValueType::DOUBLE, mr);
        keel::copy_n(stem::quad::kKronrodX.data(), 15u, xk.doubleDataMut());
        outs[0] = keel::move(xk);
    }
    if (outs.size() >= 2u) {
        Value wk = Value::matrixUninit(1u, 15u, ValueType::DOUBLE, mr);
        keel::copy_n(stem::quad::kKronrodW.data(), 15u, wk.doubleDataMut());
        outs[1] = keel::move(wk);
    }
    if (outs.size() >= 3u) {
        Value wg = Value::matrixUninit(1u, 7u, ValueType::DOUBLE, mr);
        keel::copy_n(stem::quad::kGaussW.data(), 7u, wg.doubleDataMut());
        outs[2] = keel::move(wg);
    }
}

inline keel::f64 mq_finiteRealScalar(const Value &v, keel::i32 argNum, keel::StringRef argName,
                                     keel::StringRef fn, keel::StringRef badTag)
{
    const keel::f64 d = argcheck::expectedReal(v, argNum, argName, fn);
    if (!keel::is_finite(d)) {
        throw Error(keel::format("{}: {} must be finite", fn, argName),
                    0, 0, fn, "", keel::format("numkit:{}:{}", fn, badTag));
    }
    return d;
}

inline void mq_parseQuadOpts(keel::ArrayRef<Value> opts, keel::StringRef fn, bool allowMethod,
                             keel::f64 &absTol, keel::f64 &relTol)
{
    absTol = 1e-10;
    relTol = 0.0;
    if ((opts.size() & 1u) != 0u) {
        throw Error(keel::format("{}: option name without a value", fn),
                    0, 0, fn, "", keel::format("numkit:{}:nvMismatch", fn));
    }
    for (keel::usize i = 0u; i + 1u < opts.size(); i += 2u) {
        if (!opts[i].isText()) {
            throw Error(keel::format("{}: expected option name (text)", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
        }
        keel::String key = opts[i].toString();
        key.to_ascii_lower_in_place();
        if (key == "abstol") {
            absTol = argcheck::expectedReal(opts[i + 1u], keel::as<keel::i32>(i + 2u), "AbsTol", fn);
        } else if (key == "reltol") {
            relTol = argcheck::expectedReal(opts[i + 1u], keel::as<keel::i32>(i + 2u), "RelTol", fn);
        } else if (allowMethod && key == "method") {
            argcheck::expectedChoice(opts[i + 1u], {"auto", "tiled", "iterated"},
                                     keel::as<keel::i32>(i + 2u), "Method", fn);
        } else {
            throw Error(keel::format("{}: unsupported option '{}'", fn, key),
                        0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
        }
    }
    if (!keel::is_finite(absTol) || !keel::is_finite(relTol) || absTol < 0.0 || relTol < 0.0 ||
        (absTol == 0.0 && relTol == 0.0)) {
        throw Error(keel::format("{}: tolerance must be positive", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badTol", fn));
    }
}

inline keel::c64 mq_evalArgsScalar(FnHandle fn, keel::ArrayRef<Value> args, bool &sawComplex,
                                   keel::Allocator *mr)
{
    Value out[1];
    fn(args, keel::MutArrayRef<Value>(out, 1u), mr);
    if (out[0].isComplex()) {
        sawComplex = true;
        return out[0].toComplex();
    }
    return keel::c64(out[0].toScalar(), 0.0);
}

inline bool mq_evalBatch2(FnHandle fn, keel::ArrayRef<keel::f64> xs, keel::ArrayRef<keel::f64> ys,
                          keel::MutArrayRef<keel::c64> outBuf, bool &sawComplex,
                          keel::Allocator *mr)
{
    try {
        Value xMat = Value::matrixUninit(15u, 15u, ValueType::DOUBLE, mr);
        Value yMat = Value::matrixUninit(15u, 15u, ValueType::DOUBLE, mr);
        keel::copy_n(xs.data(), 225u, xMat.doubleDataMut());
        keel::copy_n(ys.data(), 225u, yMat.doubleDataMut());
        Value xy[2] = {keel::move(xMat), keel::move(yMat)};
        Value out[1];
        fn(keel::ArrayRef<Value>(xy, 2u), keel::MutArrayRef<Value>(out, 1u), mr);
        if (out[0].numel() == 225u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            if (out[0].isComplex()) {
                sawComplex = true;
                keel::copy_n(out[0].viewComplex(scratch).data(), 225u, outBuf.data());
                return true;
            }
            if (out[0].isNumeric() || out[0].isLogical()) {
                const auto dv = out[0].viewDouble(scratch);
                for (keel::usize k = 0u; k < 225u; ++k) outBuf[k] = keel::c64(dv[k], 0.0);
                return true;
            }
        } else if (out[0].isScalar() && (out[0].isNumeric() || out[0].isLogical())) {
            const keel::c64 cv = out[0].isComplex()
                ? (sawComplex = true, out[0].toComplex())
                : keel::c64(out[0].toScalar(), 0.0);
            for (keel::usize k = 0u; k < 225u; ++k) outBuf[k] = cv;
            return true;
        }
        return false;
    } catch (...) {
        return false;
    }
}

inline void mq_emitQuadResult(const keel::Result<stem::quad::IntegralResultC64> &res,
                              bool sawComplex, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (res.is_ok()) {
        const keel::c64 v = res->value;
        if (outs.size() >= 1u) {
            outs[0] = (sawComplex && v.imag() != 0.0)
                ? Value::complexScalar(v.real(), v.imag(), mr)
                : Value::scalar(v.real(), mr);
        }
        if (outs.size() >= 2u) outs[1] = Value::scalar(res->err_bound, mr);
    } else {
        if (outs.size() >= 1u) outs[0] = Value::scalar(keel::kNaN, mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(keel::kNaN, mr);
    }
}

inline void mq_gradientND(const Value &f, keel::ArrayRef<Value> opts,
                          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize nout = outs.size();
    const Dims &shape = f.dims();
    const keel::i32 rank = shape.ndim();
    const Value fs = numkit::toDoubleArray(f, mr);
    const keel::usize total = f.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    for (keel::usize o = 0u; o < nout; ++o) {
        const keel::i32 dim0 = (o == 0u) ? 1 : (o == 1u) ? 0 : keel::as<keel::i32>(o);
        if (dim0 >= rank) {
            throw Error("gradient: too many output arguments for input dimensionality",
                        0, 0, "gradient", "", "numkit:gradient:nargout");
        }
        keel::usize inner = 1u, axisLen = 1u, outer = 1u;
        mq_axisStrides(shape, dim0 + 1, inner, axisLen, outer);
        Value out = Value::forDims(shape, ValueType::DOUBLE, mr);
        const Value *sp = (opts.size() == 1u) ? &opts[0] : ((o < opts.size()) ? &opts[o] : nullptr);
        if (sp && !sp->isScalar()) {
            argcheck::requireNumericOrLogical(*sp, "gradient", "h", keel::as<keel::i32>(o + 2u),
                                            argcheck::Attr::Real);
            if (sp->numel() != axisLen) {
                throw Error("gradient: spacing vector length must match axis length",
                            0, 0, "gradient", "", "numkit:gradient:lengthMismatch");
            }
            (void)stem::quad::gradient_along_axis_coords(
                {fs.doubleData(), total}, sp->viewDouble(scratch), inner, axisLen, outer,
                {out.doubleDataMut(), total});
        } else {
            const keel::f64 h = sp ? argcheck::expectedReal(*sp, keel::as<keel::i32>(o + 2u), "h", "gradient") : 1.0;
            if (!(h > 0.0) || !keel::is_finite(h)) {
                throw Error("gradient: spacing arguments must be positive",
                            0, 0, "gradient", "", "numkit:gradient:badSpacing");
            }
            (void)stem::quad::gradient_along_axis(
                {fs.doubleData(), total}, inner, axisLen, outer, h, {out.doubleDataMut(), total});
        }
        outs[o] = keel::move(out);
    }
}

inline void mg_checkBoolScalar(const Value &v, keel::i32 argNum, keel::StringRef argName,
                               keel::StringRef fn)
{
    if (v.isLogical()) {
        if (!v.isScalar()) {
            throw Error(keel::format("{}: input {} ({}) must be a logical or 0/1 scalar", fn, argNum, argName),
                        0, 0, fn, "", keel::format("numkit:{}:{}NotScalar", fn, argName));
        }
        return;
    }
    argcheck::expectedFlag01(argcheck::expectedReal(v, argNum, argName, fn), argNum, argName, fn);
}

inline Value mg_iota1Based(keel::usize n, keel::Allocator *mr)
{
    Value out = Value::matrixUninit(n, 1u, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize i = 0u; i < n; ++i) dst[i] = keel::as<keel::f64>(i + 1u);
    return out;
}

inline void mg_extractXY(const Value &x, const Value &y, keel::StringRef fn, bool allowSingleMat,
                         keel::ArenaTemp &scratch, keel::ArrayRef<keel::f64> &xv,
                         keel::ArrayRef<keel::f64> &yv, keel::usize &nPts)
{
    if (allowSingleMat && y.isUnset()) {
        argcheck::requireNumericOrLogical(x, fn, "P", 1, argcheck::Attr::Real | argcheck::Attr::Matrix2D);
        if (x.dims().cols() != 2u) {
            throw Error(keel::format("{}: single matrix input must have 2 columns", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidPoints", fn));
        }
        nPts = x.dims().rows();
        const auto all = x.viewDouble(scratch);
        xv = all.slice(0u, nPts);
        yv = all.slice(nPts, nPts);
        return;
    }
    argcheck::requireNumericOrLogical(x, fn, "x", 1, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(y, fn, "y", 2, argcheck::Attr::Real);
    nPts = x.numel();
    if (y.numel() != nPts) {
        throw Error(keel::format("{}: x and y must have the same numel", fn),
                    0, 0, fn, "", keel::format("numkit:{}:shape", fn));
    }
    xv = x.viewDouble(scratch);
    yv = y.viewDouble(scratch);
}

inline void mg_resolveBoundaryArgs(const Value &x, const Value &y, const Value &shrinkVal,
                                   keel::ArenaTemp &scratch, keel::ArrayRef<keel::f64> &xv,
                                   keel::ArrayRef<keel::f64> &yv, keel::usize &nPts,
                                   keel::f64 &shrink)
{
    shrink = 0.5;
    if (x.dims().cols() == 2u && x.dims().rows() > 1u && (y.isUnset() || y.isScalar()) &&
        shrinkVal.isUnset()) {
        mg_extractXY(x, Value(), "boundary", true, scratch, xv, yv, nPts);
        if (!y.isUnset()) {
            shrink = argcheck::expectedReal(y, 2, "s", "boundary");
            argcheck::expectedBetween(shrink, 0.0, 1.0, 2, "s", "boundary");
        }
        return;
    }
    if (y.isUnset()) {
        throw Error("boundary: not enough input arguments", 0, 0, "boundary", "", "numkit:boundary:nargin");
    }
    mg_extractXY(x, y, "boundary", false, scratch, xv, yv, nPts);
    if (!shrinkVal.isUnset()) {
        shrink = argcheck::expectedReal(shrinkVal, 3, "s", "boundary");
        argcheck::expectedBetween(shrink, 0.0, 1.0, 3, "s", "boundary");
    }
}

inline void mg_resolveDsearchnArgs(const Value &p, const Value &a1, const Value &a2,
                                   const Value &a3, const Value *&pqVal, const Value *&tVal,
                                   bool &hasOutVal, keel::f64 &outVal)
{
    argcheck::requireNumericOrLogical(p, "dsearchn", "P", 1, argcheck::Attr::Real | argcheck::Attr::Matrix2D);
    argcheck::requireNumericOrLogical(a1, "dsearchn", "a1", 2, argcheck::Attr::Real | argcheck::Attr::Matrix2D);
    pqVal = &a1;
    tVal = nullptr;
    hasOutVal = false;
    outVal = 0.0;
    if (a2.isUnset()) {
        if (a1.dims().cols() != p.dims().cols()) {
            throw Error("dsearchn: PQ must match P columns", 0, 0, "dsearchn", "", "numkit:dsearchn:dimMismatch");
        }
        return;
    }
    if (a1.dims().cols() != p.dims().cols()) {
        argcheck::requireNumericOrLogical(a2, "dsearchn", "PQ", 3, argcheck::Attr::Real | argcheck::Attr::Matrix2D);
        tVal = &a1;
        pqVal = &a2;
        if (!a3.isUnset()) {
            hasOutVal = true;
            outVal = argcheck::expectedReal(a3, 4, "outval", "dsearchn");
        }
    } else {
        if (!a3.isUnset()) {
            throw Error("dsearchn: too many input arguments", 0, 0, "dsearchn", "", "numkit:dsearchn:maxnargin");
        }
        hasOutVal = true;
        outVal = argcheck::expectedReal(a2, 3, "outval", "dsearchn");
    }
    if (pqVal->dims().cols() != p.dims().cols()) {
        throw Error("dsearchn: PQ must match P columns", 0, 0, "dsearchn", "", "numkit:dsearchn:dimMismatch");
    }
}

} // namespace numkit::math::detail
