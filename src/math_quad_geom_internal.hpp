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
            keel::discard(stem::quad::gradient_along_axis_coords(
                {fs.doubleData(), total}, sp->viewDouble(scratch), inner, axisLen, outer,
                {out.doubleDataMut(), total}));
        } else {
            const keel::f64 h = sp ? argcheck::expectedReal(*sp, keel::as<keel::i32>(o + 2u), "h", "gradient") : 1.0;
            if (!(h > 0.0) || !keel::is_finite(h)) {
                throw Error("gradient: spacing arguments must be positive",
                            0, 0, "gradient", "", "numkit:gradient:badSpacing");
            }
            keel::discard(stem::quad::gradient_along_axis(
                {fs.doubleData(), total}, inner, axisLen, outer, h, {out.doubleDataMut(), total}));
        }
        outs[o] = keel::move(out);
    }
}

inline Value mq_resolveCallable(const Value &fn, PluginContext *ctx,
                                keel::StringRef callerName, keel::Allocator *&mr)
{
    PluginContext::requireContext(ctx, callerName, mr);
    if (fn.isFuncHandle()) return fn;
    if (fn.isText()) {
        const keel::String name = fn.toString();
        if (!name.empty()) return Value::funcHandle(name.as_ref(), mr);
    }
    throw Error(keel::format_small<192>("{}: 1st argument must be a function handle", callerName).c_str(),
                0, 0, callerName, "", keel::format_small<96>("numkit:{}:fnType", callerName));
}

inline keel::c64 mq_finiteComplexScalar(const Value &v, keel::i32 argNum, keel::StringRef argName,
                                        keel::StringRef fn)
{
    argcheck::requireNumericOrLogical(v, fn, argName, argNum);
    if (!v.isScalar()) {
        throw Error(keel::format("{}: {} must be a scalar", fn, argName),
                    0, 0, fn, "", keel::format("numkit:{}:badBounds", fn));
    }
    const keel::c64 z = v.isComplex() ? v.toComplex() : keel::c64(v.toScalar(), 0.0);
    if (!keel::is_finite(z.real()) || !keel::is_finite(z.imag())) {
        throw Error(keel::format("{}: bounds must be finite", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badBounds", fn));
    }
    return z;
}

inline void mq_parseIntegralOpts(keel::ArrayRef<Value> opts, keel::f64 &absTol, keel::f64 &relTol,
                                 keel::Array<keel::c64> &waypoints, bool &arrayValued,
                                 keel::ArenaTemp &scratch)
{
    absTol = 1e-10;
    relTol = 0.0;
    arrayValued = false;
    if ((opts.size() & 1u) != 0u) {
        throw Error("integral: option name without a value",
                    0, 0, "integral", "", "numkit:integral:badFlag");
    }
    for (keel::usize i = 0u; i + 1u < opts.size(); i += 2u) {
        if (!opts[i].isText()) {
            throw Error("integral: expected option name (text)",
                        0, 0, "integral", "", "numkit:integral:badFlag");
        }
        keel::String key = opts[i].toString();
        key.to_ascii_lower_in_place();
        const keel::i32 valArgNum = keel::as<keel::i32>(i + 5u);
        if (key == "abstol") {
            absTol = argcheck::expectedReal(opts[i + 1u], valArgNum, "AbsTol", "integral");
        } else if (key == "reltol") {
            relTol = argcheck::expectedReal(opts[i + 1u], valArgNum, "RelTol", "integral");
        } else if (key == "arrayvalued") {
            arrayValued = (argcheck::expectedReal(opts[i + 1u], valArgNum, "ArrayValued", "integral") != 0.0);
        } else if (key == "waypoints") {
            const Value &wp = opts[i + 1u];
            argcheck::requireNumericOrLogical(wp, "integral", "Waypoints", valArgNum);
            if (!wp.isEmpty()) {
                if (wp.isComplex()) {
                    const auto cv = wp.viewComplex(scratch);
                    for (keel::usize k = 0u; k < cv.size(); ++k) {
                        if (!keel::is_finite(cv[k].real()) || !keel::is_finite(cv[k].imag())) {
                            throw Error("integral: Waypoints must be finite",
                                        0, 0, "integral", "", "numkit:integral:badWaypoints");
                        }
                        waypoints.push_back(cv[k]);
                    }
                } else {
                    const auto dv = wp.viewDouble(scratch);
                    for (keel::usize k = 0u; k < dv.size(); ++k) {
                        if (!keel::is_finite(dv[k])) {
                            throw Error("integral: Waypoints must be finite",
                                        0, 0, "integral", "", "numkit:integral:badWaypoints");
                        }
                        waypoints.push_back(keel::c64(dv[k], 0.0));
                    }
                }
            }
        } else {
            throw Error("integral: unsupported option",
                        0, 0, "integral", "", "numkit:integral:badFlag");
        }
    }
    if (!keel::is_finite(absTol) || !keel::is_finite(relTol) || absTol <= 0.0 || relTol < 0.0) {
        throw Error("integral: absTol must be positive",
                    0, 0, "integral", "", "numkit:integral:badTol");
    }
}

inline Value mq_evalIntegral3VariableBounds(FnHandle fn, keel::f64 a, keel::f64 b,
                                            const Value &cArg, const Value &dArg,
                                            const Value &eArg, const Value &fArg,
                                            keel::f64 absTol, keel::f64 relTol,
                                            PluginContext *ctx, keel::Allocator *mr)
{
    const bool cIsFn = cArg.isFuncHandle();
    const bool dIsFn = dArg.isFuncHandle();
    const bool eIsFn = eArg.isFuncHandle();
    const bool fIsFn = fArg.isFuncHandle();
    const keel::f64 cScalar = cIsFn ? 0.0 : mq_finiteRealScalar(cArg, 4, "c", "integral3", "badBounds");
    const keel::f64 dScalar = dIsFn ? 0.0 : mq_finiteRealScalar(dArg, 5, "d", "integral3", "badBounds");
    const keel::f64 eScalar = eIsFn ? 0.0 : mq_finiteRealScalar(eArg, 6, "e", "integral3", "badBounds");
    const keel::f64 fScalar = fIsFn ? 0.0 : mq_finiteRealScalar(fArg, 7, "f", "integral3", "badBounds");
    if (a == b) return Value::scalar(0.0, mr);

    const MqPluginFnBridge cBridge{ctx, &cArg};
    const MqPluginFnBridge dBridge{ctx, &dArg};
    const MqPluginFnBridge eBridge{ctx, &eArg};
    const MqPluginFnBridge fBridge{ctx, &fArg};
    const keel::f64 spanX = keel::max(1.0, keel::abs(b - a));
    const keel::f64 midAbs = (absTol > 0.0) ? keel::max(1e-14, (0.25 * absTol) / spanX) : 0.0;
    const keel::f64 midRel = (relTol > 0.0) ? (0.25 * relTol) : 0.0;
    bool sawComplex = false;

    auto outerFn = [&](keel::f64 xv) -> keel::c64 {
        bool dummy = false;
        Value xVal = Value::scalar(xv, mr);
        const keel::ArrayRef<Value> xArr(&xVal, 1u);
        const keel::f64 yLo = cIsFn ? mq_evalArgsScalar(cBridge, xArr, dummy, mr).real() : cScalar;
        const keel::f64 yHi = dIsFn ? mq_evalArgsScalar(dBridge, xArr, dummy, mr).real() : dScalar;
        if (!keel::is_finite(yLo) || !keel::is_finite(yHi)) return keel::c64(keel::kNaN, keel::kNaN);
        if (yLo == yHi) return keel::c64(0.0, 0.0);
        const keel::f64 spanY = keel::max(1.0, keel::abs(yHi - yLo));
        const keel::f64 innerAbs = (midAbs > 0.0) ? keel::max(1e-15, (0.25 * midAbs) / spanY) : 0.0;
        const keel::f64 innerRel = (midRel > 0.0) ? (0.25 * midRel) : 0.0;
        auto midFn = [&](keel::f64 yv) -> keel::c64 {
            Value xy[2] = {Value::scalar(xv, mr), Value::scalar(yv, mr)};
            const keel::ArrayRef<Value> xyArr(xy, 2u);
            const keel::f64 zLo = eIsFn ? mq_evalArgsScalar(eBridge, xyArr, dummy, mr).real() : eScalar;
            const keel::f64 zHi = fIsFn ? mq_evalArgsScalar(fBridge, xyArr, dummy, mr).real() : fScalar;
            if (!keel::is_finite(zLo) || !keel::is_finite(zHi)) return keel::c64(keel::kNaN, keel::kNaN);
            if (zLo == zHi) return keel::c64(0.0, 0.0);
            auto innerFn = [&](keel::f64 zv) -> keel::c64 {
                Value xyz[3] = {Value::scalar(xv, mr), Value::scalar(yv, mr), Value::scalar(zv, mr)};
                return mq_evalArgsScalar(fn, keel::ArrayRef<Value>(xyz, 3u), sawComplex, mr);
            };
            const auto ir = stem::quad::integral_err_c64(innerFn, zLo, zHi, innerAbs, innerRel, 16);
            return ir.is_ok() ? ir->value : keel::c64(keel::kNaN, keel::kNaN);
        };
        const auto mres = stem::quad::integral_err_c64(midFn, yLo, yHi, midAbs, midRel, 16);
        return mres.is_ok() ? mres->value : keel::c64(keel::kNaN, keel::kNaN);
    };
    const auto res = stem::quad::integral_err_c64(outerFn, a, b, absTol, relTol, 18);
    Value out;
    mq_emitQuadResult(res, sawComplex, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::math::detail
