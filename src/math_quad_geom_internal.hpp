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
#include <numkit/value/fn_handle.hpp>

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
        if (d.dim(k) != 1u) return k + 1;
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
        const keel::ArrayRef<keel::c64> cd = numkit::coerce::viewComplex(f, scratch);
        keel::vmath::real(cd.data(), reOut.dataMut<keel::f64>(), n);
        keel::vmath::imag(cd.data(), imOut.dataMut<keel::f64>(), n);
    }
}

inline Value mq_combineComplex(const Value &re, const Value &im, keel::Allocator *mr)
{
    Value out = Value::forDimsUninit(re.dims(), ValueType::COMPLEX, mr);
    const keel::usize n = out.numel();
    if (n > 0u) {
        keel::vmath::pack_complex<keel::f64>(re.data<keel::f64>(), im.data<keel::f64>(), out.dataMut<keel::c64>(), n);
    }
    return out;
}

inline void mq_fillGk15Nodes(keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.size() >= 1u) {
        Value xk = Value::matrixUninit(1u, 15u, ValueType::DOUBLE, mr);
        keel::copy_n(stem::quad::kKronrodX.data(), 15u, xk.dataMut<keel::f64>());
        outs[0] = keel::move(xk);
    }
    if (outs.size() >= 2u) {
        Value wk = Value::matrixUninit(1u, 15u, ValueType::DOUBLE, mr);
        keel::copy_n(stem::quad::kKronrodW.data(), 15u, wk.dataMut<keel::f64>());
        outs[1] = keel::move(wk);
    }
    if (outs.size() >= 3u) {
        Value wg = Value::matrixUninit(1u, 7u, ValueType::DOUBLE, mr);
        keel::copy_n(stem::quad::kGaussW.data(), 7u, wg.dataMut<keel::f64>());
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
            keel::discard(argcheck::expectedChoice(opts[i + 1u], {"auto", "tiled", "iterated"},
                                                   keel::as<keel::i32>(i + 2u), "Method", fn));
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
        return numkit::coerce::toComplex(out[0]);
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
        keel::copy_n(xs.data(), 225u, xMat.dataMut<keel::f64>());
        keel::copy_n(ys.data(), 225u, yMat.dataMut<keel::f64>());
        Value xy[2] = {keel::move(xMat), keel::move(yMat)};
        Value out[1];
        fn(keel::ArrayRef<Value>(xy, 2u), keel::MutArrayRef<Value>(out, 1u), mr);
        if (out[0].numel() == 225u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            if (out[0].isComplex()) {
                sawComplex = true;
                keel::copy_n(numkit::coerce::viewComplex(out[0], scratch).data(), 225u, outBuf.data());
                return true;
            }
            if (out[0].isNumeric() || out[0].isLogical()) {
                const auto dv = numkit::coerce::viewDouble(out[0], scratch);
                for (keel::usize k = 0u; k < 225u; ++k) outBuf[k] = keel::c64(dv[k], 0.0);
                return true;
            }
        } else if (out[0].isScalar() && (out[0].isNumeric() || out[0].isLogical())) {
            const keel::c64 cv = out[0].isComplex()
                ? (sawComplex = true, numkit::coerce::toComplex(out[0]))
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
    const Value fs = numkit::coerce::toDoubleValue(f, mr);
    const keel::usize total = f.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    const bool wantSingle = (f.type() == ValueType::SINGLE || f.type() == ValueType::COMPLEX_SINGLE);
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
                {fs.data<keel::f64>(), total}, numkit::coerce::viewDouble(*sp, scratch), inner, axisLen, outer,
                {out.dataMut<keel::f64>(), total}));
        } else {
            const keel::f64 h = sp ? argcheck::expectedReal(*sp, keel::as<keel::i32>(o + 2u), "h", "gradient") : 1.0;
            if (!(h > 0.0) || !keel::is_finite(h)) {
                throw Error("gradient: spacing arguments must be positive",
                            0, 0, "gradient", "", "numkit:gradient:badSpacing");
            }
            keel::discard(stem::quad::gradient_along_axis(
                {fs.data<keel::f64>(), total}, inner, axisLen, outer, h, {out.dataMut<keel::f64>(), total}));
        }
        outs[o] = numkit::coerce::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
    }
}

inline Value mq_resolveCallable(const Value &fn, PluginContext *ctx,
                                keel::StringRef callerName, keel::Allocator *&mr)
{
    PluginContext::requireContext(ctx, callerName, mr);
    if (fn.isFuncHandle()) return fn;
    if (fn.isText()) {
        const keel::String name = fn.toString();
        if (!name.empty()) return numkit::fn_handle::create(name.as_ref(), mr);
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
    const keel::c64 z = v.isComplex() ? numkit::coerce::toComplex(v) : keel::c64(v.toScalar(), 0.0);
    if (!keel::is_finite(z.real()) || !keel::is_finite(z.imag())) {
        throw Error(keel::format("{}: bounds must be finite", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badBounds", fn));
    }
    return z;
}

inline keel::c64 mq_boundComplexScalar(const Value &v, keel::i32 argNum, keel::StringRef argName,
                                       keel::StringRef fn)
{
    argcheck::requireNumericOrLogical(v, fn, argName, argNum);
    if (!v.isScalar()) {
        throw Error(keel::format("{}: {} must be a scalar", fn, argName),
                    0, 0, fn, "", keel::format("numkit:{}:badBounds", fn));
    }
    const keel::c64 z = v.isComplex() ? numkit::coerce::toComplex(v) : keel::c64(v.toScalar(), 0.0);
    if (keel::is_nan(z.real()) || keel::is_nan(z.imag()) ||
        (keel::is_inf(z.real()) && z.imag() != 0.0) || keel::is_inf(z.imag())) {
        throw Error(keel::format("{}: invalid integration limit", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badBounds", fn));
    }
    return z;
}

inline void mq_parseIntegralOpts(keel::ArrayRef<Value> opts, keel::f64 &absTol, keel::f64 &relTol,
                                 keel::Array<keel::c64> &waypoints, bool &arrayValued,
                                 keel::ArenaTemp &scratch,
                                 keel::StringRef fn = "integral", bool allowArrayValued = true)
{
    absTol = 1e-10;
    relTol = 0.0;
    arrayValued = false;
    if ((opts.size() & 1u) != 0u) {
        throw Error(keel::format("{}: option name without a value", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
    }
    for (keel::usize i = 0u; i + 1u < opts.size(); i = i + 2u) {
        if (!opts[i].isText()) {
            throw Error(keel::format("{}: expected option name (text)", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
        }
        keel::String key = opts[i].toString();
        key.to_ascii_lower_in_place();
        const keel::i32 valArgNum = keel::as<keel::i32>(i + 5u);
        if (key == "abstol") {
            absTol = argcheck::expectedReal(opts[i + 1u], valArgNum, "AbsTol", fn);
        } else if (key == "reltol") {
            relTol = argcheck::expectedReal(opts[i + 1u], valArgNum, "RelTol", fn);
        } else if (allowArrayValued && key == "arrayvalued") {
            arrayValued = (argcheck::expectedReal(opts[i + 1u], valArgNum, "ArrayValued", fn) != 0.0);
        } else if (!allowArrayValued && key == "maxintervalcount") {
            const keel::f64 mc = argcheck::expectedReal(opts[i + 1u], valArgNum, "MaxIntervalCount", fn);
            if (!(mc >= 1.0)) {
                throw Error(keel::format("{}: MaxIntervalCount must be positive", fn),
                            0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
            }
        } else if (key == "waypoints") {
            const Value &wp = opts[i + 1u];
            argcheck::requireNumericOrLogical(wp, fn, "Waypoints", valArgNum);
            if (!wp.isEmpty()) {
                if (wp.isComplex()) {
                    const auto cv = numkit::coerce::viewComplex(wp, scratch);
                    for (keel::usize k = 0u; k < cv.size(); ++k) {
                        if (!keel::is_finite(cv[k].real()) || !keel::is_finite(cv[k].imag())) {
                            throw Error(keel::format("{}: Waypoints must be finite", fn),
                                        0, 0, fn, "", keel::format("numkit:{}:badWaypoints", fn));
                        }
                        waypoints.push_back(cv[k]);
                    }
                } else {
                    const auto dv = numkit::coerce::viewDouble(wp, scratch);
                    for (keel::usize k = 0u; k < dv.size(); ++k) {
                        if (!keel::is_finite(dv[k])) {
                            throw Error(keel::format("{}: Waypoints must be finite", fn),
                                        0, 0, fn, "", keel::format("numkit:{}:badWaypoints", fn));
                        }
                        waypoints.push_back(keel::c64(dv[k], 0.0));
                    }
                }
            }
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

} // namespace numkit::math::detail
