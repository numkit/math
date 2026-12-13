#include <numkit/math.hpp>
#include "math_quad_geom_internal.hpp"

namespace numkit::math {

namespace {

Value evalTrapzImpl(const Value &y, const Value &x, keel::i32 dim1Based, keel::Allocator *mr)
{
    const Dims &d = y.dims();
    const keel::i32 dim0 = dim1Based - 1;
    keel::usize inner = 1u, axisLen = 1u, outer = 1u;
    detail::mq_axisStrides(d, dim1Based, inner, axisLen, outer);

    if (!x.isUnset() && x.numel() != axisLen) {
        throw Error("trapz: length of X must match size(Y, dim)",
                    0, 0, "trapz", "", "numkit:trapz:lengthMismatch");
    }
    const Dims outDims = (dim0 < d.ndim()) ? d.withDim(dim0, 1u) : d;
    if (y.isEmpty()) {
        return Value::forDims(outDims, y.isComplex() ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xRef = x.isUnset() ? keel::ArrayRef<keel::f64>{} : x.viewDouble(scratch);
    if (y.isComplex()) {
        Value out = Value::forDimsUninit(outDims, ValueType::COMPLEX, mr);
        keel::discard(stem::quad::trapz_along_axis(
            y.viewComplex(scratch), xRef, inner, axisLen, outer,
            keel::MutArrayRef<keel::c64>(out.complexDataMut(), out.numel())));
        return out;
    }
    Value out = Value::forDimsUninit(outDims, ValueType::DOUBLE, mr);
    keel::discard(stem::quad::trapz_along_axis(
        y.viewDouble(scratch), xRef, inner, axisLen, outer,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel())));
    return out;
}

Value evalCumtrapzImpl(const Value &y, const Value &x, keel::i32 dim1Based, keel::Allocator *mr)
{
    const Dims &d = y.dims();
    keel::usize inner = 1u, axisLen = 1u, outer = 1u;
    detail::mq_axisStrides(d, dim1Based, inner, axisLen, outer);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> xVecRef{};
    keel::ArrayRef<keel::f64> xFullRef{};
    if (!x.isUnset()) {
        if (x.dims() == d) {
            xFullRef = x.viewDouble(scratch);
        } else if ((x.dims().isVector() || x.isScalar()) && x.numel() == axisLen) {
            xVecRef = x.viewDouble(scratch);
        } else {
            throw Error("cumtrapz: X must be a vector of length size(Y, dim) or match size(Y)",
                        0, 0, "cumtrapz", "", "numkit:cumtrapz:shapeMismatch");
        }
    }
    if (y.isEmpty()) {
        return Value::forDims(d, y.isComplex() ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    }
    if (y.isComplex()) {
        Value out = Value::forDimsUninit(d, ValueType::COMPLEX, mr);
        keel::discard(stem::quad::cumtrapz_along_axis(
            y.viewComplex(scratch), xVecRef, xFullRef, inner, axisLen, outer,
            keel::MutArrayRef<keel::c64>(out.complexDataMut(), out.numel())));
        return out;
    }
    Value out = Value::forDimsUninit(d, ValueType::DOUBLE, mr);
    keel::discard(stem::quad::cumtrapz_along_axis(
        y.viewDouble(scratch), xVecRef, xFullRef, inner, axisLen, outer,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel())));
    return out;
}

void evalQuadgkImpl(FnHandle fn, keel::f64 a, keel::f64 b, keel::f64 absTol, keel::f64 relTol,
                    keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (a == b) {
        if (outs.size() >= 1u) outs[0] = Value::scalar(0.0, mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
        return;
    }
    bool sawComplex = false;
    auto evalFn = [&](keel::f64 x) -> keel::c64 {
        Value arg = Value::scalar(x, mr);
        return detail::mq_evalArgsScalar(fn, keel::ArrayRef<Value>(&arg, 1u), sawComplex, mr);
    };
    const auto res = stem::quad::integral_err_c64(evalFn, a, b, absTol, relTol, 20);
    detail::mq_emitQuadResult(res, sawComplex, outs, mr);
}

void evalQuad2dRect(FnHandle fn, keel::f64 a, keel::f64 b, keel::f64 c, keel::f64 d,
                    keel::f64 absTol, keel::f64 relTol, keel::MutArrayRef<Value> outs,
                    keel::Allocator *mr)
{
    if (a == b || c == d) {
        if (outs.size() >= 1u) outs[0] = Value::scalar(0.0, mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
        return;
    }
    bool sawComplex = false;
    auto batchFn = [&](keel::ArrayRef<keel::f64> xs, keel::ArrayRef<keel::f64> ys,
                       keel::MutArrayRef<keel::c64> outBuf) -> bool {
        return detail::mq_evalBatch2(fn, xs, ys, outBuf, sawComplex, mr);
    };
    auto scalarFn = [&](keel::f64 xv, keel::f64 yv) -> keel::c64 {
        Value xy[2] = {Value::scalar(xv, mr), Value::scalar(yv, mr)};
        return detail::mq_evalArgsScalar(fn, keel::ArrayRef<Value>(xy, 2u), sawComplex, mr);
    };
    const auto res = stem::quad::integral2_batch_err_c64(
        batchFn, scalarFn, a, b, c, d, absTol, relTol, 18);
    detail::mq_emitQuadResult(res, sawComplex, outs, mr);
}

void evalQuad2dVariableY(FnHandle fn, keel::f64 a, keel::f64 b, const Value &cArg, const Value &dArg,
                         keel::f64 absTol, keel::f64 relTol, PluginContext *ctx,
                         keel::StringRef caller, keel::MutArrayRef<Value> outs,
                         keel::Allocator *mr)
{
    const bool cIsFn = cArg.isFuncHandle();
    const bool dIsFn = dArg.isFuncHandle();
    const keel::f64 cScalar = cIsFn ? 0.0 : detail::mq_finiteRealScalar(cArg, 4, "c", caller, "badBounds");
    const keel::f64 dScalar = dIsFn ? 0.0 : detail::mq_finiteRealScalar(dArg, 5, "d", caller, "badBounds");
    if (a == b) {
        if (outs.size() >= 1u) outs[0] = Value::scalar(0.0, mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
        return;
    }
    const detail::MqPluginFnBridge cBridge{ctx, &cArg};
    const detail::MqPluginFnBridge dBridge{ctx, &dArg};
    const keel::f64 spanX = keel::max(1.0, keel::abs(b - a));
    const keel::f64 innerAbs = (absTol > 0.0) ? keel::max(1e-15, (0.25 * absTol) / spanX) : 0.0;
    const keel::f64 innerRel = (relTol > 0.0) ? (0.25 * relTol) : 0.0;
    bool sawComplex = false;

    auto outerFn = [&](keel::f64 xv) -> keel::c64 {
        bool dummy = false;
        Value xVal = Value::scalar(xv, mr);
        const keel::ArrayRef<Value> xArr(&xVal, 1u);
        const keel::f64 yLo = cIsFn ? detail::mq_evalArgsScalar(cBridge, xArr, dummy, mr).real() : cScalar;
        const keel::f64 yHi = dIsFn ? detail::mq_evalArgsScalar(dBridge, xArr, dummy, mr).real() : dScalar;
        if (!keel::is_finite(yLo) || !keel::is_finite(yHi)) return keel::c64(keel::kNaN, keel::kNaN);
        if (yLo == yHi) return keel::c64(0.0, 0.0);
        auto innerFn = [&](keel::f64 yv) -> keel::c64 {
            Value xy[2] = {Value::scalar(xv, mr), Value::scalar(yv, mr)};
            return detail::mq_evalArgsScalar(fn, keel::ArrayRef<Value>(xy, 2u), sawComplex, mr);
        };
        const auto ir = stem::quad::integral_err_c64(innerFn, yLo, yHi, innerAbs, innerRel, 18);
        return ir.is_ok() ? ir->value : keel::c64(keel::kNaN, keel::kNaN);
    };
    const auto res = stem::quad::integral_err_c64(outerFn, a, b, absTol, relTol, 20);
    detail::mq_emitQuadResult(res, sawComplex, outs, mr);
}

void evalQuad2dDispatch(keel::StringRef caller, const Value &fn, const Value &a, const Value &b,
                        const Value &c, const Value &d, keel::ArrayRef<Value> opts,
                        PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fn, ctx, caller, mr);
    const keel::f64 av = detail::mq_finiteRealScalar(a, 2, "a", caller, "badBounds");
    const keel::f64 bv = detail::mq_finiteRealScalar(b, 3, "b", caller, "badBounds");
    keel::f64 absTol = 1e-10;
    keel::f64 relTol = 0.0;
    detail::mq_parseQuadOpts(opts, caller, true, absTol, relTol);
    const detail::MqPluginFnBridge bridge{ctx, &fn};
    if (!c.isFuncHandle() && !d.isFuncHandle()) {
        const keel::f64 cv = detail::mq_finiteRealScalar(c, 4, "c", caller, "badBounds");
        const keel::f64 dv = detail::mq_finiteRealScalar(d, 5, "d", caller, "badBounds");
        evalQuad2dRect(bridge, av, bv, cv, dv, absTol, relTol, outs, mr);
        return;
    }
    evalQuad2dVariableY(bridge, av, bv, c, d, absTol, relTol, ctx, caller, outs, mr);
}

Value evalIntegral3Core(FnHandle fn, keel::f64 a, keel::f64 b, keel::f64 c, keel::f64 d,
                        keel::f64 e, keel::f64 f, keel::f64 absTol, keel::f64 relTol,
                        keel::Allocator *mr)
{
    if (a == b || c == d || e == f) return Value::scalar(0.0, mr);
    const keel::f64 spanX = keel::max(1.0, keel::abs(b - a));
    const keel::f64 innerAbs = (absTol > 0.0) ? keel::max(1e-15, (0.25 * absTol) / spanX) : 0.0;
    const keel::f64 innerRel = (relTol > 0.0) ? (0.25 * relTol) : 0.0;

    keel::f64 xval = 0.0;
    auto inner2D = [&](keel::ArrayRef<Value> ayz, keel::MutArrayRef<Value> oyz, keel::Allocator *m) {
        if (ayz[0].numel() > 1u) {
            Value X = Value::matrixUninit(ayz[0].dims().rows(), ayz[0].dims().cols(), ValueType::DOUBLE, m);
            keel::fill_n(X.doubleDataMut(), X.numel(), xval);
            Value xyz[3] = {keel::move(X), ayz[0], ayz[1]};
            fn(keel::ArrayRef<Value>(xyz, 3u), oyz, m);
        } else {
            Value xyz[3] = {Value::scalar(xval, m), ayz[0], ayz[1]};
            fn(keel::ArrayRef<Value>(xyz, 3u), oyz, m);
        }
    };
    auto outerFn = [&](keel::ArrayRef<Value> ax, keel::MutArrayRef<Value> ox, keel::Allocator *m) {
        xval = ax[0].toScalar();
        evalQuad2dRect(inner2D, c, d, e, f, innerAbs, innerRel, ox, m);
    };
    Value out;
    evalQuadgkImpl(outerFn, a, b, absTol, relTol, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value evalGradAxis2D(const Value &fs, const Value *hVal, keel::i32 argNum, keel::usize inner,
                     keel::usize axisLen, keel::usize outer, keel::ArenaTemp &scratch,
                     keel::Allocator *mr)
{
    const Dims &d = fs.dims();
    const keel::usize n = fs.numel();
    Value out = Value::forDims(d, ValueType::DOUBLE, mr);
    if (hVal && !hVal->isScalar()) {
        argcheck::requireNumericOrLogical(*hVal, "gradient", "h", argNum, argcheck::Attr::Real);
        if (hVal->numel() != axisLen) {
            throw Error("gradient: spacing vector length must match axis length",
                        0, 0, "gradient", "", "numkit:gradient:lengthMismatch");
        }
        keel::discard(stem::quad::gradient_along_axis_coords(
            {fs.doubleData(), n}, hVal->viewDouble(scratch), inner, axisLen, outer,
            {out.doubleDataMut(), n}));
        return out;
    }
    const keel::f64 h = hVal ? argcheck::expectedReal(*hVal, argNum, "h", "gradient") : 1.0;
    if (!(h > 0.0) || !keel::is_finite(h)) {
        throw Error("gradient: spacing arguments must be positive",
                    0, 0, "gradient", "", "numkit:gradient:badSpacing");
    }
    keel::discard(stem::quad::gradient_along_axis(
        {fs.doubleData(), n}, inner, axisLen, outer, h, {out.doubleDataMut(), n}));
    return out;
}

} // namespace

Value trapz(const Value &y, const Value &xOrDim, const Value &dim, keel::Allocator *mr)
{
    if (xOrDim.isUnset() && dim.isUnset()) {
        argcheck::requireNumericOrLogical(y, "trapz", "Y", 1);
        if (y.isEmpty()) return Value::scalar(0.0, mr);
        return evalTrapzImpl(y, Value(), detail::mq_firstNonSingletonDim(y.dims()), mr);
    }
    if (dim.isUnset()) {
        if (!xOrDim.isText() && xOrDim.numel() == 1u) {
            argcheck::requireNumericOrLogical(y, "trapz", "Y", 1);
            return evalTrapzImpl(y, Value(), argcheck::dimArg(xOrDim, "trapz"), mr);
        }
        argcheck::requireNumericOrLogical(y, "trapz", "X", 1, argcheck::Attr::Real);
        argcheck::requireNumericOrLogical(xOrDim, "trapz", "Y", 2);
        return evalTrapzImpl(xOrDim, y, detail::mq_firstNonSingletonDim(xOrDim.dims()), mr);
    }
    argcheck::requireNumericOrLogical(y, "trapz", "X", 1, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(xOrDim, "trapz", "Y", 2);
    return evalTrapzImpl(xOrDim, y, argcheck::dimArg(dim, "trapz"), mr);
}

Value cumtrapz(const Value &y, const Value &xOrDim, const Value &dim, keel::Allocator *mr)
{
    if (xOrDim.isUnset() && dim.isUnset()) {
        argcheck::requireNumericOrLogical(y, "cumtrapz", "Y", 1);
        const keel::i32 opDim = (y.dims().isVector() || y.isScalar())
            ? detail::mq_firstNonSingletonDim(y.dims())
            : 1;
        return evalCumtrapzImpl(y, Value(), opDim, mr);
    }
    if (dim.isUnset()) {
        if (!xOrDim.isText() && xOrDim.isScalar()) {
            argcheck::requireNumericOrLogical(y, "cumtrapz", "Y", 1);
            return evalCumtrapzImpl(y, Value(), argcheck::dimArg(xOrDim, "cumtrapz"), mr);
        }
        argcheck::requireNumericOrLogical(y, "cumtrapz", "X", 1, argcheck::Attr::Real);
        argcheck::requireNumericOrLogical(xOrDim, "cumtrapz", "Y", 2);
        const keel::i32 opDim = (xOrDim.dims().isVector() || xOrDim.isScalar())
            ? detail::mq_firstNonSingletonDim(xOrDim.dims())
            : 1;
        return evalCumtrapzImpl(xOrDim, y, opDim, mr);
    }
    argcheck::requireNumericOrLogical(y, "cumtrapz", "X", 1, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(xOrDim, "cumtrapz", "Y", 2);
    return evalCumtrapzImpl(xOrDim, y, argcheck::dimArg(dim, "cumtrapz"), mr);
}

void gk15Nodes(const Value &unused, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!unused.isUnset()) argcheck::checkNargin(1u, 0u, 0u, "__gk15_nodes");
    detail::mq_fillGk15Nodes(outs, mr);
}

Value gk15Nodes(const Value &unused, keel::Allocator *mr)
{
    Value out;
    gk15Nodes(unused, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void quadgk(FnHandle fn, keel::f64 a, keel::f64 b, keel::f64 absTol,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!keel::is_finite(a) || !keel::is_finite(b)) {
        throw Error("quadgk: bounds must be finite", 0, 0, "quadgk", "", "numkit:quadgk:badBounds");
    }
    if (!keel::is_finite(absTol) || !(absTol > 0.0)) {
        throw Error("quadgk: absTol must be positive", 0, 0, "quadgk", "", "numkit:quadgk:badTol");
    }
    evalQuadgkImpl(fn, a, b, absTol, 0.0, outs, mr);
}

void quadgk(const Value &fn, const Value &a, const Value &b, keel::ArrayRef<Value> opts,
            PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fn, ctx, "quadgk", mr);
    const keel::f64 av = detail::mq_finiteRealScalar(a, 2, "a", "quadgk", "badBounds");
    const keel::f64 bv = detail::mq_finiteRealScalar(b, 3, "b", "quadgk", "badBounds");
    keel::f64 absTol = 1e-10;
    keel::f64 relTol = 0.0;
    detail::mq_parseQuadOpts(opts, "quadgk", false, absTol, relTol);
    const detail::MqPluginFnBridge bridge{ctx, &fn};
    evalQuadgkImpl(bridge, av, bv, absTol, relTol, outs, mr);
}

Value quadgk(FnHandle fn, keel::f64 a, keel::f64 b, keel::f64 absTol, keel::Allocator *mr)
{
    Value out;
    quadgk(fn, a, b, absTol, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value quadgk(const Value &fn, const Value &a, const Value &b, keel::ArrayRef<Value> opts,
             PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    quadgk(fn, a, b, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void quad2d(FnHandle fn, keel::f64 a, keel::f64 b, keel::f64 c, keel::f64 d, keel::f64 absTol,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!keel::is_finite(a) || !keel::is_finite(b) || !keel::is_finite(c) || !keel::is_finite(d)) {
        throw Error("quad2d: bounds must be finite", 0, 0, "quad2d", "", "numkit:quad2d:badBounds");
    }
    if (!keel::is_finite(absTol) || !(absTol > 0.0)) {
        throw Error("quad2d: absTol must be positive", 0, 0, "quad2d", "", "numkit:quad2d:badTol");
    }
    evalQuad2dRect(fn, a, b, c, d, absTol, 0.0, outs, mr);
}

void quad2d(const Value &fn, const Value &a, const Value &b, const Value &c, const Value &d,
            keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs,
            keel::Allocator *mr)
{
    evalQuad2dDispatch("quad2d", fn, a, b, c, d, opts, ctx, outs, mr);
}

Value quad2d(FnHandle fn, keel::f64 a, keel::f64 b, keel::f64 c, keel::f64 d, keel::f64 absTol,
             keel::Allocator *mr)
{
    Value out;
    quad2d(fn, a, b, c, d, absTol, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value quad2d(const Value &fn, const Value &a, const Value &b, const Value &c, const Value &d,
             keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    quad2d(fn, a, b, c, d, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value integral2(FnHandle fn, keel::f64 a, keel::f64 b, keel::f64 c, keel::f64 d,
                keel::f64 absTol, keel::Allocator *mr)
{
    return quad2d(fn, a, b, c, d, absTol, mr);
}

Value integral2(const Value &fn, const Value &a, const Value &b, const Value &c, const Value &d,
                keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    Value out;
    evalQuad2dDispatch("integral2", fn, a, b, c, d, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value integral3(FnHandle fn, keel::f64 a, keel::f64 b, keel::f64 c, keel::f64 d,
                keel::f64 e, keel::f64 f, keel::f64 absTol, keel::Allocator *mr)
{
    if (!keel::is_finite(a) || !keel::is_finite(b) || !keel::is_finite(c) ||
        !keel::is_finite(d) || !keel::is_finite(e) || !keel::is_finite(f)) {
        throw Error("integral3: bounds must be finite", 0, 0, "integral3", "", "numkit:integral3:badBounds");
    }
    if (!keel::is_finite(absTol) || !(absTol > 0.0)) {
        throw Error("integral3: absTol must be positive", 0, 0, "integral3", "", "numkit:integral3:badTol");
    }
    return evalIntegral3Core(fn, a, b, c, d, e, f, absTol, 0.0, mr);
}

Value integral3(const Value &fn, const Value &a, const Value &b, const Value &c, const Value &d,
                const Value &e, const Value &f, keel::ArrayRef<Value> opts, PluginContext *ctx,
                keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fn, ctx, "integral3", mr);
    const keel::f64 av = detail::mq_finiteRealScalar(a, 2, "a", "integral3", "badBounds");
    const keel::f64 bv = detail::mq_finiteRealScalar(b, 3, "b", "integral3", "badBounds");
    keel::f64 absTol = 1e-10;
    keel::f64 relTol = 0.0;
    detail::mq_parseQuadOpts(opts, "integral3", true, absTol, relTol);
    const detail::MqPluginFnBridge bridge{ctx, &fn};
    if (!c.isFuncHandle() && !d.isFuncHandle() && !e.isFuncHandle() && !f.isFuncHandle()) {
        const keel::f64 cv = detail::mq_finiteRealScalar(c, 4, "c", "integral3", "badBounds");
        const keel::f64 dv = detail::mq_finiteRealScalar(d, 5, "d", "integral3", "badBounds");
        const keel::f64 ev = detail::mq_finiteRealScalar(e, 6, "e", "integral3", "badBounds");
        const keel::f64 fv = detail::mq_finiteRealScalar(f, 7, "f", "integral3", "badBounds");
        return evalIntegral3Core(bridge, av, bv, cv, dv, ev, fv, absTol, relTol, mr);
    }
    return detail::mq_evalIntegral3VariableBounds(bridge, av, bv, c, d, e, f, absTol, relTol, ctx, mr);
}

void gradient(const Value &f, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
              keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(f, "gradient", "F", 1);
    const keel::usize nout = outs.size();
    if (nout == 0u) return;

    if (f.isComplex()) {
        Value fr, fi;
        detail::mq_splitComplex(f, fr, fi, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<Value> reOuts(nout, scratch.allocator());
        keel::Array<Value> imOuts(nout, scratch.allocator());
        gradient(fr, opts, reOuts.as_mut_ref(), mr);
        gradient(fi, opts, imOuts.as_mut_ref(), mr);
        Value::fillOutputs(outs, nout, [&](keel::usize idx) {
            return detail::mq_combineComplex(reOuts[idx], imOuts[idx], mr);
        });
        return;
    }

    if (f.dims().ndim() <= 2) {
        if (nout > 2u) {
            throw Error("gradient: too many output arguments for input dimensionality",
                        0, 0, "gradient", "", "numkit:gradient:nargout");
        }
        const Dims &d = f.dims();
        const Value fs = numkit::toDoubleArray(f, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (nout == 1u) {
            if (d.isVector() || f.isScalar()) {
                const Value *sp = (opts.size() >= 1u) ? &opts[0] : nullptr;
                outs[0] = evalGradAxis2D(fs, sp, 2, 1u, f.numel(), 1u, scratch, mr);
            } else {
                const Value *sp = (opts.size() >= 1u) ? &opts[0] : nullptr;
                outs[0] = evalGradAxis2D(fs, sp, 2, d.rows(), d.cols(), 1u, scratch, mr);
            }
            return;
        }
        const Value *hx = (opts.size() >= 1u) ? &opts[0] : nullptr;
        const Value *hy = (opts.size() >= 2u)
            ? &opts[1]
            : ((opts.size() == 1u && opts[0].isScalar()) ? &opts[0] : nullptr);
        outs[0] = evalGradAxis2D(fs, hx, 2, d.rows(), d.cols(), 1u, scratch, mr);
        outs[1] = evalGradAxis2D(fs, hy, 3, 1u, d.rows(), d.cols(), scratch, mr);
        return;
    }

    detail::mq_gradientND(f, opts, outs, mr);
}

Value gradient(const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    gradient(f, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value del2(const Value &u, const Value &hx, const Value &hy, keel::Allocator *mr)
{
    if (u.isComplex()) {
        throw Error("del2: complex inputs are not supported", 0, 0, "del2", "", "numkit:del2:complex");
    }
    argcheck::requireNumericOrLogical(u, "del2", "U", 1, argcheck::Attr::Real);
    const Dims &d = u.dims();
    if (d.ndim() > 2) {
        throw Error("del2: only 1D vector and 2D matrix inputs are supported",
                    0, 0, "del2", "", "numkit:del2:rank");
    }
    const keel::f64 hxv = hx.isUnset() ? 1.0 : argcheck::expectedReal(hx, 2, "hx", "del2");
    const keel::f64 hyv = hy.isUnset() ? hxv : argcheck::expectedReal(hy, 3, "hy", "del2");
    if (!(hxv > 0.0) || !keel::is_finite(hxv) || !(hyv > 0.0) || !keel::is_finite(hyv)) {
        throw Error("del2: spacing h must be positive", 0, 0, "del2", "", "numkit:del2:badSpacing");
    }
    Value out = Value::forDims(d, ValueType::DOUBLE, mr);
    const keel::usize total = u.numel();
    if (total == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto uv = u.viewDouble(scratch);
    if (d.isVector() || u.isScalar()) {
        keel::discard(stem::quad::del2_1d_scaled(uv, hxv, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), total)));
        return out;
    }
    keel::discard(stem::quad::del2_2d(
        keel::MatRef<keel::f64>(uv, d.rows(), d.cols()), hxv, hyv,
        keel::MutMatRef<keel::f64>({out.doubleDataMut(), total}, d.rows(), d.cols()),
        scratch.allocator()));
    return out;
}

} // namespace numkit::math
