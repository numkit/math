#include <keel/algo.h>
#include <numkit/math.hpp>
#include "math_quad_geom_internal.hpp"
#include <numkit/value/coercions.hpp>

namespace numkit::math {

namespace {

Value evalTrapzImpl(const Value &y, const Value &x, keel::i32 dim1Based, keel::Allocator *mr)
{
    const Dims &d = y.dims();
    const keel::i32 dim0 = dim1Based - 1;
    keel::usize inner = 1u, axisLen = 1u, outer = 1u;
    detail::mq_axisStrides(d, dim1Based, inner, axisLen, outer);

    const bool xIsScalar = !x.isUnset() && x.isScalar();
    if (!x.isUnset() && !xIsScalar && x.numel() != axisLen) {
        throw Error("trapz: length of X must match size(Y, dim)",
                    0, 0, "trapz", "", "numkit:trapz:lengthMismatch");
    }
    const bool wantSingle = (y.type() == ValueType::SINGLE || y.type() == ValueType::COMPLEX_SINGLE ||
                             (!x.isUnset() && x.type() == ValueType::SINGLE));
    const Dims outDims = (dim0 < d.ndim()) ? d.withDim(dim0, 1u) : d;
    if (y.isEmpty()) {
        const ValueType vt = wantSingle
            ? (y.isComplex() ? ValueType::COMPLEX_SINGLE : ValueType::SINGLE)
            : (y.isComplex() ? ValueType::COMPLEX : ValueType::DOUBLE);
        return Value::forDims(outDims, vt, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xRef =
        (x.isUnset() || xIsScalar) ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(x, scratch);
    const keel::f64 dxScale = xIsScalar ? x.toScalar() : 1.0;
    if (y.isComplex()) {
        Value out = Value::forDimsUninit(outDims, ValueType::COMPLEX, mr);
        keel::discard(stem::quad::trapz_along_axis(
            coerce::viewComplex(y, scratch), xRef, inner, axisLen, outer,
            keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), out.numel())));
        if (xIsScalar) {
            keel::MutArrayRef<keel::c64> p(out.dataMut<keel::c64>(), out.numel());
            keel::transform(keel::ArrayRef<keel::c64>(p.data(), p.size()),
                            [dxScale](keel::c64 v) noexcept { return v * dxScale; }, p);
        }
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
    }
    Value out = Value::forDimsUninit(outDims, ValueType::DOUBLE, mr);
    keel::discard(stem::quad::trapz_along_axis(
        coerce::viewDouble(y, scratch), xRef, inner, axisLen, outer,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel())));
    if (xIsScalar) {
        keel::MutArrayRef<keel::f64> p(out.dataMut<keel::f64>(), out.numel());
        keel::transform(keel::ArrayRef<keel::f64>(p.data(), p.size()),
                        [dxScale](keel::f64 v) noexcept { return v * dxScale; }, p);
    }
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
}

Value evalCumtrapzImpl(const Value &y, const Value &x, keel::i32 dim1Based, keel::Allocator *mr)
{
    const Dims &d = y.dims();
    keel::usize inner = 1u, axisLen = 1u, outer = 1u;
    detail::mq_axisStrides(d, dim1Based, inner, axisLen, outer);

    const bool xIsScalar = !x.isUnset() && x.isScalar();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> xVecRef{};
    keel::ArrayRef<keel::f64> xFullRef{};
    if (!x.isUnset() && !xIsScalar) {
        if (x.dims() == d) {
            xFullRef = coerce::viewDouble(x, scratch);
        } else if (x.dims().isVector() && x.numel() == axisLen) {
            xVecRef = coerce::viewDouble(x, scratch);
        } else {
            throw Error("cumtrapz: X must be a vector of length size(Y, dim) or match size(Y)",
                        0, 0, "cumtrapz", "", "numkit:cumtrapz:shapeMismatch");
        }
    }
    const bool wantSingle = (y.type() == ValueType::SINGLE || y.type() == ValueType::COMPLEX_SINGLE ||
                             (!x.isUnset() && x.type() == ValueType::SINGLE));
    if (y.isEmpty()) {
        const ValueType vt = wantSingle
            ? (y.isComplex() ? ValueType::COMPLEX_SINGLE : ValueType::SINGLE)
            : (y.isComplex() ? ValueType::COMPLEX : ValueType::DOUBLE);
        return Value::forDims(d, vt, mr);
    }
    const keel::f64 dxScale = xIsScalar ? x.toScalar() : 1.0;
    if (y.isComplex()) {
        Value out = Value::forDimsUninit(d, ValueType::COMPLEX, mr);
        keel::discard(stem::quad::cumtrapz_along_axis(
            coerce::viewComplex(y, scratch), xVecRef, xFullRef, inner, axisLen, outer,
            keel::MutArrayRef<keel::c64>(out.dataMut<keel::c64>(), out.numel())));
        if (xIsScalar) {
            keel::MutArrayRef<keel::c64> p(out.dataMut<keel::c64>(), out.numel());
            keel::transform(keel::ArrayRef<keel::c64>(p.data(), p.size()),
                            [dxScale](keel::c64 v) noexcept { return v * dxScale; }, p);
        }
        return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
    }
    Value out = Value::forDimsUninit(d, ValueType::DOUBLE, mr);
    keel::discard(stem::quad::cumtrapz_along_axis(
        coerce::viewDouble(y, scratch), xVecRef, xFullRef, inner, axisLen, outer,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel())));
    if (xIsScalar) {
        keel::MutArrayRef<keel::f64> p(out.dataMut<keel::f64>(), out.numel());
        keel::transform(keel::ArrayRef<keel::f64>(p.data(), p.size()),
                        [dxScale](keel::f64 v) noexcept { return v * dxScale; }, p);
    }
    return numkit::coerce::narrowDoubleToSingleIf(keel::move(out), wantSingle, mr);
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
            keel::fill_n(X.dataMut<keel::f64>(), X.numel(), xval);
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

Value evalIntegral3VariableBounds(FnHandle fn, keel::f64 a, keel::f64 b,
                                  const Value &cArg, const Value &dArg,
                                  const Value &eArg, const Value &fArg,
                                  keel::f64 absTol, keel::f64 relTol,
                                  PluginContext *ctx, keel::Allocator *mr)
{
    const bool cIsFn = cArg.isFuncHandle(), dIsFn = dArg.isFuncHandle();
    const bool eIsFn = eArg.isFuncHandle(), fIsFn = fArg.isFuncHandle();
    const keel::f64 cScalar = cIsFn ? 0.0 : detail::mq_finiteRealScalar(cArg, 4, "c", "integral3", "badBounds");
    const keel::f64 dScalar = dIsFn ? 0.0 : detail::mq_finiteRealScalar(dArg, 5, "d", "integral3", "badBounds");
    const keel::f64 eScalar = eIsFn ? 0.0 : detail::mq_finiteRealScalar(eArg, 6, "e", "integral3", "badBounds");
    const keel::f64 fScalar = fIsFn ? 0.0 : detail::mq_finiteRealScalar(fArg, 7, "f", "integral3", "badBounds");
    if (a == b) return Value::scalar(0.0, mr);

    const detail::MqPluginFnBridge cBridge{ctx, &cArg}, dBridge{ctx, &dArg};
    const detail::MqPluginFnBridge eBridge{ctx, &eArg}, fBridge{ctx, &fArg};
    const keel::f64 spanX = keel::max(1.0, keel::abs(b - a));
    const keel::f64 midAbs = (absTol > 0.0) ? keel::max(1e-14, (0.25 * absTol) / spanX) : 0.0;
    const keel::f64 midRel = (relTol > 0.0) ? (0.25 * relTol) : 0.0;
    bool sawComplex = false;

    auto outerFn = [&](keel::f64 xv) -> keel::c64 {
        bool dummy = false;
        Value xVal = Value::scalar(xv, mr);
        const keel::ArrayRef<Value> xArr(&xVal, 1u);
        const keel::f64 yLo = cIsFn ? detail::mq_evalArgsScalar(cBridge, xArr, dummy, mr).real() : cScalar;
        const keel::f64 yHi = dIsFn ? detail::mq_evalArgsScalar(dBridge, xArr, dummy, mr).real() : dScalar;
        if (!keel::is_finite(yLo) || !keel::is_finite(yHi)) return keel::c64(keel::kNaN, keel::kNaN);
        if (yLo == yHi) return keel::c64(0.0, 0.0);
        const keel::f64 spanY = keel::max(1.0, keel::abs(yHi - yLo));
        const keel::f64 innerAbs = (midAbs > 0.0) ? keel::max(1e-15, (0.25 * midAbs) / spanY) : 0.0;
        const keel::f64 innerRel = (midRel > 0.0) ? (0.25 * midRel) : 0.0;
        auto midFn = [&](keel::f64 yv) -> keel::c64 {
            Value xy[2] = {Value::scalar(xv, mr), Value::scalar(yv, mr)};
            const keel::ArrayRef<Value> xyArr(xy, 2u);
            const keel::f64 zLo = eIsFn ? detail::mq_evalArgsScalar(eBridge, xyArr, dummy, mr).real() : eScalar;
            const keel::f64 zHi = fIsFn ? detail::mq_evalArgsScalar(fBridge, xyArr, dummy, mr).real() : fScalar;
            if (!keel::is_finite(zLo) || !keel::is_finite(zHi)) return keel::c64(keel::kNaN, keel::kNaN);
            if (zLo == zHi) return keel::c64(0.0, 0.0);
            auto innerFn = [&](keel::f64 zv) -> keel::c64 {
                Value xyz[3] = {Value::scalar(xv, mr), Value::scalar(yv, mr), Value::scalar(zv, mr)};
                return detail::mq_evalArgsScalar(fn, keel::ArrayRef<Value>(xyz, 3u), sawComplex, mr);
            };
            const auto ir = stem::quad::integral_err_c64(innerFn, zLo, zHi, innerAbs, innerRel, 16);
            return ir.is_ok() ? ir->value : keel::c64(keel::kNaN, keel::kNaN);
        };
        const auto mres = stem::quad::integral_err_c64(midFn, yLo, yHi, midAbs, midRel, 16);
        return mres.is_ok() ? mres->value : keel::c64(keel::kNaN, keel::kNaN);
    };
    const auto res = stem::quad::integral_err_c64(outerFn, a, b, absTol, relTol, 18);
    Value out;
    detail::mq_emitQuadResult(res, sawComplex, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace

Value trapz(const Value &y, const Value &xOrDim, const Value &dim, keel::Allocator *mr)
{
    if (xOrDim.isUnset() && dim.isUnset()) {
        argcheck::requireNumericOrLogical(y, "trapz", "Y", 1);
        if (y.isEmpty() && !y.dims().is3D() && y.dims().rows() == 0u && y.dims().cols() == 0u) {
            return Value::scalar(0.0, mr);
        }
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
    if (keel::is_nan(a) || keel::is_nan(b)) {
        throw Error("quadgk: bounds must not be NaN", 0, 0, "quadgk", "", "numkit:quadgk:badBounds");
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
    const keel::c64 za = detail::mq_boundComplexScalar(a, 2, "a", "quadgk");
    const keel::c64 zb = detail::mq_boundComplexScalar(b, 3, "b", "quadgk");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::f64 absTol = 1e-10;
    keel::f64 relTol = 0.0;
    keel::Array<keel::c64> waypoints(scratch.allocator());
    bool arrayValuedUnused = false;
    detail::mq_parseIntegralOpts(opts, absTol, relTol, waypoints, arrayValuedUnused,
                                 scratch, "quadgk", false);
    const bool hasImagWp = keel::any_of(waypoints.as_ref(), [](keel::c64 w) {
        return w.imag() != 0.0;
    });
    const bool useContour = (za.imag() != 0.0) || (zb.imag() != 0.0) || hasImagWp;
    const detail::MqPluginFnBridge bridge{ctx, &fn};

    if (!useContour && waypoints.empty()) {
        evalQuadgkImpl(bridge, za.real(), zb.real(), absTol, relTol, outs, mr);
        return;
    }

    bool sawComplex = false;
    keel::Result<stem::quad::IntegralResultC64> res = keel::ErrorCode::InvalidArgument;
    if (useContour) {
        sawComplex = true;
        auto contourFn = [&](keel::c64 z) -> keel::c64 {
            Value arg = Value::complexScalar(z.real(), z.imag(), mr);
            return detail::mq_evalArgsScalar(bridge, keel::ArrayRef<Value>(&arg, 1u), sawComplex, mr);
        };
        res = stem::quad::integral_contour_c64(contourFn, za, zb, waypoints.as_ref(), absTol, relTol, 20);
    } else {
        auto realFn = [&](keel::f64 x) -> keel::c64 {
            Value arg = Value::scalar(x, mr);
            return detail::mq_evalArgsScalar(bridge, keel::ArrayRef<Value>(&arg, 1u), sawComplex, mr);
        };
        res = stem::quad::integral_waypoints_c64(
            realFn, za.real(), zb.real(), waypoints.as_ref(), absTol, relTol, 20);
    }
    detail::mq_emitQuadResult(res, sawComplex, outs, mr);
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
    return evalIntegral3VariableBounds(bridge, av, bv, c, d, e, f, absTol, relTol, ctx, mr);
}

} // namespace numkit::math
