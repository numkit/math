#include <numkit/math.hpp>
#include "math_quad_geom_internal.hpp"
#include <numkit/value/coercions.hpp>

namespace numkit::math {

Value integral(const Value &fn, const Value &a, const Value &b,
               keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    PluginContext::requireFuncHandle(fn, ctx, "integral", mr);
    const keel::c64 za = detail::mq_boundComplexScalar(a, 2, "a", "integral");
    const keel::c64 zb = detail::mq_boundComplexScalar(b, 3, "b", "integral");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::f64 absTol = 1e-10;
    keel::f64 relTol = 0.0;
    keel::Array<keel::c64> waypoints(scratch.allocator());
    bool arrayValued = false;
    detail::mq_parseIntegralOpts(opts, absTol, relTol, waypoints, arrayValued, scratch);

    const bool hasImagWaypoint = keel::any_of(waypoints.as_ref(), [](keel::c64 w) {
        return w.imag() != 0.0;
    });
    const bool useContour = (za.imag() != 0.0) || (zb.imag() != 0.0) || hasImagWaypoint;

    const detail::MqPluginFnBridge bridge{ctx, &fn};
    bool sawComplex = false;

    if (arrayValued) {
        if (useContour) {
            throw Error("integral: complex contours with ArrayValued are not supported",
                        0, 0, "integral", "", "numkit:integral:badFlag");
        }
        Value x0 = Value::scalar(za.real(), mr);
        Value probe[1];
        bridge(keel::ArrayRef<Value>(&x0, 1u), keel::MutArrayRef<Value>(probe, 1u), mr);
        const Dims outDims = probe[0].dims();
        const keel::usize n = probe[0].numel();
        if (za.real() == zb.real() || n == 0u) {
            return Value::forDims(outDims, probe[0].isComplex() ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
        }
        keel::Array<keel::c64> acc(n, scratch.allocator());
        auto vecFn = [&](keel::f64 xv, keel::MutArrayRef<keel::c64> out) -> bool {
            Value arg = Value::scalar(xv, mr);
            Value fv[1];
            bridge(keel::ArrayRef<Value>(&arg, 1u), keel::MutArrayRef<Value>(fv, 1u), mr);
            if (fv[0].numel() != n) return false;
            if (fv[0].isComplex()) {
                sawComplex = true;
                const auto cv = coerce::viewComplex(fv[0], scratch);
                keel::copy_n(cv.data(), n, out.data());
            } else {
                const auto dv = coerce::viewDouble(fv[0], scratch);
                keel::transform(dv, [](keel::f64 v) { return keel::c64(v, 0.0); }, out);
            }
            return true;
        };
        const keel::Error err = stem::quad::integral_array_c64(
            vecFn, n, za.real(), zb.real(), absTol, relTol, 20, acc.as_mut_ref(),
            nullptr, nullptr, scratch.allocator());
        if (!err.is_ok()) {
            return Value::forDims(outDims, ValueType::DOUBLE, mr);
        }
        if (sawComplex) {
            Value out = Value::forDimsUninit(outDims, ValueType::COMPLEX, mr);
            keel::copy_n(acc.data(), n, out.dataMut<keel::c64>());
            return out;
        }
        Value out = Value::forDimsUninit(outDims, ValueType::DOUBLE, mr);
        keel::transform(acc.as_ref(), [](keel::c64 v) { return v.real(); },
                        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n));
        return out;
    }

    if (za == zb && waypoints.empty()) {
        return Value::scalar(0.0, mr);
    }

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
        if (waypoints.empty()) {
            res = stem::quad::integral_err_c64(realFn, za.real(), zb.real(), absTol, relTol, 20);
        } else {
            res = stem::quad::integral_waypoints_c64(
                realFn, za.real(), zb.real(), waypoints.as_ref(), absTol, relTol, 20);
        }
    }
    Value out;
    detail::mq_emitQuadResult(res, sawComplex, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void quad(const Value &fn, const Value &a, const Value &b, keel::ArrayRef<Value> opts,
          PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value resolvedFn = detail::mq_resolveCallable(fn, ctx, "quad", mr);
    const keel::f64 av = detail::mq_finiteRealScalar(a, 2, "a", "quad", "badBounds");
    const keel::f64 bv = detail::mq_finiteRealScalar(b, 3, "b", "quad", "badBounds");

    keel::f64 absTol = 1e-6;
    if (!opts.empty() && !opts[0].isUnset() && !opts[0].isEmpty()) {
        absTol = argcheck::expectedReal(opts[0], 4, "tol", "quad");
    }
    if (!keel::is_finite(absTol) || !(absTol > 0.0)) {
        throw Error("quad: tolerance must be positive", 0, 0, "quad", "", "numkit:quad:badTol");
    }

    if (av == bv) {
        if (outs.size() >= 1u) outs[0] = Value::scalar(0.0, mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(1.0, mr);
        return;
    }

    const keel::ArrayRef<Value> extra = (opts.size() > 2u) ? opts.slice(2u) : keel::ArrayRef<Value>{};
    bool sawComplex = false;
    auto evalFn = [&](keel::f64 x) -> keel::c64 {
        const Value xVal = Value::scalar(x, mr);
        const auto res = ctx->callFunctionHandleWithExtra(resolvedFn, xVal, extra, 1u);
        if (res.empty() || (!res[0].isNumeric() && !res[0].isLogical())) {
            throw Error("quad: integrand must return a numeric scalar",
                        0, 0, "quad", "", "numkit:quad:badOutput");
        }
        if (res[0].isComplex()) {
            sawComplex = true;
            return coerce::toComplex(res[0]);
        }
        return keel::c64(res[0].toScalar(), 0.0);
    };
    const auto res = stem::quad::integral_err_c64(evalFn, av, bv, absTol, 0.0, 20);
    if (outs.size() >= 1u) {
        detail::mq_emitQuadResult(res, sawComplex, keel::MutArrayRef<Value>(&outs[0], 1u), mr);
    }
    if (outs.size() >= 2u) {
        outs[1] = Value::scalar(res.is_ok() ? keel::as<keel::f64>(res->func_evals) : 0.0, mr);
    }
}

} // namespace numkit::math
