// 1-D gridded and shape-preserving interpolation for numkit::math.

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
#include <stem/interp.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>

#include "interp_internal.hpp"

namespace numkit::math {

namespace {

Value mathInterp1Core(const Value &x, const Value &y, const Value &xq,
                      keel::StringRef method, stem::interp::ExtrapMode mode,
                      keel::f64 fill, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    const keel::usize nq = xq.numel();
    if (n < 2u) {
        throw Error("interp1: need at least 2 data points",
                    0, 0, "interp1", "", "numkit:interp1:tooFewPoints");
    }

    const stem::interp::Interp1Method km = detail::mp_parseInterp1Method(method);
    const stem::interp::Interp1Options opts{km, mode, fill};

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    const keel::ArrayRef<keel::f64> xqv = coerce::viewDouble(xq, scratch);

    const bool yIsVector = y.dims().isVector() || y.isScalar();
    keel::usize yc = 1u;
    if (yIsVector) {
        if (n != y.numel()) {
            throw Error("interp1: x and y must have same length",
                        0, 0, "interp1", "", "numkit:interp1:lengthMismatch");
        }
    } else {
        if (y.dims().ndim() > 2) {
            throw Error("interp1: N-D Y arrays are not supported in this revision (vector or 2-D matrix only)",
                        0, 0, "interp1", "", "numkit:interp1:ndY");
        }
        const keel::usize yr = keel::as<keel::usize>(y.dims().dim(0));
        yc = keel::as<keel::usize>(y.dims().dim(1));
        if (yr != n) {
            throw Error("interp1: for a matrix Y, size(Y,1) must equal length(X)",
                        0, 0, "interp1", "", "numkit:interp1:lengthMismatch");
        }
    }

    const bool outSingle = detail::mi_isSingleValue(x) || detail::mi_isSingleValue(y) ||
                            detail::mi_isSingleValue(xq);
    auto makeOut = [&](ValueType vt) -> Value {
        return yIsVector ? detail::mp_allocInterpResult(xq, nq, vt, mr)
                         : Value::matrixUninit(nq, yc, vt, mr);
    };

    if (nq == 0u) {
        return makeOut(y.isComplex()
                           ? (outSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
                           : (outSingle ? ValueType::SINGLE : ValueType::DOUBLE));
    }

    keel::Error err = keel::Error::ok();
    if (y.isComplex()) {
        Value out = makeOut(ValueType::COMPLEX);
        err = stem::interp::interp1_cols_c64(
            xv, keel::MatRef<keel::c64>(coerce::viewComplex(y, scratch), n, yc), xqv, opts,
            keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), nq * yc}, nq, yc),
            scratch.allocator());
        if (!err.is_ok()) {
            throw Error("interp1: sample points X must be finite and strictly increasing",
                        0, 0, "interp1", "", "numkit:interp1:invalidGrid");
        }
        return numkit::coerce::narrowDoubleToSingleIf(out, outSingle, mr);
    }

    if (outSingle) {
        Value out = makeOut(ValueType::SINGLE);
        if (y.type() == ValueType::SINGLE) {
            err = stem::interp::interp1_cols_f32(
                xv, keel::MatRef<keel::f32>({y.data<keel::f32>(), n * yc}, n, yc), xqv, opts,
                keel::MutMatRef<keel::f32>({out.dataMut<keel::f32>(), nq * yc}, nq, yc),
                scratch.allocator());
        } else {
            const keel::ArrayRef<keel::f64> yv = coerce::viewDouble(y, scratch);
            keel::Array<keel::f64> o64(nq * yc, scratch.allocator());
            err = stem::interp::interp1_cols(
                xv, keel::MatRef<keel::f64>(yv, n, yc), xqv, opts,
                keel::MutMatRef<keel::f64>(o64.as_mut_ref(), nq, yc),
                scratch.allocator());
            if (err.is_ok()) keel::vmath::convert<keel::f64, keel::f32>(o64.data(), out.dataMut<keel::f32>(), nq * yc);
        }
        if (!err.is_ok()) {
            throw Error("interp1: sample points X must be finite and strictly increasing",
                        0, 0, "interp1", "", "numkit:interp1:invalidGrid");
        }
        return out;
    }

    const keel::ArrayRef<keel::f64> yv = coerce::viewDouble(y, scratch);
    Value out = makeOut(ValueType::DOUBLE);
    err = stem::interp::interp1_cols(
        xv, keel::MatRef<keel::f64>(yv, n, yc), xqv, opts,
        keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), nq * yc}, nq, yc),
        scratch.allocator());
    if (!err.is_ok()) {
        throw Error("interp1: sample points X must be finite and strictly increasing",
                    0, 0, "interp1", "", "numkit:interp1:invalidGrid");
    }
    return out;
}

Value mathInterp1PpForm(const Value &x, const Value &y, keel::StringRef method, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (n < 2u) {
        throw Error("interp1: need at least 2 data points",
                    0, 0, "interp1", "", "numkit:interp1:tooFewPoints");
    }
    const bool yIsVector = y.dims().isVector() || y.isScalar();
    keel::usize yc = 1u;
    if (yIsVector) {
        if (y.numel() != n) {
            throw Error("interp1: x and y must have same length",
                        0, 0, "interp1", "", "numkit:interp1:lengthMismatch");
        }
    } else {
        if (y.dims().ndim() > 2 || y.dims().rows() != n || y.dims().cols() == 0u) {
            throw Error("interp1: for a matrix Y, size(Y,1) must equal length(X)",
                        0, 0, "interp1", "", "numkit:interp1:lengthMismatch");
        }
        yc = y.dims().cols();
    }

    const stem::interp::Interp1Method km = detail::mp_parseInterp1Method(method);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    const keel::ArrayRef<keel::f64> yv = coerce::viewDouble(y, scratch);

    auto res = stem::interp::interp1_pp(xv, keel::MatRef<keel::f64>(yv, n, yc), km, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("interp1: failed to build piecewise polynomial representation",
                    0, 0, "interp1", "", "numkit:interp1:ppFailed");
    }

    Value breaksVec = Value::matrixUninit(1u, n, ValueType::DOUBLE, mr);
    keel::copy_n(xv.data(), n, breaksVec.dataMut<keel::f64>());
    const keel::usize coefRows = res->dim * res->pieces;
    Value coefsMat = Value::matrixUninit(coefRows, res->order, ValueType::DOUBLE, mr);
    if (res->coefs.size() > 0u) {
        keel::copy_n(res->coefs.data(), res->coefs.size(), coefsMat.dataMut<keel::f64>());
    }

    Value pp = structs::create(mr);
    structs::fieldMut(pp, "form") = Value::fromString("pp", mr);
    structs::fieldMut(pp, "breaks") = keel::move(breaksVec);
    structs::fieldMut(pp, "coefs") = keel::move(coefsMat);
    structs::fieldMut(pp, "pieces") = Value::scalar(keel::as<keel::f64>(res->pieces), mr);
    structs::fieldMut(pp, "order") = Value::scalar(keel::as<keel::f64>(res->order), mr);
    structs::fieldMut(pp, "dim") = Value::scalar(keel::as<keel::f64>(res->dim), mr);
    structs::fieldMut(pp, "orient") = Value::fromString("first", mr);
    return pp;
}

Value mathInterpShapePpOrEval(const Value &x, const Value &y, const Value &xq,
                              stem::interp::Interp1Method method, keel::StringRef fn,
                              keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    const bool isClamped = (method == stem::interp::Interp1Method::Spline && y.numel() == n + 2u);
    if (!isClamped && n != y.numel()) {
        throw Error(keel::format("{}: x and y must have same length", fn),
                    0, 0, fn, "", keel::format("numkit:{}:lengthMismatch", fn));
    }
    if (n < 2u) {
        throw Error(keel::format("{}: need at least 2 data points", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tooFewPoints", fn));
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);

    if (isClamped || xq.isUnset()) {
        const keel::ArrayRef<keel::f64> yvAll = coerce::viewDouble(y, scratch);
        const keel::usize nm1 = n - 1u;
        Value coefs = Value::matrixUninit(nm1, 4u, ValueType::DOUBLE, mr);
        const keel::MutMatRef<keel::f64> coefsView(
            keel::MutArrayRef<keel::f64>(coefs.dataMut<keel::f64>(), nm1 * 4u), nm1, 4u);
        keel::Error err = keel::Error::ok();
        if (isClamped) {
            err = stem::interp::spline_clamped_pp_coefs(
                xv, yvAll.slice(1u, n), yvAll[0], yvAll[n + 1u], coefsView, scratch.allocator());
        } else if (method == stem::interp::Interp1Method::Spline) {
            err = stem::interp::spline_pp_coefs(xv, yvAll, coefsView, scratch.allocator());
        } else if (method == stem::interp::Interp1Method::Pchip) {
            err = stem::interp::pchip_pp_coefs(xv, yvAll, coefsView, scratch.allocator());
        } else {
            err = stem::interp::makima_pp_coefs(xv, yvAll, coefsView, scratch.allocator());
        }
        if (!err.is_ok()) {
            throw Error(keel::format("{}: x must be finite and strictly increasing", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidGrid", fn));
        }
        Value pp = mkpp(x, coefs, Value(), mr);
        if (xq.isUnset()) return pp;
        return ppval(pp, xq, mr);
    }

    const keel::usize nq = xq.numel();
    const keel::ArrayRef<keel::f64> xqv = coerce::viewDouble(xq, scratch);
    const stem::interp::Interp1Options opts{method, stem::interp::ExtrapMode::Default, 0.0};
    Value out = detail::mp_allocInterpResult(xq, nq, ValueType::DOUBLE, mr);
    const keel::Error err = stem::interp::interp1(
        xv, coerce::viewDouble(y, scratch), xqv, opts,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nq), scratch.allocator());
    if (!err.is_ok()) {
        throw Error(keel::format("{}: x must be finite and strictly increasing", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidGrid", fn));
    }
    return out;
}

} // namespace

Value interp1(const Value &xOrV, const Value &vOrXq, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 5u, "interp1");

    if (opts.size() == 2u && opts[0].isText() && opts[1].isText() &&
        opts[1].toString().equals_ignore_ascii_case("pp")) {
        return mathInterp1PpForm(xOrV, vOrXq, opts[0].toString().as_ref(), mr);
    }

    const bool omittedX = opts.empty() || opts[0].isText();
    if (omittedX && opts.size() > 2u) {
        argcheck::checkNargin(2u + opts.size(), 2u, 4u, "interp1");
    }

    const Value &v = omittedX ? xOrV : vOrXq;
    const Value &xq = omittedX ? vOrXq : opts[0];
    const keel::usize optStart = omittedX ? 0u : 1u;

    keel::String method = keel::String::from("linear");
    if (opts.size() > optStart && opts[optStart].isText())
        method = opts[optStart].toString();

    stem::interp::ExtrapMode mode = stem::interp::ExtrapMode::Default;
    keel::f64 fill = keel::kNaN;
    if (opts.size() > optStart + 1u) {
        const Value &e = opts[optStart + 1u];
        if (e.isText()) {
            keel::String es = e.toString();
            es.to_ascii_lower_in_place();
            if (es == "extrap") {
                mode = stem::interp::ExtrapMode::Method;
            } else {
                throw Error(keel::format("interp1: unknown extrapolation option '{}'", e.toString()),
                            0, 0, "interp1", "", "numkit:interp1:badExtrap");
            }
        } else {
            mode = stem::interp::ExtrapMode::Constant;
            fill = argcheck::expectedReal(e, keel::as<keel::i32>(3u + optStart), "extrapval", "interp1");
        }
    }

    if (!omittedX) {
        return mathInterp1Core(xOrV, v, xq, method.as_ref(), mode, fill, mr);
    }

    const keel::usize n = (v.dims().isVector() || v.isScalar()) ? v.numel() : v.dims().rows();
    if (n < 2u) {
        throw Error("interp1: need at least 2 data points",
                    0, 0, "interp1", "", "numkit:interp1:tooFewPoints");
    }
    Value xGrid = Value::matrixUninit(1u, n, ValueType::DOUBLE, mr);
    stem::interp::fill_index_grid_1based(keel::MutArrayRef<keel::f64>(xGrid.dataMut<keel::f64>(), n));
    return mathInterp1Core(xGrid, v, xq, method.as_ref(), mode, fill, mr);
}

Value pchip(const Value &x, const Value &y, const Value &xq, keel::Allocator *mr)
{
    return mathInterpShapePpOrEval(x, y, xq, stem::interp::Interp1Method::Pchip, "pchip", mr);
}

Value makima(const Value &x, const Value &y, const Value &xq, keel::Allocator *mr)
{
    return mathInterpShapePpOrEval(x, y, xq, stem::interp::Interp1Method::Makima, "makima", mr);
}

Value spline(const Value &x, const Value &y, const Value &xq, keel::Allocator *mr)
{
    return mathInterpShapePpOrEval(x, y, xq, stem::interp::Interp1Method::Spline, "spline", mr);
}

} // namespace numkit::math
