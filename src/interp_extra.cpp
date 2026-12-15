// Piecewise-polynomial and scattered-data interpolation for numkit::math.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/geom.h>
#include <stem/interp.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

#include "interp_internal.hpp"

namespace numkit::math {

Value mkpp(const Value &breaks, const Value &coefs, const Value &dim, keel::Allocator *mr)
{
    if (breaks.numel() < 2u) {
        throw Error("mkpp: breaks must have at least 2 entries",
                    0, 0, "mkpp", "", "numkit:mkpp:breaks");
    }
    const keel::usize L = breaks.numel() - 1u;
    if (coefs.dims().ndim() > 2) {
        throw Error("mkpp: only 2-D coefs supported",
                    0, 0, "mkpp", "", "numkit:mkpp:rank");
    }
    const keel::usize pieces = coefs.dims().rows();
    const keel::usize order = coefs.dims().cols();
    keel::usize dVal = 1u;
    Value dimField = Value::scalar(1.0, mr);
    if (!dim.isUnset() && !dim.isEmpty()) {
        const keel::f64 dv = argcheck::expectedReal(dim, 3, "d", "mkpp");
        dVal = keel::as<keel::usize>(argcheck::expectedPositiveInteger(dv, 3, "d", "mkpp"));
        dimField = Value::scalar(keel::as<keel::f64>(dVal), mr);
    }
    if (pieces != dVal * L) {
        throw Error("mkpp: rows(coefs) must equal dim * (numel(breaks) - 1)",
                    0, 0, "mkpp", "", "numkit:mkpp:shape");
    }

    Value pp = structs::create(mr);
    structs::fieldMut(pp, "form") = Value::fromString("pp", mr);
    structs::fieldMut(pp, "breaks") = breaks;
    structs::fieldMut(pp, "coefs") = coefs;
    structs::fieldMut(pp, "pieces") = Value::scalar(keel::as<keel::f64>(L), mr);
    structs::fieldMut(pp, "order") = Value::scalar(keel::as<keel::f64>(order), mr);
    structs::fieldMut(pp, "dim") = keel::move(dimField);
    return pp;
}

void unmkpp(const Value &pp, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!pp.isStruct() || !structs::hasField(pp, "breaks") || !structs::hasField(pp, "coefs")) {
        throw Error("unmkpp: input must be a pp struct",
                    0, 0, "unmkpp", "", "numkit:unmkpp:notPp");
    }
    if (!outs.empty()) outs[0] = structs::field(pp, "breaks");
    if (outs.size() > 1u) outs[1] = structs::field(pp, "coefs");
    if (outs.size() > 2u) outs[2] = structs::hasField(pp, "pieces") ? structs::field(pp, "pieces") : Value::scalar(0.0, mr);
    if (outs.size() > 3u) outs[3] = structs::hasField(pp, "order") ? structs::field(pp, "order") : Value::scalar(0.0, mr);
    if (outs.size() > 4u) outs[4] = structs::hasField(pp, "dim") ? structs::field(pp, "dim") : Value::scalar(1.0, mr);
}

Value ppval(const Value &pp, const Value &xq, keel::Allocator *mr)
{
    if (!pp.isStruct() || !structs::hasField(pp, "breaks") || !structs::hasField(pp, "coefs")) {
        throw Error("ppval: first argument must be a pp struct",
                    0, 0, "ppval", "", "numkit:ppval:notPp");
    }
    const Value &breaks = structs::field(pp, "breaks");
    const Value &coefs = structs::field(pp, "coefs");
    if (breaks.numel() < 2u) {
        throw Error("ppval: breaks must have at least 2 entries",
                    0, 0, "ppval", "", "numkit:ppval:breaks");
    }

    const keel::usize L = breaks.numel() - 1u;
    const keel::usize cR = coefs.dims().rows();
    const keel::usize order = coefs.dims().cols();
    const keel::usize dimVal = (structs::hasField(pp, "dim") && structs::field(pp, "dim").isScalar())
        ? keel::as<keel::usize>(keel::max(1.0, structs::field(pp, "dim").toScalar()))
        : 1u;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> bp = coerce::viewDouble(breaks, scratch);
    const keel::ArrayRef<keel::f64> cp = coerce::viewDouble(coefs, scratch);
    const keel::ArrayRef<keel::f64> xqv = coerce::viewDouble(xq, scratch);
    const keel::usize N = xq.numel();

    if (dimVal > 1u) {
        Value out = Value::matrixUninit(dimVal, N, ValueType::DOUBLE, mr);
        keel::discard(stem::interp::ppval_nd(
            {bp.data(), L + 1u}, keel::MatRef<keel::f64>({cp.data(), cR * order}, cR, order),
            dimVal, xqv, keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), dimVal * N}, dimVal, N)));
        return out;
    }

    Value out = createLike(xq, ValueType::DOUBLE, mr);
    keel::discard(stem::interp::ppval(
        {bp.data(), L + 1u}, keel::MatRef<keel::f64>({cp.data(), cR * order}, cR, order),
        xqv, {out.dataMut<keel::f64>(), N}));
    return out;
}

void griddata(const Value &x, const Value &y, const Value &v, const Value &xqIn, const Value &yqIn,
              keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(5u + opts.size(), 5u, 7u, "griddata");

    const keel::usize n = x.numel();
    if (y.numel() != n || v.numel() != n) {
        throw Error("griddata: x, y, v must have the same numel",
                    0, 0, "griddata", "", "numkit:griddata:shape");
    }

    const keel::String methodStr = (!opts.empty() && opts[0].isText())
        ? opts[0].toString()
        : keel::String::from("linear");
    const stem::geom::ScatteredMethod method = detail::mp_parseScatteredMethod(methodStr.as_ref());

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value xqExpanded, yqExpanded;
    const bool bothVectors = xqIn.dims().isVector() && yqIn.dims().isVector();
    const bool diffOrient = (xqIn.dims().rows() == 1u) != (yqIn.dims().rows() == 1u);
    if (bothVectors && (xqIn.numel() != yqIn.numel() || (diffOrient && xqIn.numel() > 1u) || outs.size() >= 3u)) {
        const keel::ArrayRef<keel::f64> xqv = coerce::viewDouble(xqIn, scratch);
        const keel::ArrayRef<keel::f64> yqv = coerce::viewDouble(yqIn, scratch);
        const keel::usize rows = yqv.size();
        const keel::usize cols = xqv.size();
        xqExpanded = Value::matrixUninit(rows, cols, ValueType::DOUBLE, mr);
        yqExpanded = Value::matrixUninit(rows, cols, ValueType::DOUBLE, mr);
        keel::discard(stem::interp::meshgrid_expand_2d(
            xqv, yqv,
            keel::MutMatRef<keel::f64>({xqExpanded.dataMut<keel::f64>(), rows * cols}, rows, cols),
            keel::MutMatRef<keel::f64>({yqExpanded.dataMut<keel::f64>(), rows * cols}, rows, cols)));
    }

    const Value &xq = xqExpanded.isUnset() ? xqIn : xqExpanded;
    const Value &yq = yqExpanded.isUnset() ? yqIn : yqExpanded;
    if (xq.numel() != yq.numel()) {
        throw Error("griddata: xq and yq must have the same numel",
                    0, 0, "griddata", "", "numkit:griddata:queryShape");
    }

    const keel::usize nq = xq.numel();
    Value vq = Value::matrix(xq.dims().rows(), xq.dims().cols(), ValueType::DOUBLE, mr);
    keel::discard(stem::geom::griddata(
        coerce::viewDouble(x, scratch), coerce::viewDouble(y, scratch), coerce::viewDouble(v, scratch),
        coerce::viewDouble(xq, scratch), coerce::viewDouble(yq, scratch), method,
        keel::MutArrayRef<keel::f64>(vq.dataMut<keel::f64>(), nq), scratch.allocator()));

    if (outs.size() >= 3u) {
        outs[0] = xq;
        outs[1] = yq;
        outs[2] = keel::move(vq);
    } else if (!outs.empty()) {
        outs[0] = keel::move(vq);
    }
}

Value griddatan(const Value &X, const Value &v, const Value &xi, const Value &methodArg,
                const Value &options, keel::Allocator *mr)
{
    keel::unused(options);
    const keel::usize m = X.dims().rows();
    const keel::usize n = X.dims().cols();
    if (v.numel() != m) {
        throw Error("griddatan: length(v) must equal rows(X)",
                    0, 0, "griddatan", "", "numkit:griddatan:shape");
    }
    const keel::usize k = xi.dims().rows();
    if (xi.dims().cols() != n) {
        throw Error("griddatan: cols(xi) must equal cols(X)",
                    0, 0, "griddatan", "", "numkit:griddatan:queryDim");
    }

    keel::String method = (!methodArg.isUnset() && methodArg.isText())
        ? methodArg.toString()
        : keel::String::from("linear");
    method.to_ascii_lower_in_place();

    Value out = Value::matrix(k, 1u, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (method == "nearest") {
        if (k == 0u) return out;
        keel::discard(stem::geom::griddatan_nearest(
            coerce::viewMatDouble(X, scratch), coerce::viewDouble(v, scratch), coerce::viewMatDouble(xi, scratch),
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), k)));
        return out;
    }

    if (method == "linear") {
        if (k == 0u) return out;
        if (n == 2u) {
            const auto xd = coerce::viewDouble(X, scratch);
            const auto vd = coerce::viewDouble(v, scratch);
            const auto xid = coerce::viewDouble(xi, scratch);
            keel::discard(stem::geom::griddata(
                keel::ArrayRef<keel::f64>(xd.data(), m),
                keel::ArrayRef<keel::f64>(xd.data() + m, m),
                vd,
                keel::ArrayRef<keel::f64>(xid.data(), k),
                keel::ArrayRef<keel::f64>(xid.data() + k, k),
                stem::geom::ScatteredMethod::Linear,
                keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), k), scratch.allocator()));
            return out;
        }
        const keel::Error err = stem::geom::griddatan_linear(
            coerce::viewMatDouble(X, scratch), coerce::viewDouble(v, scratch), coerce::viewMatDouble(xi, scratch),
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), k), scratch.allocator());
        if (!err.is_ok()) {
            throw Error("griddatan: linear interpolation failed for given dimension or point configuration",
                        0, 0, "griddatan", "", "numkit:griddatan:linearFailed");
        }
        return out;
    }

    throw Error(keel::format("griddatan: unknown method '{}' (supported: 'linear', 'nearest')", method),
                0, 0, "griddatan", "", "numkit:griddatan:badMethod");
}

} // namespace numkit::math
