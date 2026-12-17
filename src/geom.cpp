#include <keel/algo.h>
#include <numkit/math.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/value_factory.hpp>
#include "geom_internal.hpp"
#include "math_quad_geom_internal.hpp"

namespace numkit::math {

void inpolygon(const Value &xq, const Value &yq, const Value &xv, const Value &yv,
               keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(xq, "inpolygon", "xq", 1, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(yq, "inpolygon", "yq", 2, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(xv, "inpolygon", "xv", 3, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(yv, "inpolygon", "yv", 4, argcheck::Attr::Real);
    if (xv.numel() != yv.numel()) {
        throw Error("inpolygon: xv and yv must have the same numel",
                    0, 0, "inpolygon", "", "numkit:inpolygon:polyShape");
    }

    Value xqAdj = xq;
    Value yqAdj = yq;
    if (xq.isScalar() && !yq.isScalar()) {
        xqAdj = Value::forDimsUninit(yq.dims(), ValueType::DOUBLE, mr);
        if (yq.numel() > 0u) keel::fill_n(xqAdj.dataMut<keel::f64>(), yq.numel(), xq.toScalar());
    } else if (!xq.isScalar() && yq.isScalar()) {
        yqAdj = Value::forDimsUninit(xq.dims(), ValueType::DOUBLE, mr);
        if (xq.numel() > 0u) keel::fill_n(yqAdj.dataMut<keel::f64>(), xq.numel(), yq.toScalar());
    } else if (xq.numel() != yq.numel()) {
        throw Error("inpolygon: xq and yq must have the same numel",
                    0, 0, "inpolygon", "", "numkit:inpolygon:queryShape");
    }

    const Dims &qDims = xqAdj.dims();
    const keel::usize nQ = xqAdj.numel();
    Value inVal = Value::forDims(qDims, ValueType::LOGICAL, mr);
    const bool wantOn = outs.size() >= 2u;
    Value onVal = wantOn ? Value::forDims(qDims, ValueType::LOGICAL, mr) : Value();

    if (nQ > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::MutByteRef onRef = wantOn
            ? keel::MutByteRef(onVal.logicalSpanMut().data(), nQ)
            : keel::MutByteRef{};
        keel::discard(stem::geom::inpolygon(
            coerce::viewDouble(xqAdj, scratch), coerce::viewDouble(yqAdj, scratch),
            coerce::viewDouble(xv, scratch), coerce::viewDouble(yv, scratch),
            keel::MutByteRef(inVal.logicalSpanMut().data(), nQ), onRef));
    }

    if (outs.size() >= 1u) outs[0] = keel::move(inVal);
    if (wantOn) outs[1] = keel::move(onVal);
}

Value inpolygon(const Value &xq, const Value &yq, const Value &xv, const Value &yv,
                keel::Allocator *mr)
{
    Value out;
    inpolygon(xq, yq, xv, yv, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void convhull(const Value &x, const Value &y, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool singleMatWithOpts = !y.isUnset() && y.isText();
    const Value &yArg = singleMatWithOpts ? Value() : y;
    if (singleMatWithOpts) {
        keel::discard(argcheck::expectedChoice(y, {"simplify"}, 2, "Simplify", "convhull"));
        if (opts.size() != 1u) {
            throw Error("convhull: 'Simplify' option requires a logical scalar value",
                        0, 0, "convhull", "", "numkit:convhull:nvMismatch");
        }
        detail::mg_checkBoolScalar(opts[0], 3, "Simplify", "convhull");
    } else if (!opts.empty()) {
        const keel::StringRef names[1] = {"simplify"};
        argcheck::forEachNvPair(opts, 0u, keel::ArrayRef<keel::StringRef>(names, 1u),
                                "convhull", "numkit:convhull:badFlag",
                                [](keel::usize, const Value &v) {
                                    detail::mg_checkBoolScalar(v, 3, "Simplify", "convhull");
                                });
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> xv{};
    keel::ArrayRef<keel::f64> yv{};
    keel::usize nPts = 0u;
    detail::mg_extractXY(x, yArg, "convhull", true, scratch, xv, yv, nPts);

    auto hullRes = stem::geom::convhull_with_area(xv, yv, scratch.allocator());
    if (!hullRes.is_ok()) {
        throw Error("convhull: failed to compute convex hull",
                    0, 0, "convhull", "", "numkit:convhull:failed");
    }
    if (stem::geom::is_collinear_2d(xv, yv, hullRes->indices.as_ref(), hullRes->area)) {
        throw Error("convhull: points are collinear or fewer than 3 distinct non-collinear points",
                    0, 0, "convhull", "", "numkit:convhull:collinear");
    }
    if (outs.size() >= 1u) {
        outs[0] = fromIndices0Based(hullRes->indices.as_ref(), false, mr);
    }
    if (outs.size() >= 2u) {
        outs[1] = Value::scalar(hullRes->area, mr);
    }
}

Value convhull(const Value &x, const Value &y, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    convhull(x, y, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value polyarea(const Value &x, const Value &y, const Value &dim, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(x, "polyarea", "x", 1, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(y, "polyarea", "y", 2, argcheck::Attr::Real);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if ((x.dims().isVector() || x.isScalar()) && (y.dims().isVector() || y.isScalar()) &&
        dim.isUnset()) {
        if (x.numel() != y.numel()) {
            throw Error("polyarea: x and y must have the same numel",
                        0, 0, "polyarea", "", "numkit:polyarea:shape");
        }
        if (x.numel() < 3u) return Value::scalar(0.0, mr);
        const auto res = stem::geom::polyarea(coerce::viewDouble(x, scratch), coerce::viewDouble(y, scratch));
        return Value::scalar(res.value_or(0.0), mr);
    }

    if (x.dims() != y.dims()) {
        throw Error("polyarea: x and y must have the same size",
                    0, 0, "polyarea", "", "numkit:polyarea:shape");
    }
    const Dims &d = x.dims();
    const keel::i32 dim1 = dim.isUnset() ? detail::mq_firstNonSingletonDim(d)
                                         : argcheck::dimArg(dim, "polyarea");
    const keel::i32 dim0 = dim1 - 1;
    keel::usize inner = 1u, axisLen = 1u, outer = 1u;
    detail::mq_axisStrides(d, dim1, inner, axisLen, outer);

    const Dims outDims = (dim0 < d.ndim()) ? d.withDim(dim0, 1u) : d;
    if (x.isEmpty()) return Value::forDims(outDims, ValueType::DOUBLE, mr);

    Value out = Value::forDimsUninit(outDims, ValueType::DOUBLE, mr);
    keel::discard(stem::geom::polyarea_along_axis(
        coerce::viewDouble(x, scratch), coerce::viewDouble(y, scratch), inner, axisLen, outer,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel())));
    return out;
}

void boundary(const Value &x, const Value &y, const Value &shrink, const Value &s4,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> xv{};
    keel::ArrayRef<keel::f64> yv{};
    keel::ArrayRef<keel::f64> zv{};
    keel::usize nPts = 0u;
    keel::f64 shrinkVal = 0.5;
    bool is3D = false;
    detail::mg_resolveBoundaryArgs(x, y, shrink, s4, scratch, xv, yv, zv, nPts, shrinkVal, is3D);

    if (is3D) {
        auto res3 = stem::geom::boundary_3d_with_volume(xv, yv, zv, shrinkVal, scratch.allocator());
        if (!res3.is_ok()) {
            throw Error("boundary: failed to compute 3-D boundary",
                        0, 0, "boundary", "", "numkit:boundary:failed");
        }
        if (outs.size() >= 1u) {
            const keel::usize nf = res3->facets.size();
            Value fOut = Value::matrix(nf, 3u, ValueType::DOUBLE, mr);
            if (nf > 0u) {
                keel::discard(stem::geom::triangles_to_1based(res3->facets.as_ref(), fOut.mutMatRef<keel::f64>()));
            }
            outs[0] = keel::move(fOut);
        }
        if (outs.size() >= 2u) {
            outs[1] = Value::scalar(res3->volume, mr);
        }
        return;
    }

    auto res = stem::geom::boundary_with_area(xv, yv, shrinkVal, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("boundary: failed to compute boundary",
                    0, 0, "boundary", "", "numkit:boundary:failed");
    }
    if (outs.size() >= 1u) {
        outs[0] = fromIndices0Based(res->indices.as_ref(), false, mr);
    }
    if (outs.size() >= 2u) {
        outs[1] = Value::scalar(res->area, mr);
    }
}

Value boundary(const Value &x, const Value &y, const Value &shrink, const Value &s4, keel::Allocator *mr)
{
    Value out;
    boundary(x, y, shrink, s4, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value delaunay(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> xv{};
    keel::ArrayRef<keel::f64> yv{};
    keel::ArrayRef<keel::f64> zv{};
    keel::usize nPts = 0u;
    bool is3D = false;
    detail::mg_extractDelaunayPoints(x, y, z, scratch, xv, yv, zv, nPts, is3D);

    if (is3D) {
        if (nPts < 4u) return Value::matrix(0u, 4u, ValueType::DOUBLE, mr);
        auto tetsRes = stem::geom::delaunay_3d(xv, yv, zv, scratch.allocator());
        if (!tetsRes.is_ok() || tetsRes->empty()) {
            return Value::matrix(0u, 4u, ValueType::DOUBLE, mr);
        }
        const keel::usize m = tetsRes->size();
        Value out = Value::matrixUninit(m, 4u, ValueType::DOUBLE, mr);
        keel::discard(stem::geom::tetrahedra_to_1based(tetsRes->as_ref(), out.mutMatRef<keel::f64>()));
        return out;
    }

    if (nPts < 3u) return Value::matrix(0u, 3u, ValueType::DOUBLE, mr);

    auto trisRes = stem::geom::delaunay(xv, yv, scratch.allocator());
    if (!trisRes.is_ok() || trisRes->empty()) {
        return Value::matrix(0u, 3u, ValueType::DOUBLE, mr);
    }
    const keel::usize m = trisRes->size();
    Value out = Value::matrixUninit(m, 3u, ValueType::DOUBLE, mr);
    keel::discard(stem::geom::triangles_to_1based(trisRes->as_ref(), out.mutMatRef<keel::f64>()));
    return out;
}

Value rectint(const Value &a, const Value &b, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(a, "rectint", "A", 1, argcheck::Attr::Real | argcheck::Attr::Matrix2D);
    argcheck::requireNumericOrLogical(b, "rectint", "B", 2, argcheck::Attr::Real | argcheck::Attr::Matrix2D);
    if (a.dims().cols() != 4u || b.dims().cols() != 4u) {
        throw Error("rectint: inputs must be M-by-4 and N-by-4 matrices",
                    0, 0, "rectint", "", "numkit:rectint:invalidSize");
    }
    const keel::usize m = a.dims().rows();
    const keel::usize n = b.dims().rows();
    const bool wantSingle = (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE);
    Value out = Value::matrix(m, n, ValueType::DOUBLE, mr);
    if (m > 0u && n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::Error err = stem::geom::rectint(
            coerce::viewMatDouble(a, scratch), coerce::viewMatDouble(b, scratch), out.mutMatRef<keel::f64>());
        if (!err.is_ok()) {
            throw Error("rectint: invalid rectangle dimensions",
                        0, 0, "rectint", "", "numkit:rectint:invalidSize");
        }
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
}

void dsearchn(const Value &p, const Value &a1, const Value &a2, const Value &a3,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value *pqVal = nullptr;
    const Value *tVal = nullptr;
    bool hasOutVal = false;
    keel::f64 outVal = 0.0;
    detail::mg_resolveDsearchnArgs(p, a1, a2, a3, pqVal, tVal, hasOutVal, outVal);

    const keel::usize nQ = pqVal->dims().rows();
    const bool wantD = outs.size() >= 2u;
    Value kOut = Value::matrixUninit(nQ, 1u, ValueType::DOUBLE, mr);
    Value dOut = wantD ? Value::matrixUninit(nQ, 1u, ValueType::DOUBLE, mr) : Value();

    if (nQ > 0u) {
        if (p.dims().rows() == 0u || p.dims().cols() == 0u) {
            throw Error("dsearchn: point matrix P must be non-empty",
                        0, 0, "dsearchn", "", "numkit:dsearchn:emptyP");
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::MatRef<keel::f64> tRef = (tVal && !tVal->isEmpty())
            ? coerce::viewMatDouble(*tVal, scratch)
            : keel::MatRef<keel::f64>{};
        const keel::MutArrayRef<keel::f64> dRef = wantD
            ? keel::MutArrayRef<keel::f64>(dOut.dataMut<keel::f64>(), nQ)
            : keel::MutArrayRef<keel::f64>{};
        const keel::Error err = stem::geom::dsearchn_tri(
            coerce::viewMatDouble(p, scratch), tRef, coerce::viewMatDouble(*pqVal, scratch),
            outVal, hasOutVal, keel::MutArrayRef<keel::f64>(kOut.dataMut<keel::f64>(), nQ), dRef);
        if (!err.is_ok()) {
            throw Error("dsearchn: incompatible point/triangulation dimensions",
                        0, 0, "dsearchn", "", "numkit:dsearchn:dimMismatch");
        }
    }

    if (outs.size() >= 1u) outs[0] = keel::move(kOut);
    if (wantD) outs[1] = keel::move(dOut);
}

Value dsearchn(const Value &p, const Value &a1, const Value &a2, const Value &a3,
               keel::Allocator *mr)
{
    Value out;
    dsearchn(p, a1, a2, a3, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void matchpairs(const Value &cost, const Value &costUnmatched, const Value &mode,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(cost, "matchpairs", "Cost", 1,
                                      argcheck::Attr::Real | argcheck::Attr::Matrix2D);
    const keel::f64 cU = argcheck::expectedReal(costUnmatched, 2, "costUnmatched", "matchpairs");
    if (keel::is_nan(cU)) {
        throw Error("matchpairs: costUnmatched cannot be NaN",
                    0, 0, "matchpairs", "", "numkit:matchpairs:invalidCostUnmatched");
    }
    bool maximize = false;
    if (!mode.isUnset()) {
        const keel::usize idx = argcheck::expectedChoice(mode, {"min", "max"}, 3, "mode", "matchpairs");
        maximize = (idx == 1u);
    }

    const keel::usize rows = cost.dims().rows();
    const keel::usize cols = cost.dims().cols();
    if (rows == 0u || cols == 0u) {
        if (outs.size() >= 1u) outs[0] = Value::matrix(0u, 2u, ValueType::DOUBLE, mr);
        if (outs.size() >= 2u) outs[1] = detail::mg_iota1Based(rows, mr);
        if (outs.size() >= 3u) outs[2] = detail::mg_iota1Based(cols, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto costFlat = coerce::viewDouble(cost, scratch);
    if (keel::any_of(costFlat, [](keel::f64 v) { return keel::is_nan(v); })) {
        throw Error("matchpairs: cost matrix cannot contain NaN",
                    0, 0, "matchpairs", "", "numkit:matchpairs:nanCost");
    }
    auto mpRes = stem::geom::matchpairs(coerce::viewMatDouble(cost, scratch), cU, maximize, scratch.allocator());
    if (!mpRes.is_ok()) {
        throw Error("matchpairs: invalid cost matrix",
                    0, 0, "matchpairs", "", "numkit:matchpairs:invalidCost");
    }

    if (outs.size() >= 1u) {
        const keel::usize nm = mpRes->matches.size();
        keel::sort(mpRes->matches,
                   [](const stem::geom::PairIndex &a, const stem::geom::PairIndex &b) {
                       return (a.col != b.col) ? (a.col < b.col) : (a.row < b.row);
                   });
        Value mOut = Value::matrixUninit(nm, 2u, ValueType::DOUBLE, mr);
        if (nm > 0u) {
            keel::discard(stem::geom::pairs_to_1based(mpRes->matches.as_ref(), mOut.mutMatRef<keel::f64>()));
        }
        outs[0] = keel::move(mOut);
    }
    if (outs.size() >= 2u) {
        outs[1] = fromIndices0Based(mpRes->unmatched_rows.as_ref(), false, mr);
    }
    if (outs.size() >= 3u) {
        outs[2] = fromIndices0Based(mpRes->unmatched_cols.as_ref(), false, mr);
    }
}

Value matchpairs(const Value &cost, const Value &costUnmatched, const Value &mode,
                 keel::Allocator *mr)
{
    Value out;
    matchpairs(cost, costUnmatched, mode, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void assignmentoptimal(const Value &distMatrix, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(distMatrix, "assignmentoptimal", "distMatrix", 1,
                                      argcheck::Attr::Real | argcheck::Attr::Matrix2D);
    const keel::usize nRows = distMatrix.dims().rows();
    const keel::usize nCols = distMatrix.dims().cols();
    if (nRows == 0u || nCols == 0u) {
        if (outs.size() >= 1u) outs[0] = Value::matrix(nRows, 1u, ValueType::DOUBLE, mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::geom::linear_assignment_munkres(
        coerce::viewMatDouble(distMatrix, scratch), scratch.allocator());
    if (res.is_err()) {
        throw Error("assignmentoptimal: all matrix elements must be non-negative",
                    0, 0, "assignmentoptimal", "", "numkit:assignmentoptimal:negativeCost");
    }

    if (outs.size() >= 1u) {
        Value aOut = Value::matrixUninit(nRows, 1u, ValueType::DOUBLE, mr);
        keel::discard(stem::geom::assignment_to_1based(
            res->row_to_col.as_ref(), keel::MutArrayRef<keel::f64>(aOut.dataMut<keel::f64>(), nRows)));
        outs[0] = keel::move(aOut);
    }
    if (outs.size() >= 2u) {
        outs[1] = Value::scalar(res->total_cost, mr);
    }
}

Value assignmentoptimal(const Value &distMatrix, keel::Allocator *mr)
{
    Value out;
    assignmentoptimal(distMatrix, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::math
