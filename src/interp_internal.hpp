// PRIVATE (src-level) internal helpers for modules/math interp translation units.
// Never part of the public <numkit/math.hpp> API.
#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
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
#include <numkit/value/coercions.hpp>

namespace numkit::math::detail {

inline bool mi_isSingleValue(const Value &v) noexcept
{
    return v.type() == ValueType::SINGLE || v.type() == ValueType::COMPLEX_SINGLE;
}

inline Dims mi_dimsFromShape(keel::ArrayRef<keel::usize> shape)
{
    if (shape.size() <= 1u) {
        return Dims(shape.empty() ? 0u : shape[0], 1u);
    }
    if (shape.size() == 2u) return Dims(shape[0], shape[1]);
    if (shape.size() == 3u) return Dims(shape[0], shape[1], shape[2]);
    return Dims(shape.data(), keel::as<keel::i32>(shape.size()));
}

inline Value mp_allocInterpResult(const Value &xq, keel::usize nq, ValueType vt,
                                  keel::Allocator *mr)
{
    Value out;
    if (!xq.dims().is3D() && xq.dims().ndim() <= 2 && (xq.dims().isVector() || xq.isScalar())) {
        const bool isRow = (xq.dims().rows() == 1u);
        out = isRow ? Value::matrixUninit(1u, nq, vt, mr)
                    : Value::matrixUninit(nq, 1u, vt, mr);
    } else {
        out = createForDimsUninit(xq.dims(), vt, mr);
    }
    return out;
}

inline stem::interp::Interp1Method mp_parseInterp1Method(keel::StringRef method)
{
    if (method.empty() || method.equals_ignore_ascii_case("linear")) return stem::interp::Interp1Method::Linear;
    if (method.equals_ignore_ascii_case("nearest")) return stem::interp::Interp1Method::Nearest;
    if (method.equals_ignore_ascii_case("previous")) return stem::interp::Interp1Method::Previous;
    if (method.equals_ignore_ascii_case("next")) return stem::interp::Interp1Method::Next;
    if (method.equals_ignore_ascii_case("spline")) return stem::interp::Interp1Method::Spline;
    if (method.equals_ignore_ascii_case("pchip")) return stem::interp::Interp1Method::Pchip;
    if (method.equals_ignore_ascii_case("makima")) return stem::interp::Interp1Method::Makima;
    if (method.equals_ignore_ascii_case("cubic") || method.equals_ignore_ascii_case("v5cubic"))
        return stem::interp::Interp1Method::Cubic;
    throw Error(keel::format("interp1: unknown method '{}'", method),
                0, 0, "interp1", "", "numkit:interp1:badMethod");
}

inline stem::interp::Interp2Method mp_parseInterp2Method(keel::StringRef m)
{
    if (m.empty() || m.equals_ignore_ascii_case("linear")) return stem::interp::Interp2Method::Linear;
    if (m.equals_ignore_ascii_case("nearest")) return stem::interp::Interp2Method::Nearest;
    if (m.equals_ignore_ascii_case("cubic")) return stem::interp::Interp2Method::Cubic;
    if (m.equals_ignore_ascii_case("spline")) return stem::interp::Interp2Method::Spline;
    if (m.equals_ignore_ascii_case("pchip") || m.equals_ignore_ascii_case("makima")) {
        throw Error(keel::format("interp2: '{}' method not supported (linear / nearest / cubic / spline available)", m),
                    0, 0, "interp2", "", "numkit:interp2:unsupportedMethod");
    }
    throw Error(keel::format("interp2: unknown method '{}'", m),
                0, 0, "interp2", "", "numkit:interp2:badMethod");
}

inline stem::interp::InterpNMethod mp_parseInterpNMethod(keel::StringRef m, keel::StringRef fn)
{
    if (m.empty() || m.equals_ignore_ascii_case("linear")) return stem::interp::InterpNMethod::Linear;
    if (m.equals_ignore_ascii_case("nearest")) return stem::interp::InterpNMethod::Nearest;
    if (m.equals_ignore_ascii_case("spline")) return stem::interp::InterpNMethod::Spline;
    if (m.equals_ignore_ascii_case("cubic") || m.equals_ignore_ascii_case("v5cubic"))
        return stem::interp::InterpNMethod::Cubic;
    if (m.equals_ignore_ascii_case("makima")) return stem::interp::InterpNMethod::Makima;
    if (m.equals_ignore_ascii_case("pchip")) return stem::interp::InterpNMethod::Pchip;
    throw Error(keel::format("{}: unknown method '{}'", fn, m),
                0, 0, fn, "", keel::format("numkit:{}:badMethod", fn));
}

inline stem::geom::ScatteredMethod mp_parseScatteredMethod(keel::StringRef m)
{
    if (m.empty() || m.equals_ignore_ascii_case("linear")) return stem::geom::ScatteredMethod::Linear;
    if (m.equals_ignore_ascii_case("nearest")) return stem::geom::ScatteredMethod::Nearest;
    if (m.equals_ignore_ascii_case("v4")) return stem::geom::ScatteredMethod::BiharmonicV4;
    if (m.equals_ignore_ascii_case("natural")) return stem::geom::ScatteredMethod::Natural;
    if (m.equals_ignore_ascii_case("cubic")) return stem::geom::ScatteredMethod::Cubic;
    throw Error(keel::format("griddata: unknown method '{}'", m),
                0, 0, "griddata", "", "numkit:griddata:badMethod");
}

inline void mp_readGridAxis(const Value &g, keel::Array<keel::f64> &out, keel::StringRef axis)
{
    keel::ArenaTemp scratch = keel::get_scratch(out.allocator());
    const keel::ArrayRef<keel::f64> gv = numkit::coerce::viewDouble(g, scratch);
    if (g.dims().isVector() || g.isScalar()) {
        out.resize(gv.size());
        if (!gv.empty()) keel::copy_n(gv.data(), gv.size(), out.data());
        return;
    }
    const keel::usize r = g.dims().rows();
    const keel::usize c = g.dims().cols();
    const keel::usize p = g.dims().is3D() ? g.dims().pages() : 1u;
    const keel::i32 preferred = (axis == "X") ? 1 : (axis == "Y") ? 0 : (axis == "Z") ? 2 : 1;
    out = stem::interp::extract_grid_axis(gv, r, c, p, preferred, out.allocator());
}

inline keel::Array<Value> mp_collectArgs1(const Value &a0, keel::ArrayRef<Value> opts,
                                          keel::Allocator *sa)
{
    keel::Array<Value> all(sa);
    all.reserve(1u + opts.size());
    all.push_back(a0);
    for (keel::usize i = 0u; i < opts.size(); ++i) all.push_back(opts[i]);
    return all;
}

inline void mp_interpnAnalyzeArgs(keel::ArrayRef<Value> args, bool &anyMultiDimOut,
                                  keel::usize &leadingDataOut, keel::i32 &maxNdOut)
{
    auto isMultiDim = [](const Value &v) {
        return v.dims().ndim() >= 3 || (v.dims().rows() > 1u && v.dims().cols() > 1u);
    };
    anyMultiDimOut = false;
    leadingDataOut = 0u;
    while (leadingDataOut < args.size() && !args[leadingDataOut].isText()) {
        if (isMultiDim(args[leadingDataOut])) anyMultiDimOut = true;
        ++leadingDataOut;
    }
    maxNdOut = 2;
    for (keel::usize i = 0u; i < leadingDataOut; ++i) {
        const keel::i32 nd = args[i].dims().is3D() ? 3
                             : (args[i].dims().ndim() <= 2 ? 2 : args[i].dims().ndim());
        if (nd > maxNdOut) maxNdOut = nd;
    }
}

inline void mp_interpnBuildGridsAndQueries(
    const Value &v, keel::ArrayRef<Value> gridsIn, keel::ArrayRef<Value> queriesIn,
    keel::Array<keel::usize> &vShape, keel::Array<keel::Array<keel::f64>> &gridStorage,
    keel::Array<keel::Array<keel::f64>> &queryStorage,
    keel::Array<keel::ArrayRef<keel::f64>> &gridRefs,
    keel::Array<keel::ArrayRef<keel::f64>> &xqRefs,
    keel::Array<keel::usize> &outShape, keel::ArenaTemp &scratch)
{
    keel::Allocator *sa = scratch.allocator();
    const keel::i32 nd = keel::as<keel::i32>(queriesIn.size());
    const keel::usize nDim = keel::as<keel::usize>(nd);
    vShape.resize(nDim);
    keel::Array<keel::usize> vStrides(nDim, keel::usize{1u}, sa);
    keel::usize strideAcc = 1u;
    for (keel::i32 d = 0; d < nd; ++d) {
        const keel::usize sd = (d < v.dims().ndim()) ? keel::as<keel::usize>(v.dims().dim(d)) : 1u;
        if (sd < 2u) {
            throw Error("interpn: each dimension of V must have length >= 2",
                        0, 0, "interpn", "", "numkit:interpn:smallDim");
        }
        const keel::usize ud = keel::as<keel::usize>(d);
        vShape[ud] = sd;
        vStrides[ud] = strideAcc;
        strideAcc *= sd;
    }

    gridStorage.reserve(nDim);
    gridRefs.resize(nDim);
    const bool hasGrids = !gridsIn.empty();
    for (keel::usize d = 0u; d < nDim; ++d) {
        const keel::usize sd = vShape[d];
        if (!hasGrids) {
            keel::Array<keel::f64> gdVec(sd, sa);
            stem::interp::fill_index_grid_1based(gdVec.as_mut_ref());
            gridStorage.push_back(keel::move(gdVec));
            gridRefs[d] = gridStorage.back().as_ref();
        } else {
            const Value &Gd = gridsIn[d];
            const keel::ArrayRef<keel::f64> gdv = numkit::coerce::viewDouble(Gd, scratch);
            if (Gd.numel() == sd) {
                gridRefs[d] = gdv;
            } else {
                keel::Array<keel::f64> gdVec(sd, sa);
                keel::discard(stem::interp::extract_strided_grid_axis(gdv, vStrides[d], gdVec.as_mut_ref()));
                gridStorage.push_back(keel::move(gdVec));
                gridRefs[d] = gridStorage.back().as_ref();
            }
        }
    }

    keel::usize firstNonScalar = nDim;
    bool sameShape = true;
    bool allVecOrScalar = true;
    for (keel::usize d = 0u; d < nDim; ++d) {
        const Value &qd = queriesIn[d];
        if (!qd.dims().isVector() && !qd.isScalar()) allVecOrScalar = false;
        if (!qd.isScalar()) {
            if (firstNonScalar == nDim) firstNonScalar = d;
            else if (qd.dims() != queriesIn[firstNonScalar].dims()) sameShape = false;
        }
    }

    xqRefs.resize(nDim);
    if (sameShape) {
        const Value &ref = queriesIn[(firstNonScalar < nDim) ? firstNonScalar : 0u];
        const keel::i32 rNd = keel::max<keel::i32>(2, ref.dims().ndim());
        outShape.resize(keel::as<keel::usize>(rNd));
        for (keel::i32 k = 0; k < rNd; ++k) {
            outShape[keel::as<keel::usize>(k)] = (k < ref.dims().ndim()) ? keel::as<keel::usize>(ref.dims().dim(k)) : 1u;
        }
        for (keel::usize d = 0u; d < nDim; ++d) xqRefs[d] = numkit::coerce::viewDouble(queriesIn[d], scratch);
        return;
    }

    if (!allVecOrScalar) {
        throw Error("interpn: query arrays must have the same size",
                    0, 0, "interpn", "", "numkit:interpn:queryShape");
    }

    outShape.resize(nDim);
    keel::Array<keel::ArrayRef<keel::f64>> qAxisRefs(nDim, sa);
    for (keel::usize d = 0u; d < nDim; ++d) {
        outShape[d] = queriesIn[d].numel();
        qAxisRefs[d] = numkit::coerce::viewDouble(queriesIn[d], scratch);
    }
    if (stem::interp::expand_ndgrid_queries(qAxisRefs.as_ref(), queryStorage, sa) != keel::ErrorCode::Ok) {
        throw Error("interpn: failed to expand grid queries",
                    0, 0, "interpn", "", "numkit:interpn:queryShape");
    }
    for (keel::usize d = 0u; d < nDim; ++d) xqRefs[d] = queryStorage[d].as_ref();
}

inline void mi_expandMeshgrid3D(
    keel::ArrayRef<keel::f64> xVec, keel::ArrayRef<keel::f64> yVec, keel::ArrayRef<keel::f64> zVec,
    keel::Array<keel::Array<keel::f64>> &queryStorage,
    keel::ArrayRef<keel::f64> &xqRef, keel::ArrayRef<keel::f64> &yqRef,
    keel::ArrayRef<keel::f64> &zqRef, keel::Allocator *sa)
{
    const keel::usize total = yVec.size() * xVec.size() * zVec.size();
    keel::Array<keel::f64> xBuf(total, sa), yBuf(total, sa), zBuf(total, sa);
    keel::discard(stem::interp::expand_meshgrid_3d(
        xVec, yVec, zVec, xBuf.as_mut_ref(), yBuf.as_mut_ref(), zBuf.as_mut_ref()));
    queryStorage.reserve(queryStorage.size() + 3u);
    queryStorage.push_back(keel::move(xBuf));
    xqRef = queryStorage.back().as_ref();
    queryStorage.push_back(keel::move(yBuf));
    yqRef = queryStorage.back().as_ref();
    queryStorage.push_back(keel::move(zBuf));
    zqRef = queryStorage.back().as_ref();
}

inline void mi_buildRefinedAxes3D(
    keel::usize R, keel::usize C, keel::usize P, keel::i32 kRefine,
    keel::Array<keel::f64> &xGrid, keel::Array<keel::f64> &yGrid, keel::Array<keel::f64> &zGrid,
    Dims &outDims, keel::Array<keel::Array<keel::f64>> &queryStorage,
    keel::ArrayRef<keel::f64> &xqRef, keel::ArrayRef<keel::f64> &yqRef,
    keel::ArrayRef<keel::f64> &zqRef, keel::Allocator *sa)
{
    xGrid.resize(C);
    yGrid.resize(R);
    zGrid.resize(P);
    stem::interp::fill_index_grid_1based(xGrid.as_mut_ref());
    stem::interp::fill_index_grid_1based(yGrid.as_mut_ref());
    stem::interp::fill_index_grid_1based(zGrid.as_mut_ref());

    keel::Array<keel::f64> xv(sa), yv(sa), zv(sa);
    keel::discard(stem::interp::build_refined_grid_1based(C, kRefine, xv, sa));
    keel::discard(stem::interp::build_refined_grid_1based(R, kRefine, yv, sa));
    keel::discard(stem::interp::build_refined_grid_1based(P, kRefine, zv, sa));
    outDims = Dims(yv.size(), xv.size(), zv.size());
    mi_expandMeshgrid3D(xv.as_ref(), yv.as_ref(), zv.as_ref(), queryStorage, xqRef, yqRef, zqRef, sa);
}

inline void mi_expandInterp3Queries(
    const Value &Xq, const Value &Yq, const Value &Zq, Dims &outDims,
    keel::Array<keel::Array<keel::f64>> &queryStorage,
    keel::ArrayRef<keel::f64> &xqRef, keel::ArrayRef<keel::f64> &yqRef,
    keel::ArrayRef<keel::f64> &zqRef, keel::ArenaTemp &scratch)
{
    const Value *qs[3] = {&Xq, &Yq, &Zq};
    const Value *firstNonScalar = nullptr;
    bool sameShape = true;
    bool allVecOrScalar = true;
    for (keel::usize i = 0u; i < 3u; ++i) {
        if (!qs[i]->dims().isVector() && !qs[i]->isScalar()) allVecOrScalar = false;
        if (!qs[i]->isScalar()) {
            if (!firstNonScalar) firstNonScalar = qs[i];
            else if (qs[i]->dims() != firstNonScalar->dims()) sameShape = false;
        }
    }
    if (sameShape) {
        outDims = firstNonScalar ? firstNonScalar->dims() : Dims(1u, 1u);
        xqRef = numkit::coerce::viewDouble(Xq, scratch);
        yqRef = numkit::coerce::viewDouble(Yq, scratch);
        zqRef = numkit::coerce::viewDouble(Zq, scratch);
        return;
    }
    if (!allVecOrScalar) {
        throw Error("interp3: Xq, Yq, Zq must have the same size",
                    0, 0, "interp3", "", "numkit:interp3:queryShape");
    }
    const keel::ArrayRef<keel::f64> xVec = numkit::coerce::viewDouble(Xq, scratch);
    const keel::ArrayRef<keel::f64> yVec = numkit::coerce::viewDouble(Yq, scratch);
    const keel::ArrayRef<keel::f64> zVec = numkit::coerce::viewDouble(Zq, scratch);
    outDims = Dims(yVec.size(), xVec.size(), zVec.size());
    mi_expandMeshgrid3D(xVec, yVec, zVec, queryStorage, xqRef, yqRef, zqRef, scratch.allocator());
}

inline void mi_applyInterp2Extrap(
    keel::ArrayRef<keel::f64> xGrid, keel::ArrayRef<keel::f64> yGrid,
    keel::ArrayRef<keel::f64> xq, keel::ArrayRef<keel::f64> yq,
    bool isGrid, keel::f64 extrapVal, keel::MutArrayRef<keel::f64> out) noexcept
{
    stem::interp::apply_extrap_2d(xGrid, yGrid, xq, yq, isGrid, extrapVal, out);
}

} // namespace numkit::math::detail
