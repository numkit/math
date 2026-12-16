#pragma once

#include <numkit/math.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>

#include "interp_internal.hpp"

#include <stem/geom.h>
#include <stem/interp.h>

namespace numkit::math::detail {

inline const Value *mi_findProp(const keel::HashMap<keel::String, Value> &props,
                                 keel::StringRef name)
{
    const auto it = props.find(name);
    return (it != props.end()) ? &((*it).value) : nullptr;
}

inline Value mi_gridRange1Based(keel::usize n, keel::Allocator *mr)
{
    Value v = Value::matrixUninit(1u, n, ValueType::DOUBLE, mr);
    stem::interp::fill_index_grid_1based(keel::MutArrayRef<keel::f64>(v.dataMut<keel::f64>(), n));
    return v;
}

inline keel::Array<keel::f64> mi_sliceGridAxis(const Value &g, keel::usize dimIdx,
                                               keel::usize targetLen, keel::ArenaTemp &scratch)
{
    const keel::usize nDim = keel::as<keel::usize>(g.dims().ndim());
    keel::usize stride = 1u;
    for (keel::usize k = 0u; k < dimIdx && k < nDim; ++k) {
        stride *= keel::as<keel::usize>(g.dims().dim(keel::as<keel::i32>(k)));
    }
    keel::Array<keel::f64> axis(targetLen, scratch.allocator());
    const auto dv = numkit::coerce::viewDouble(g, scratch);
    if (g.numel() == targetLen) {
        keel::copy_n(dv.data(), targetLen, axis.data());
    } else if (stride * (targetLen - 1u) < dv.size()) {
        keel::discard(stem::interp::extract_strided_grid_axis(dv, stride, axis.as_mut_ref()));
    } else {
        keel::copy_n(dv.data(), keel::min(targetLen, dv.size()), axis.data());
    }
    return axis;
}

inline void mi_parseTrailingMethodExtrap(keel::ArrayRef<Value> args, keel::usize &nNumOut,
                                         keel::String &methodOut, keel::String &extrapOut,
                                         keel::StringRef defaultExtrap = {})
{
    nNumOut = 0u;
    while (nNumOut < args.size() && !args[nNumOut].isText()) ++nNumOut;
    methodOut = keel::String::from("linear");
    if (nNumOut < args.size() && args[nNumOut].isText()) {
        methodOut = args[nNumOut].toString();
    }
    if (nNumOut + 1u < args.size() && args[nNumOut + 1u].isText()) {
        extrapOut = args[nNumOut + 1u].toString();
    } else {
        extrapOut = !defaultExtrap.empty() ? keel::String::from(defaultExtrap) : methodOut.clone();
    }
}

inline Value mi_giConstruct(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    keel::usize nNum = 0u;
    keel::String method, extrap;
    mi_parseTrailingMethodExtrap(args, nNum, method, extrap, nullptr);
    if (nNum == 0u) {
        throw Error("griddedInterpolant: requires grid and value inputs",
                    0, 0, "griddedInterpolant", "", "numkit:griddedInterpolant:nargin");
    }

    auto state = keel::make_arc_in<ObjectState>(mr, mr);
    state->className = keel::String::from("griddedInterpolant", mr);
    Value V;
    Value gridCell;

    if (nNum == 1u) {
        V = args[0];
        if (V.dims().isVector() || V.isScalar()) {
            gridCell = numkit::cells::create(1u, 1u, mr);
            numkit::cells::atMut(gridCell, 0u) = mi_gridRange1Based(V.numel(), mr);
        } else {
            const keel::i32 nd = keel::max<keel::i32>(2, V.dims().ndim());
            gridCell = numkit::cells::create(1u, keel::as<keel::usize>(nd), mr);
            for (keel::i32 d = 0; d < nd; ++d) {
                numkit::cells::atMut(gridCell, keel::as<keel::usize>(d)) =
                    mi_gridRange1Based(keel::as<keel::usize>(V.dims().dim(d)), mr);
            }
        }
    } else if (nNum == 2u && args[0].isCell()) {
        gridCell = args[0];
        V = args[1];
    } else if (nNum == 2u) {
        V = args[1];
        gridCell = numkit::cells::create(1u, 1u, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto xv = numkit::coerce::viewDouble(args[0], scratch);
        Value g = Value::matrixUninit(1u, xv.size(), ValueType::DOUBLE, mr);
        keel::copy_n(xv.data(), xv.size(), g.dataMut<keel::f64>());
        numkit::cells::atMut(gridCell, 0u) = keel::move(g);
    } else {
        V = args[nNum - 1u];
        const keel::usize nd = nNum - 1u;
        gridCell = numkit::cells::create(1u, nd, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        for (keel::usize d = 0u; d < nd; ++d) {
            const keel::usize targetLen = (keel::as<keel::i32>(d) < V.dims().ndim())
                ? keel::as<keel::usize>(V.dims().dim(keel::as<keel::i32>(d)))
                : 1u;
            const auto ax = (args[d].dims().isVector() || args[d].isScalar())
                ? mi_sliceGridAxis(args[d], 0u, args[d].numel(), scratch)
                : mi_sliceGridAxis(args[d], d, targetLen, scratch);
            Value g = Value::matrixUninit(1u, ax.size(), ValueType::DOUBLE, mr);
            keel::copy_n(ax.data(), ax.size(), g.dataMut<keel::f64>());
            numkit::cells::atMut(gridCell, d) = keel::move(g);
        }
    }

    state->props.put(keel::String("GridVectors", mr), keel::move(gridCell));
    state->props.put(keel::String("Values", mr), keel::move(V));
    state->props.put(keel::String("Method", mr), Value::fromString(method.as_ref(), mr));
    state->props.put(keel::String("ExtrapolationMethod", mr), Value::fromString(extrap.as_ref(), mr));
    return numkit::objects::create(keel::StringRef("griddedInterpolant"), keel::move(state), false, mr);
}

inline Value mi_giEval(const Value &self, keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    const ObjectState *st = numkit::objects::stateConst(self);
    if (!st) {
        throw Error("griddedInterpolant: corrupted object state",
                    0, 0, "griddedInterpolant", "", "numkit:griddedInterpolant:badState");
    }
    const auto &props = st->props;
    const Value *gvPtr = mi_findProp(props, keel::StringRef("GridVectors"));
    const Value *vPtr = mi_findProp(props, keel::StringRef("Values"));
    const Value *mPtr = mi_findProp(props, keel::StringRef("Method"));
    const Value *ePtr = mi_findProp(props, keel::StringRef("ExtrapolationMethod"));
    if (!gvPtr || !vPtr || !gvPtr->isCell()) {
        throw Error("griddedInterpolant: corrupted object state",
                    0, 0, "griddedInterpolant", "", "numkit:griddedInterpolant:badState");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<Value> qArgs(sa);
    bool cellGridQuery = false;
    if (args.size() == 1u && args[0].isCell()) {
        cellGridQuery = true;
        const Value &c = args[0];
        qArgs.reserve(c.numel());
        for (keel::usize i = 0u; i < c.numel(); ++i) qArgs.push_back(numkit::cells::at(c, i));
    } else {
        qArgs.reserve(args.size());
        for (keel::usize i = 0u; i < args.size(); ++i) qArgs.push_back(args[i]);
    }

    const keel::String method = mPtr ? mPtr->toString() : keel::String::from("linear");
    keel::String extrapLower = ePtr ? ePtr->toString() : method.clone();
    extrapLower.to_ascii_lower_in_place();
    const bool extrapNone = (extrapLower == "none");

    const keel::usize nd = gvPtr->numel();
    if (nd == 1u) {
        if (qArgs.size() != 1u) {
            throw Error("griddedInterpolant: 1-D interpolant expects 1 query argument",
                        0, 0, "griddedInterpolant", "", "numkit:griddedInterpolant:nargin");
        }
        Value methodVal = Value::fromString(method.as_ref(), mr);
        if (extrapNone) {
            Value opt[2] = {qArgs[0], keel::move(methodVal)};
            return numkit::math::interp1(numkit::cells::at(*gvPtr, 0u), *vPtr, keel::ArrayRef<Value>(opt, 2u), mr);
        }
        Value extrapFlag = Value::fromString("extrap", mr);
        Value opt[3] = {qArgs[0], keel::move(methodVal), keel::move(extrapFlag)};
        return numkit::math::interp1(numkit::cells::at(*gvPtr, 0u), *vPtr, keel::ArrayRef<Value>(opt, 3u), mr);
    }

    if (qArgs.size() != nd) {
        throw Error("griddedInterpolant: query count must match number of grid dimensions",
                    0, 0, "griddedInterpolant", "", "numkit:griddedInterpolant:nargin");
    }

    const stem::interp::InterpNMethod m = mp_parseInterpNMethod(method.as_ref(), "griddedInterpolant");
    keel::Array<keel::usize> vShape(nd, sa), outShape(sa);
    keel::Array<keel::Array<keel::f64>> gridStorage(sa), queryStorage(sa);
    keel::Array<keel::ArrayRef<keel::f64>> gridRefs(nd, sa), xqRefs(sa);
    for (keel::usize d = 0u; d < nd; ++d) {
        vShape[d] = keel::as<keel::usize>(vPtr->dims().dim(keel::as<keel::i32>(d)));
        gridRefs[d] = numkit::coerce::viewDouble(numkit::cells::at(*gvPtr, d), scratch);
    }
    if (cellGridQuery) {
        outShape.resize(nd);
        keel::Array<keel::ArrayRef<keel::f64>> axes(nd, sa);
        for (keel::usize d = 0u; d < nd; ++d) {
            outShape[d] = qArgs[d].numel();
            axes[d] = numkit::coerce::viewDouble(qArgs[d], scratch);
        }
        keel::discard(stem::interp::expand_ndgrid_queries(axes.as_ref(), queryStorage, sa));
        xqRefs.resize(nd);
        for (keel::usize d = 0u; d < nd; ++d) xqRefs[d] = queryStorage[d].as_ref();
    } else {
        mp_interpnBuildGridsAndQueries(
            *vPtr, keel::ArrayRef<Value>{}, qArgs.as_ref(),
            vShape, gridStorage, queryStorage, gridRefs, xqRefs, outShape, scratch);
        for (keel::usize d = 0u; d < nd; ++d) gridRefs[d] = numkit::coerce::viewDouble(numkit::cells::at(*gvPtr, d), scratch);
    }

    const Dims outDims = mi_dimsFromShape(outShape.as_ref());
    if (outDims.numel() == 0u) return Value::forDims(outDims, ValueType::DOUBLE, mr);
    Value out = Value::forDimsUninit(outDims, ValueType::DOUBLE, mr);
    const keel::Error err = stem::interp::interpn_pointwise(
        numkit::coerce::viewDouble(*vPtr, scratch), vShape.as_ref(), gridRefs.as_ref(), xqRefs.as_ref(),
        m, extrapNone, extrapNone ? keel::kNaN : 0.0,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel()), sa);
    if (!err.is_ok()) {
        throw Error("griddedInterpolant: evaluation failed for supplied grid/method",
                    0, 0, "griddedInterpolant", "", "numkit:griddedInterpolant:failed");
    }
    return out;
}

inline Value mi_siConstruct(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    keel::usize nNum = 0u;
    keel::String method, extrap;
    mi_parseTrailingMethodExtrap(args, nNum, method, extrap, "linear");
    if (nNum < 2u) {
        throw Error("scatteredInterpolant: requires points and values",
                    0, 0, "scatteredInterpolant", "", "numkit:scatteredInterpolant:nargin");
    }

    Value pts, vals;
    if (nNum == 2u) {
        pts = args[0];
        const Value &vIn = args[1];
        vals = reshape2D(vIn, vIn.numel(), 1u, mr);
    } else {
        const keel::usize n = args[0].numel();
        const keel::usize dCols = nNum - 1u;
        pts = Value::matrixUninit(n, dCols, ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        for (keel::usize c = 0u; c < dCols; ++c) {
            const auto col = numkit::coerce::viewDouble(args[c], scratch);
            if (col.size() != n) {
                throw Error("scatteredInterpolant: coordinate vectors must have equal length",
                            0, 0, "scatteredInterpolant", "", "numkit:scatteredInterpolant:shape");
            }
            keel::copy_n(col.data(), n, pts.dataMut<keel::f64>() + c * n);
        }
        vals = reshape2D(args[nNum - 1u], args[nNum - 1u].numel(), 1u, mr);
    }

    auto state = keel::make_arc_in<ObjectState>(mr, mr);
    state->className = keel::String::from("scatteredInterpolant", mr);
    state->props.put(keel::String("Points", mr), keel::move(pts));
    state->props.put(keel::String("Values", mr), keel::move(vals));
    state->props.put(keel::String("Method", mr), Value::fromString(method.as_ref(), mr));
    state->props.put(keel::String("ExtrapolationMethod", mr), Value::fromString(extrap.as_ref(), mr));
    return numkit::objects::create(keel::StringRef("scatteredInterpolant"), keel::move(state), false, mr);
}

inline Value mi_siEval(const Value &self, keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    const ObjectState *st = numkit::objects::stateConst(self);
    if (!st) {
        throw Error("scatteredInterpolant: invalid points/values state",
                    0, 0, "scatteredInterpolant", "", "numkit:scatteredInterpolant:badState");
    }
    const auto &props = st->props;
    const Value *pPtr = mi_findProp(props, keel::StringRef("Points"));
    const Value *vPtr = mi_findProp(props, keel::StringRef("Values"));
    const Value *mPtr = mi_findProp(props, keel::StringRef("Method"));
    if (!pPtr || !vPtr || pPtr->dims().cols() < 2u) {
        throw Error("scatteredInterpolant: invalid points/values state",
                    0, 0, "scatteredInterpolant", "", "numkit:scatteredInterpolant:badState");
    }

    Value xq, yq;
    if (args.size() == 1u && args[0].isCell() && args[0].numel() >= 2u) {
        xq = numkit::cells::at(args[0], 0u);
        yq = numkit::cells::at(args[0], 1u);
    } else if (args.size() == 1u) {
        const Value &P = args[0];
        if (P.dims().cols() < 2u) {
            throw Error("scatteredInterpolant: query matrix must have at least 2 columns",
                        0, 0, "scatteredInterpolant", "", "numkit:scatteredInterpolant:queryShape");
        }
        const keel::usize nq = P.dims().rows();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto pv = numkit::coerce::viewDouble(P, scratch);
        xq = Value::matrixUninit(nq, 1u, ValueType::DOUBLE, mr);
        yq = Value::matrixUninit(nq, 1u, ValueType::DOUBLE, mr);
        keel::copy_n(pv.data(), nq, xq.dataMut<keel::f64>());
        keel::copy_n(pv.data() + nq, nq, yq.dataMut<keel::f64>());
    } else if (args.size() >= 2u) {
        xq = args[0];
        yq = args[1];
    } else {
        throw Error("scatteredInterpolant: requires query coordinates",
                    0, 0, "scatteredInterpolant", "", "numkit:scatteredInterpolant:nargin");
    }

    const keel::usize np = pPtr->dims().rows();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = numkit::coerce::viewDouble(*pPtr, scratch);
    Value px = Value::matrixUninit(np, 1u, ValueType::DOUBLE, mr);
    Value py = Value::matrixUninit(np, 1u, ValueType::DOUBLE, mr);
    keel::copy_n(pv.data(), np, px.dataMut<keel::f64>());
    keel::copy_n(pv.data() + np, np, py.dataMut<keel::f64>());
    Value mVal = Value::fromString(mPtr ? mPtr->toString().as_ref() : "linear", mr);
    return numkit::math::griddata(px, py, *vPtr, xq, yq, keel::ArrayRef<Value>(&mVal, 1u), mr);
}

} // namespace numkit::math::detail
