// 2-D, 3-D, and N-D gridded interpolation (`interp2`, `interp3`, `interpn`) for numkit::math.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <stem/interp.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

#include "interp_internal.hpp"

namespace numkit::math {

namespace {

Value mathInterp2Core(const Value &V, keel::ArrayRef<keel::f64> xGrid, keel::ArrayRef<keel::f64> yGrid,
                      const Value &Xq, const Value &Yq, keel::StringRef method,
                      bool hasExtrapVal, keel::f64 extrapVal, bool outSingle, keel::Allocator *mr)
{
    if (V.isComplex()) {
        throw Error("interp2: complex inputs are not supported",
                    0, 0, "interp2", "", "numkit:interp2:complex");
    }
    if (V.dims().is3D() || V.dims().ndim() > 2) {
        throw Error("interp2: V must be a 2D matrix",
                    0, 0, "interp2", "", "numkit:interp2:rank");
    }

    const keel::usize R = V.dims().rows();
    const keel::usize C = V.dims().cols();
    if (xGrid.size() != C || yGrid.size() != R) {
        throw Error("interp2: grid lengths must match V dimensions",
                    0, 0, "interp2", "", "numkit:interp2:gridSize");
    }
    if (!stem::interp::is_strictly_increasing(xGrid) ||
        !stem::interp::is_strictly_increasing(yGrid)) {
        throw Error("interp2: X and Y must be strictly increasing",
                    0, 0, "interp2", "", "numkit:interp2:notMonotonic");
    }

    const stem::interp::Interp2Method m = detail::mp_parseInterp2Method(method);
    if (m == stem::interp::Interp2Method::Cubic) {
        if (R < 3u || C < 3u) {
            throw Error("interp2: 'cubic' requires at least 3 points in each dimension",
                        0, 0, "interp2", "", "numkit:interp2:cubicSize");
        }
        if (!stem::interp::is_uniform_grid(xGrid) || !stem::interp::is_uniform_grid(yGrid)) {
            throw Error("interp2: 'cubic' requires a uniformly-spaced grid",
                        0, 0, "interp2", "", "numkit:interp2:cubicNonUniform");
        }
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> Vv = coerce::viewDouble(V, scratch);
    const auto &xd = Xq.dims();
    const auto &yd = Yq.dims();
    const bool sameShape = (xd.rows() == yd.rows() && xd.cols() == yd.cols());

    if (sameShape || Xq.isScalar() || Yq.isScalar()) {
        const Value &shapeRef = (Xq.numel() >= Yq.numel()) ? Xq : Yq;
        const keel::usize nq = shapeRef.numel();
        keel::Array<keel::f64> xqFill(scratch.allocator()), yqFill(scratch.allocator());
        auto getQueryRef = [&](const Value &Q, keel::Array<keel::f64> &fillBuf) -> keel::ArrayRef<keel::f64> {
            if (Q.isScalar() && nq > 1u) {
                fillBuf.assign(nq, Q.toScalar());
                return fillBuf.as_ref();
            }
            return coerce::viewDouble(Q, scratch);
        };
        const keel::ArrayRef<keel::f64> xqRef = getQueryRef(Xq, xqFill);
        const keel::ArrayRef<keel::f64> yqRef = getQueryRef(Yq, yqFill);
        Value out = Value::matrix(shapeRef.dims().rows(), shapeRef.dims().cols(), ValueType::DOUBLE, mr);
        const keel::MutArrayRef<keel::f64> outRef(out.dataMut<keel::f64>(), nq);
        keel::discard(stem::interp::interp2_pointwise(
            keel::MatRef<keel::f64>(Vv, R, C), xGrid, yGrid,
            xqRef, yqRef, m, outRef, scratch.allocator()));
        if (hasExtrapVal) {
            detail::mi_applyInterp2Extrap(xGrid, yGrid, xqRef, yqRef, false, extrapVal, outRef);
        }
        return numkit::coerce::narrowDoubleToSingleIf(out, outSingle, mr);
    }

    const bool xqIsVec = xd.isVector() || Xq.isScalar();
    const bool yqIsVec = yd.isVector() || Yq.isScalar();
    const bool xqRow = (xd.rows() == 1u), xqCol = (xd.cols() == 1u);
    const bool yqRow = (yd.rows() == 1u), yqCol = (yd.cols() == 1u);
    if (xqIsVec && yqIsVec && ((xqRow && yqCol) || (xqCol && yqRow))) {
        const keel::usize nx = Xq.numel();
        const keel::usize ny = Yq.numel();
        const keel::ArrayRef<keel::f64> xqRef = coerce::viewDouble(Xq, scratch);
        const keel::ArrayRef<keel::f64> yqRef = coerce::viewDouble(Yq, scratch);
        Value out = Value::matrix(ny, nx, ValueType::DOUBLE, mr);
        const keel::MutArrayRef<keel::f64> outRef(out.dataMut<keel::f64>(), nx * ny);
        keel::discard(stem::interp::interp2_grid(
            keel::MatRef<keel::f64>(Vv, R, C), xGrid, yGrid,
            xqRef, yqRef, m, keel::MutMatRef<keel::f64>(outRef, ny, nx),
            scratch.allocator()));
        if (hasExtrapVal) {
            detail::mi_applyInterp2Extrap(xGrid, yGrid, xqRef, yqRef, true, extrapVal, outRef);
        }
        return numkit::coerce::narrowDoubleToSingleIf(out, outSingle, mr);
    }

    throw Error("interp2: Xq and Yq must have the same size",
                0, 0, "interp2", "", "numkit:interp2:queryShape");
}

Value evalInterp3Core(
    const Value &V, keel::ArrayRef<keel::f64> xGrid, keel::ArrayRef<keel::f64> yGrid,
    keel::ArrayRef<keel::f64> zGrid, const Dims &outDims,
    keel::ArrayRef<keel::f64> xqRef, keel::ArrayRef<keel::f64> yqRef,
    keel::ArrayRef<keel::f64> zqRef, keel::StringRef method,
    bool hasExtrapVal, keel::f64 extrapVal, bool outSingle,
    keel::ArenaTemp &scratch, keel::Allocator *mr)
{
    if (V.isComplex()) {
        throw Error("interp3: complex inputs are not supported",
                    0, 0, "interp3", "", "numkit:interp3:complex");
    }
    if (!V.dims().is3D()) {
        throw Error("interp3: V must be a 3D array",
                    0, 0, "interp3", "", "numkit:interp3:rank");
    }
    const keel::usize R = V.dims().rows();
    const keel::usize C = V.dims().cols();
    const keel::usize P = V.dims().pages();
    if (xGrid.size() != C || yGrid.size() != R || zGrid.size() != P) {
        throw Error("interp3: grid lengths must equal V dimensions",
                    0, 0, "interp3", "", "numkit:interp3:gridSize");
    }
    if (!stem::interp::is_strictly_increasing(xGrid) ||
        !stem::interp::is_strictly_increasing(yGrid) ||
        !stem::interp::is_strictly_increasing(zGrid)) {
        throw Error("interp3: grids must be strictly increasing",
                    0, 0, "interp3", "", "numkit:interp3:notMonotonic");
    }

    const stem::interp::InterpNMethod m = detail::mp_parseInterpNMethod(method, "interp3");
    if (m == stem::interp::InterpNMethod::Cubic) {
        if (R < 3u || C < 3u || P < 3u) {
            throw Error("interp3: 'cubic' requires at least 3 points in each dimension",
                        0, 0, "interp3", "", "numkit:interp3:cubicSize");
        }
        if (!stem::interp::is_uniform_grid(xGrid) || !stem::interp::is_uniform_grid(yGrid) ||
            !stem::interp::is_uniform_grid(zGrid)) {
            throw Error("interp3: 'cubic' requires a uniformly-spaced grid",
                        0, 0, "interp3", "", "numkit:interp3:cubicNonUniform");
        }
    }

    const keel::usize nq = outDims.numel();
    if (nq == 0u) {
        return Value::forDims(outDims, outSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    }

    const keel::usize vShape[3] = {R, C, P};
    const keel::ArrayRef<keel::f64> grids[3] = {yGrid, xGrid, zGrid};
    const keel::ArrayRef<keel::f64> queries[3] = {yqRef, xqRef, zqRef};
    Value out = Value::forDimsUninit(outDims, ValueType::DOUBLE, mr);
    const keel::Error err = stem::interp::interpn_pointwise(
        coerce::viewDouble(V, scratch),
        keel::ArrayRef<keel::usize>(vShape, 3u),
        keel::ArrayRef<keel::ArrayRef<keel::f64>>(grids, 3u),
        keel::ArrayRef<keel::ArrayRef<keel::f64>>(queries, 3u),
        m, hasExtrapVal, extrapVal,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nq),
        scratch.allocator());
    if (!err.is_ok()) {
        throw Error("interp3: invalid grids or query dimensions",
                    0, 0, "interp3", "", "numkit:interp3:failed");
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, outSingle, mr);
}

} // namespace

Value interp2(const Value &a0, const Value &a1, const Value &a2, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(3u + opts.size(), 3u, 7u, "interp2");
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (opts.empty() || opts[0].isText()) {
        const keel::String method = opts.empty() ? keel::String::from("linear") : opts[0].toString();
        bool hasExtrap = false;
        keel::f64 extrapVal = keel::kNaN;
        if (opts.size() == 2u) {
            hasExtrap = true;
            extrapVal = argcheck::expectedReal(opts[1], 5, "extrapval", "interp2");
        } else if (opts.size() > 2u) {
            throw Error("interp2: too many input arguments", 0, 0, "interp2", "", "numkit:interp2:nargin");
        }
        if (a0.dims().is3D() || a0.dims().ndim() > 2) {
            throw Error("interp2: V must be a 2D matrix", 0, 0, "interp2", "", "numkit:interp2:rank");
        }
        const keel::usize R = a0.dims().rows();
        const keel::usize C = a0.dims().cols();
        keel::Array<keel::f64> xGrid(C, scratch.allocator()), yGrid(R, scratch.allocator());
        stem::interp::fill_index_grid_1based(xGrid.as_mut_ref());
        stem::interp::fill_index_grid_1based(yGrid.as_mut_ref());
        const bool outSingle = detail::mi_isSingleValue(a0) || detail::mi_isSingleValue(a1) ||
                               detail::mi_isSingleValue(a2);
        return mathInterp2Core(a0, xGrid.as_ref(), yGrid.as_ref(), a1, a2,
                               method.as_ref(), hasExtrap, extrapVal, outSingle, mr);
    }

    if (opts.size() >= 2u && opts.size() <= 4u && (opts.size() == 2u || opts[2].isText())) {
        const keel::String method = (opts.size() >= 3u) ? opts[2].toString() : keel::String::from("linear");
        bool hasExtrap = false;
        keel::f64 extrapVal = keel::kNaN;
        if (opts.size() == 4u) {
            hasExtrap = true;
            extrapVal = argcheck::expectedReal(opts[3], 7, "extrapval", "interp2");
        }
        keel::Array<keel::f64> xGrid(scratch.allocator()), yGrid(scratch.allocator());
        detail::mp_readGridAxis(a0, xGrid, "X");
        detail::mp_readGridAxis(a1, yGrid, "Y");
        const bool outSingle = detail::mi_isSingleValue(a0) || detail::mi_isSingleValue(a1) ||
                               detail::mi_isSingleValue(a2) || detail::mi_isSingleValue(opts[0]) ||
                               detail::mi_isSingleValue(opts[1]);
        return mathInterp2Core(a2, xGrid.as_ref(), yGrid.as_ref(), opts[0], opts[1],
                               method.as_ref(), hasExtrap, extrapVal, outSingle, mr);
    }

    throw Error("interp2: invalid argument count or types",
                0, 0, "interp2", "", "numkit:interp2:nargin");
}

Value interp3(const Value &a0, const Value &a1, const Value &a2, const Value &a3,
              keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::usize nargin = 1u;
    if (!opts.empty()) nargin = 4u + opts.size();
    else if (!a3.isUnset()) nargin = 4u;
    else if (!a2.isUnset()) nargin = 3u;
    else if (!a1.isUnset()) nargin = 2u;
    argcheck::checkNargin(nargin, 1u, 9u, "interp3");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();

    if (nargin <= 3u) {
        if (!a0.dims().is3D()) {
            throw Error("interp3: V must be a 3D array", 0, 0, "interp3", "", "numkit:interp3:rank");
        }
        keel::i32 kRefine = 1;
        keel::String method = keel::String::from("linear");
        if (nargin == 2u) {
            if (a1.isText()) {
                method = a1.toString();
            } else {
                const keel::f64 kv = argcheck::expectedReal(a1, 2, "k", "interp3");
                argcheck::expectedNonNegative(kv, 2, "k", "interp3");
                kRefine = argcheck::expectedInteger(kv, 2, "k", "interp3");
            }
        } else if (nargin == 3u) {
            const keel::f64 kv = argcheck::expectedReal(a1, 2, "k", "interp3");
            argcheck::expectedNonNegative(kv, 2, "k", "interp3");
            kRefine = argcheck::expectedInteger(kv, 2, "k", "interp3");
            if (!a2.isText()) {
                throw Error("interp3: method must be text", 0, 0, "interp3", "", "numkit:interp3:badMethod");
            }
            method = a2.toString();
        }
        const bool outSingle = detail::mi_isSingleValue(a0);
        const keel::usize R = a0.dims().rows();
        const keel::usize C = a0.dims().cols();
        const keel::usize P = a0.dims().pages();
        keel::Array<keel::f64> xGrid(sa), yGrid(sa), zGrid(sa);
        keel::Array<keel::Array<keel::f64>> queryStorage(sa);
        keel::ArrayRef<keel::f64> xqRef, yqRef, zqRef;
        Dims outDims;
        detail::mi_buildRefinedAxes3D(R, C, P, kRefine, xGrid, yGrid, zGrid,
                                      outDims, queryStorage, xqRef, yqRef, zqRef, sa);
        return evalInterp3Core(a0, xGrid.as_ref(), yGrid.as_ref(), zGrid.as_ref(),
                               outDims, xqRef, yqRef, zqRef, method.as_ref(),
                               false, keel::kNaN, outSingle, scratch, mr);
    }

    if (opts.empty() || opts[0].isText()) {
        if (opts.size() > 2u) {
            throw Error("interp3: invalid argument count", 0, 0, "interp3", "", "numkit:interp3:nargin");
        }
        const keel::String method = opts.empty() ? keel::String::from("linear") : opts[0].toString();
        bool hasExtrap = false;
        keel::f64 extrapVal = keel::kNaN;
        if (opts.size() == 2u) {
            hasExtrap = true;
            extrapVal = argcheck::expectedReal(opts[1], 6, "extrapval", "interp3");
        }
        if (!a0.dims().is3D()) {
            throw Error("interp3: V must be a 3D array", 0, 0, "interp3", "", "numkit:interp3:rank");
        }
        const keel::usize R = a0.dims().rows();
        const keel::usize C = a0.dims().cols();
        const keel::usize P = a0.dims().pages();
        keel::Array<keel::f64> xGrid(C, sa), yGrid(R, sa), zGrid(P, sa);
        stem::interp::fill_index_grid_1based(xGrid.as_mut_ref());
        stem::interp::fill_index_grid_1based(yGrid.as_mut_ref());
        stem::interp::fill_index_grid_1based(zGrid.as_mut_ref());
        keel::Array<keel::Array<keel::f64>> queryStorage(sa);
        keel::ArrayRef<keel::f64> xqRef, yqRef, zqRef;
        Dims outDims;
        detail::mi_expandInterp3Queries(a1, a2, a3, outDims, queryStorage, xqRef, yqRef, zqRef, scratch);
        const bool outSingle = detail::mi_isSingleValue(a0) || detail::mi_isSingleValue(a1) ||
                               detail::mi_isSingleValue(a2) || detail::mi_isSingleValue(a3);
        return evalInterp3Core(a0, xGrid.as_ref(), yGrid.as_ref(), zGrid.as_ref(),
                               outDims, xqRef, yqRef, zqRef, method.as_ref(),
                               hasExtrap, extrapVal, outSingle, scratch, mr);
    }

    if (opts.size() >= 3u && opts.size() <= 5u && (opts.size() == 3u || opts[3].isText())) {
        const keel::String method = (opts.size() >= 4u) ? opts[3].toString() : keel::String::from("linear");
        bool hasExtrap = false;
        keel::f64 extrapVal = keel::kNaN;
        if (opts.size() == 5u) {
            hasExtrap = true;
            extrapVal = argcheck::expectedReal(opts[4], 9, "extrapval", "interp3");
        }
        keel::Array<keel::f64> xGrid(sa), yGrid(sa), zGrid(sa);
        detail::mp_readGridAxis(a0, xGrid, "X");
        detail::mp_readGridAxis(a1, yGrid, "Y");
        detail::mp_readGridAxis(a2, zGrid, "Z");
        keel::Array<keel::Array<keel::f64>> queryStorage(sa);
        keel::ArrayRef<keel::f64> xqRef, yqRef, zqRef;
        Dims outDims;
        detail::mi_expandInterp3Queries(opts[0], opts[1], opts[2], outDims, queryStorage,
                                        xqRef, yqRef, zqRef, scratch);
        const bool outSingle = detail::mi_isSingleValue(a0) || detail::mi_isSingleValue(a1) ||
                               detail::mi_isSingleValue(a2) || detail::mi_isSingleValue(a3) ||
                               detail::mi_isSingleValue(opts[0]) || detail::mi_isSingleValue(opts[1]) ||
                               detail::mi_isSingleValue(opts[2]);
        return evalInterp3Core(a3, xGrid.as_ref(), yGrid.as_ref(), zGrid.as_ref(),
                               outDims, xqRef, yqRef, zqRef, method.as_ref(),
                               hasExtrap, extrapVal, outSingle, scratch, mr);
    }

    throw Error("interp3: invalid argument count or types",
                0, 0, "interp3", "", "numkit:interp3:nargin");
}

Value interpn(const Value &a0, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    const keel::Array<Value> all = detail::mp_collectArgs1(a0, opts, sa);
    const keel::ArrayRef<Value> args = all.as_ref();

    bool anyMultiDim = false;
    keel::usize L = 0u;
    keel::i32 maxNd = 2;
    detail::mp_interpnAnalyzeArgs(args, anyMultiDim, L, maxNd);
    if (args.size() > L + 2u) {
        throw Error("interpn: invalid trailing arguments", 0, 0, "interpn", "", "numkit:interpn:nargin");
    }

    if (!anyMultiDim && L >= 3u) {
        return interp1(args[0], args[1], args.slice(2u), mr);
    }

    keel::i32 N = 0;
    bool hasGrids = false;
    if (L >= 5u && (L % 2u == 1u) && args[(L - 1u) / 2u].dims().ndim() >= 2 &&
        L == keel::as<keel::usize>(2 * maxNd + 1)) {
        N = maxNd;
        hasGrids = true;
    } else if (L == keel::as<keel::usize>(maxNd + 1)) {
        N = maxNd;
        hasGrids = false;
    } else if (L >= 5u && (L % 2u == 1u)) {
        N = keel::as<keel::i32>((L - 1u) / 2u);
        hasGrids = true;
    } else {
        N = keel::as<keel::i32>(L - 1u);
        hasGrids = false;
    }

    if (N < 2 || (L != keel::as<keel::usize>(N + 1) && L != keel::as<keel::usize>(2 * N + 1))) {
        throw Error("interpn: invalid number of arguments for N-D interpolation",
                    0, 0, "interpn", "", "numkit:interpn:nargin");
    }

    const Value &V = hasGrids ? args[keel::as<keel::usize>(N)] : args[0];
    const keel::usize qStart = hasGrids ? keel::as<keel::usize>(N + 1) : 1u;

    keel::String method = keel::String::from("linear");
    if (L < args.size() && args[L].isText()) {
        method = args[L].toString();
    }
    const stem::interp::InterpNMethod m = detail::mp_parseInterpNMethod(method.as_ref(), "interpn");

    bool hasExtrap = false;
    keel::f64 extrapVal = keel::kNaN;
    if (L + 1u < args.size()) {
        hasExtrap = true;
        extrapVal = argcheck::expectedReal(args[L + 1u], keel::as<keel::i32>(L + 2u), "extrapval", "interpn");
    }

    const keel::ArrayRef<Value> gridArgs = hasGrids
        ? keel::ArrayRef<Value>(args.data(), keel::as<keel::usize>(N))
        : keel::ArrayRef<Value>{};
    const keel::ArrayRef<Value> queryArgs(args.data() + qStart, keel::as<keel::usize>(N));

    keel::Array<keel::usize> vShape(sa), outShape(sa);
    keel::Array<keel::Array<keel::f64>> gridStorage(sa), queryStorage(sa);
    keel::Array<keel::ArrayRef<keel::f64>> gridRefs(sa), xqRefs(sa);
    detail::mp_interpnBuildGridsAndQueries(
        V, gridArgs, queryArgs, vShape, gridStorage, queryStorage, gridRefs, xqRefs, outShape, scratch);

    const bool outSingle = keel::any_of(args.slice(0u, L), [](const Value &v) {
        return detail::mi_isSingleValue(v);
    });
    const Dims outDims = detail::mi_dimsFromShape(outShape.as_ref());
    if (outDims.numel() == 0u) {
        return Value::forDims(outDims, outSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    }

    Value out = Value::forDimsUninit(outDims, ValueType::DOUBLE, mr);
    const keel::Error err = stem::interp::interpn_pointwise(
        coerce::viewDouble(V, scratch), vShape.as_ref(), gridRefs.as_ref(), xqRefs.as_ref(),
        m, hasExtrap, extrapVal,
        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel()), sa);
    if (!err.is_ok()) {
        throw Error("interpn: invalid grid points or method constraints",
                    0, 0, "interpn", "", "numkit:interpn:failed");
    }
    return numkit::coerce::narrowDoubleToSingleIf(out, outSingle, mr);
}

} // namespace numkit::math
