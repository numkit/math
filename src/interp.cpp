// 1-D, 2-D, 3-D, N-D, scattered, and piecewise-polynomial interpolation for numkit::math.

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
#if defined(NUMKIT_WITH_THREADS)
#include <keel/thread_pool.h>
#endif
#include <keel/vmath.h>
#include <stem/geom.h>
#include <stem/interp.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

#include "math_poly_internal.hpp"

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
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> xqv = xq.viewDouble(scratch);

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

    const bool outSingle = (x.type() == ValueType::SINGLE || y.type() == ValueType::SINGLE ||
                            xq.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE ||
                            y.type() == ValueType::COMPLEX_SINGLE || xq.type() == ValueType::COMPLEX_SINGLE);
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
            xv, keel::MatRef<keel::c64>(y.viewComplex(scratch), n, yc), xqv, opts,
            keel::MutMatRef<keel::c64>({out.complexDataMut(), nq * yc}, nq, yc),
            scratch.allocator());
        if (!err.is_ok()) {
            throw Error("interp1: sample points X must be finite and strictly increasing",
                        0, 0, "interp1", "", "numkit:interp1:invalidGrid");
        }
        return numkit::narrowDoubleToSingleIf(out, outSingle, mr);
    }

    if (outSingle) {
        Value out = makeOut(ValueType::SINGLE);
        if (y.type() == ValueType::SINGLE) {
            err = stem::interp::interp1_cols_f32(
                xv, keel::MatRef<keel::f32>({y.singleData(), n * yc}, n, yc), xqv, opts,
                keel::MutMatRef<keel::f32>({out.singleDataMut(), nq * yc}, nq, yc),
                scratch.allocator());
        } else {
            const keel::ArrayRef<keel::f64> yv = y.viewDouble(scratch);
            keel::Array<keel::f64> o64(nq * yc, scratch.allocator());
            err = stem::interp::interp1_cols(
                xv, keel::MatRef<keel::f64>(yv, n, yc), xqv, opts,
                keel::MutMatRef<keel::f64>(o64.as_mut_ref(), nq, yc),
                scratch.allocator());
            if (err.is_ok()) keel::vmath::convert<keel::f64, keel::f32>(o64.data(), out.singleDataMut(), nq * yc);
        }
        if (!err.is_ok()) {
            throw Error("interp1: sample points X must be finite and strictly increasing",
                        0, 0, "interp1", "", "numkit:interp1:invalidGrid");
        }
        return out;
    }

    const keel::ArrayRef<keel::f64> yv = y.viewDouble(scratch);
    Value out = makeOut(ValueType::DOUBLE);
    err = stem::interp::interp1_cols(
        xv, keel::MatRef<keel::f64>(yv, n, yc), xqv, opts,
        keel::MutMatRef<keel::f64>({out.doubleDataMut(), nq * yc}, nq, yc),
        scratch.allocator());
    if (!err.is_ok()) {
        throw Error("interp1: sample points X must be finite and strictly increasing",
                    0, 0, "interp1", "", "numkit:interp1:invalidGrid");
    }
    return out;
}

Value mathInterp2Core(const Value &V, const keel::f64 *xGrid, keel::usize xN,
                      const keel::f64 *yGrid, keel::usize yN, const Value &Xq,
                      const Value &Yq, keel::StringRef method, keel::Allocator *mr)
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
    if (xN != C || yN != R) {
        throw Error("interp2: grid lengths must match V dimensions",
                    0, 0, "interp2", "", "numkit:interp2:gridSize");
    }
    if (!stem::interp::is_strictly_increasing({xGrid, C})) {
        throw Error("interp2: X must be strictly increasing",
                    0, 0, "interp2", "", "numkit:interp2:notMonotonic");
    }
    if (!stem::interp::is_strictly_increasing({yGrid, R})) {
        throw Error("interp2: Y must be strictly increasing",
                    0, 0, "interp2", "", "numkit:interp2:notMonotonic");
    }

    const stem::interp::Interp2Method m = detail::mp_parseInterp2Method(method);
    if (m == stem::interp::Interp2Method::Cubic) {
        if (R < 3u || C < 3u) {
            throw Error("interp2: 'cubic' requires at least 3 points in each dimension",
                        0, 0, "interp2", "", "numkit:interp2:cubicSize");
        }
        if (!stem::interp::is_uniform_grid({xGrid, C}) || !stem::interp::is_uniform_grid({yGrid, R})) {
            throw Error("interp2: 'cubic' requires a uniformly-spaced grid",
                        0, 0, "interp2", "", "numkit:interp2:cubicNonUniform");
        }
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> Vv = V.viewDouble(scratch);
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
            return Q.viewDouble(scratch);
        };
        Value out = Value::matrix(shapeRef.dims().rows(), shapeRef.dims().cols(), ValueType::DOUBLE, mr);
        (void)stem::interp::interp2_pointwise(
            keel::MatRef<keel::f64>(Vv, R, C), {xGrid, C}, {yGrid, R},
            getQueryRef(Xq, xqFill), getQueryRef(Yq, yqFill), m,
            {out.doubleDataMut(), nq}, scratch.allocator());
        return out;
    }

    const bool xqIsVec = xd.isVector() || Xq.isScalar();
    const bool yqIsVec = yd.isVector() || Yq.isScalar();
    const bool xqRow = (xd.rows() == 1u), xqCol = (xd.cols() == 1u);
    const bool yqRow = (yd.rows() == 1u), yqCol = (yd.cols() == 1u);
    if (xqIsVec && yqIsVec && ((xqRow && yqCol) || (xqCol && yqRow))) {
        const keel::usize nx = Xq.numel();
        const keel::usize ny = Yq.numel();
        Value out = Value::matrix(ny, nx, ValueType::DOUBLE, mr);
        (void)stem::interp::interp2_grid(
            keel::MatRef<keel::f64>(Vv, R, C), {xGrid, C}, {yGrid, R},
            Xq.viewDouble(scratch), Yq.viewDouble(scratch), m,
            keel::MutMatRef<keel::f64>({out.doubleDataMut(), nx * ny}, ny, nx),
            scratch.allocator());
        return out;
    }

    throw Error("interp2: Xq and Yq must have the same size",
                0, 0, "interp2", "", "numkit:interp2:queryShape");
}

Value mathInterp3Core(const Value &V, const keel::f64 *xGrid, keel::usize xN,
                      const keel::f64 *yGrid, keel::usize yN, const keel::f64 *zGrid,
                      keel::usize zN, const Value &Xq, const Value &Yq,
                      const Value &Zq, keel::StringRef method, keel::Allocator *mr)
{
    if (V.isComplex()) {
        throw Error("interp3: complex inputs are not supported",
                    0, 0, "interp3", "", "numkit:interp3:complex");
    }
    if (!V.dims().is3D()) {
        throw Error("interp3: V must be a 3D array",
                    0, 0, "interp3", "", "numkit:interp3:rank");
    }
    if (Xq.numel() != Yq.numel() || Xq.numel() != Zq.numel()) {
        throw Error("interp3: Xq, Yq, Zq must have the same numel",
                    0, 0, "interp3", "", "numkit:interp3:queryShape");
    }

    const keel::usize R = V.dims().rows();
    const keel::usize C = V.dims().cols();
    const keel::usize P = V.dims().pages();
    if (xN != C || yN != R || zN != P) {
        throw Error("interp3: grid lengths must equal V's dim sizes",
                    0, 0, "interp3", "", "numkit:interp3:gridSize");
    }
    if (!stem::interp::is_strictly_increasing({xGrid, C}) ||
        !stem::interp::is_strictly_increasing({yGrid, R}) ||
        !stem::interp::is_strictly_increasing({zGrid, P})) {
        throw Error("interp3: grids must be strictly increasing",
                    0, 0, "interp3", "", "numkit:interp3:notMonotonic");
    }

    const stem::interp::Interp3Method m = detail::mp_parseInterp3Method(method);
    const keel::usize nq = Xq.numel();
    if (nq == 0u) return createLike(Xq, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *vPtr = V.viewDouble(scratch).data();
    const keel::ArrayRef<keel::f64> xqRef = Xq.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> yqRef = Yq.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> zqRef = Zq.viewDouble(scratch);

    Value out = createLikeUninit(Xq, ValueType::DOUBLE, mr);
    keel::f64 *outData = out.doubleDataMut();
    const keel::VolRef<keel::f64> volRef({vPtr, R * C * P}, R, C, P);
    const keel::ArrayRef<keel::f64> xgRef(xGrid, C);
    const keel::ArrayRef<keel::f64> ygRef(yGrid, R);
    const keel::ArrayRef<keel::f64> zgRef(zGrid, P);

    auto runRange = [=](keel::usize beg, keel::usize end) {
        const keel::usize len = end - beg;
        (void)stem::interp::interp3_pointwise(
            volRef, xgRef, ygRef, zgRef,
            keel::ArrayRef<keel::f64>(xqRef.data() + beg, len),
            keel::ArrayRef<keel::f64>(yqRef.data() + beg, len),
            keel::ArrayRef<keel::f64>(zqRef.data() + beg, len),
            m, keel::MutArrayRef<keel::f64>(outData + beg, len));
    };
#if defined(NUMKIT_WITH_THREADS)
    keel::parallel_for(nq, keel::usize{8192u}, runRange, numkit::kElementwiseMaxWorkers);
#else
    runRange(keel::usize{0u}, nq);
#endif
    return out;
}

Value mathInterpShapePpOrEval(const Value &x, const Value &y, const Value &xq,
                              stem::interp::Interp1Method method, keel::StringRef fn,
                              keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (n != y.numel()) {
        throw Error(keel::format("{}: x and y must have same length", fn),
                    0, 0, fn, "", keel::format("numkit:{}:lengthMismatch", fn));
    }
    if (n < 2u) {
        throw Error(keel::format("{}: need at least 2 data points", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tooFewPoints", fn));
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);

    if (xq.isUnset()) {
        const keel::ArrayRef<keel::f64> yv = y.viewDouble(scratch);
        const keel::usize nm1 = n - 1u;
        Value coefs = Value::matrixUninit(nm1, 4u, ValueType::DOUBLE, mr);
        const keel::MutMatRef<keel::f64> coefsView(
            keel::MutArrayRef<keel::f64>(coefs.doubleDataMut(), nm1 * 4u), nm1, 4u);
        keel::Error err = keel::Error::ok();
        if (method == stem::interp::Interp1Method::Spline)
            err = stem::interp::spline_pp_coefs(xv, yv, coefsView, scratch.allocator());
        else if (method == stem::interp::Interp1Method::Pchip)
            err = stem::interp::pchip_pp_coefs(xv, yv, coefsView, scratch.allocator());
        else
            err = stem::interp::makima_pp_coefs(xv, yv, coefsView, scratch.allocator());
        if (!err.is_ok()) {
            throw Error(keel::format("{}: x must be finite and strictly increasing", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidGrid", fn));
        }
        return mkpp(x, coefs, Value(), mr);
    }

    const keel::usize nq = xq.numel();
    const keel::ArrayRef<keel::f64> xqv = xq.viewDouble(scratch);
    const stem::interp::Interp1Options opts{method, stem::interp::ExtrapMode::Default, 0.0};
    Value out = detail::mp_allocInterpResult(xq, nq, ValueType::DOUBLE, mr);
    const keel::Error err = stem::interp::interp1(
        xv, y.viewDouble(scratch), xqv, opts,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), nq), scratch.allocator());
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
    stem::interp::fill_index_grid_1based(keel::MutArrayRef<keel::f64>(xGrid.doubleDataMut(), n));
    return mathInterp1Core(xGrid, v, xq, method.as_ref(), mode, fill, mr);
}

Value interp2(const Value &a0, const Value &a1, const Value &a2, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(3u + opts.size(), 3u, 6u, "interp2");
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (opts.empty() || (opts.size() == 1u && opts[0].isText())) {
        const keel::String method = opts.empty() ? keel::String::from("linear") : opts[0].toString();
        if (a0.dims().is3D() || a0.dims().ndim() > 2) {
            throw Error("interp2: V must be a 2D matrix", 0, 0, "interp2", "", "numkit:interp2:rank");
        }
        const keel::usize R = a0.dims().rows();
        const keel::usize C = a0.dims().cols();
        keel::Array<keel::f64> xGrid(C, scratch.allocator()), yGrid(R, scratch.allocator());
        stem::interp::fill_index_grid_1based(xGrid.as_mut_ref());
        stem::interp::fill_index_grid_1based(yGrid.as_mut_ref());
        return mathInterp2Core(a0, xGrid.data(), xGrid.size(), yGrid.data(), yGrid.size(),
                               a1, a2, method.as_ref(), mr);
    }

    if (opts.size() == 2u || (opts.size() == 3u && opts[2].isText())) {
        const keel::String method = (opts.size() == 3u) ? opts[2].toString() : keel::String::from("linear");
        keel::Array<keel::f64> xGrid(scratch.allocator()), yGrid(scratch.allocator());
        detail::mp_readGridAxis(a0, xGrid, "X");
        detail::mp_readGridAxis(a1, yGrid, "Y");
        return mathInterp2Core(a2, xGrid.data(), xGrid.size(), yGrid.data(), yGrid.size(),
                               opts[0], opts[1], method.as_ref(), mr);
    }

    throw Error("interp2: invalid argument count or types",
                0, 0, "interp2", "", "numkit:interp2:nargin");
}

Value interp3(const Value &a0, const Value &a1, const Value &a2, const Value &a3,
              keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(4u + opts.size(), 4u, 8u, "interp3");
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (opts.empty() || (opts.size() == 1u && opts[0].isText())) {
        const keel::String method = opts.empty() ? keel::String::from("linear") : opts[0].toString();
        if (!a0.dims().is3D()) {
            throw Error("interp3: V must be a 3D array", 0, 0, "interp3", "", "numkit:interp3:rank");
        }
        const keel::usize R = a0.dims().rows();
        const keel::usize C = a0.dims().cols();
        const keel::usize P = a0.dims().pages();
        keel::Array<keel::f64> xGrid(C, scratch.allocator()),
            yGrid(R, scratch.allocator()), zGrid(P, scratch.allocator());
        stem::interp::fill_index_grid_1based(xGrid.as_mut_ref());
        stem::interp::fill_index_grid_1based(yGrid.as_mut_ref());
        stem::interp::fill_index_grid_1based(zGrid.as_mut_ref());
        return mathInterp3Core(a0, xGrid.data(), xGrid.size(), yGrid.data(), yGrid.size(),
                               zGrid.data(), zGrid.size(), a1, a2, a3, method.as_ref(), mr);
    }

    if (opts.size() == 3u || (opts.size() == 4u && opts[3].isText())) {
        const keel::String method = (opts.size() == 4u) ? opts[3].toString() : keel::String::from("linear");
        keel::Array<keel::f64> xGrid(scratch.allocator()),
            yGrid(scratch.allocator()), zGrid(scratch.allocator());
        detail::mp_readGridAxis(a0, xGrid, "X");
        detail::mp_readGridAxis(a1, yGrid, "Y");
        detail::mp_readGridAxis(a2, zGrid, "Z");
        return mathInterp3Core(a3, xGrid.data(), xGrid.size(), yGrid.data(), yGrid.size(),
                               zGrid.data(), zGrid.size(), opts[0], opts[1], opts[2],
                               method.as_ref(), mr);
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

    if (!anyMultiDim && L >= 3u) {
        return interp1(args[0], args[1], args.slice(2u), mr);
    }
    if (maxNd == 2 && (L == 3u || L == 5u)) {
        return interp2(args[0], args[1], args[2], args.slice(3u), mr);
    }
    if (maxNd == 3 && (L == 4u || L == 7u)) {
        return interp3(args[0], args[1], args[2], args[3], args.slice(4u), mr);
    }

    const keel::i32 N = (maxNd >= 4) ? maxNd
                        : ((L >= 5u && (L % 2u == 1u)) ? keel::as<keel::i32>((L - 1u) / 2u)
                                                       : keel::as<keel::i32>(L - 1u));
    if (N < 4 || (L != keel::as<keel::usize>(N + 1) && L != keel::as<keel::usize>(2 * N + 1))) {
        throw Error("interpn: invalid number of arguments for N-D interpolation",
                    0, 0, "interpn", "", "numkit:interpn:nargin");
    }

    const bool hasGrids = (L == keel::as<keel::usize>(2 * N + 1));
    const Value &V = hasGrids ? args[keel::as<keel::usize>(N)] : args[0];
    const keel::usize qStart = hasGrids ? keel::as<keel::usize>(N + 1) : 1u;

    keel::String method = keel::String::from("linear");
    if (L < args.size() && args[L].isText()) {
        method = args[L].toString();
        method.to_ascii_lower_in_place();
    }

    stem::interp::InterpNMethod m = stem::interp::InterpNMethod::Linear;
    if (method == "nearest") m = stem::interp::InterpNMethod::Nearest;
    else if (method != "linear") {
        throw Error(keel::format("interpn: unsupported method '{}' for 4+-D inputs", method),
                    0, 0, "interpn", "", "numkit:interpn:badMethod");
    }

    const keel::ArrayRef<Value> gridArgs = hasGrids
        ? keel::ArrayRef<Value>(args.data(), keel::as<keel::usize>(N))
        : keel::ArrayRef<Value>{};
    const keel::ArrayRef<Value> queryArgs(args.data() + qStart, keel::as<keel::usize>(N));

    keel::Array<keel::usize> vShape(sa), outShape(sa);
    keel::Array<keel::Array<keel::f64>> gridStorage(sa);
    keel::Array<keel::ArrayRef<keel::f64>> gridRefs(sa), xqRefs(sa);
    detail::mp_interpnBuildGridsAndQueries(
        V, gridArgs, queryArgs, vShape, gridStorage, gridRefs, xqRefs, outShape, scratch);

    Value out = Value::matrixND(outShape.data(), queryArgs[0].dims().ndim(), ValueType::DOUBLE, mr);
    (void)stem::interp::interpn_pointwise(
        V.viewDouble(scratch), vShape.as_ref(), gridRefs.as_ref(), xqRefs.as_ref(), m,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), out.numel()), sa);
    return out;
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
