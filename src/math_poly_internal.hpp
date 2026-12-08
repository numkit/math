// PRIVATE (src-level) internal declarations and helpers for modules/math poly & interp.
// Never part of the public <numkit/math.hpp> API.
#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/sys/coercions.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <stem/geom.h>
#include <stem/interp.h>
#include <stem/poly.h>

namespace numkit::math::detail {

inline keel::ArrayRef<keel::f64> mp_readRealPoly(const Value &p, keel::StringRef fn,
                                                 keel::StringRef argName, keel::i32 argNum,
                                                 keel::ArenaTemp &scratch)
{
    argcheck::ArgVoice voice;
    voice.notReal = "complex";
    argcheck::require(p, fn, argName, argNum,
                      argcheck::kRealNumeric | argcheck::ClsLog | argcheck::ClsChr,
                      argcheck::Attr::Real, voice);
    if (!p.dims().isVector() && !p.isScalar() && !p.isEmpty()) {
        throw Error(keel::format("{}: argument must be a vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    }
    return p.viewDouble(scratch);
}

inline keel::ArrayRef<keel::c64> mp_readVecComplex(const Value &v, keel::StringRef fn,
                                                   keel::StringRef argName, keel::i32 argNum,
                                                   keel::ArenaTemp &scratch)
{
    argcheck::require(v, fn, argName, argNum, argcheck::kNumericLogicalChar,
                      argcheck::Attr::None, {});
    if (!v.dims().isVector() && !v.isScalar() && !v.isEmpty()) {
        throw Error(keel::format("{}: argument must be a vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    }
    return v.viewComplex(scratch);
}

inline Value mp_packComplexOrRealCol(keel::ArrayRef<keel::c64> v, keel::f64 relTol,
                                     bool forceComplex, bool wantSingle, keel::Allocator *mr)
{
    const keel::usize n = v.size();
    if (!forceComplex && !stem::poly::has_significant_imag(v, relTol)) {
        Value out = Value::matrixUninit(n, 1u, ValueType::DOUBLE, mr);
        if (n > 0u) keel::vmath::real(v.data(), out.doubleDataMut(), n);
        return sys::narrowDoubleToSingleIf(out, wantSingle, mr);
    }
    Value out = Value::fromCol(v, mr);
    if (wantSingle) out.setSingleComplex(true);
    return out;
}

inline Value mp_packDirectTerm(keel::ArrayRef<keel::f64> k, keel::Allocator *mr)
{
    if (k.empty() || (k.size() == 1u && k[0] == 0.0))
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    return Value::fromRow(k, mr);
}

inline Value mp_makeComplexOrRealRow(keel::ArrayRef<keel::c64> vec, bool isCx, keel::Allocator *mr)
{
    if (isCx) return Value::fromRow(vec, mr);
    Value out = Value::matrixUninit(1u, vec.size(), ValueType::DOUBLE, mr);
    if (!vec.empty()) keel::vmath::real(vec.data(), out.doubleDataMut(), vec.size());
    return out;
}

inline Value mp_polyOfMatrix(const Value &a, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "poly", "A", 1);
    if (a.dims().ndim() != 2) {
        throw Error("poly: input must be a 2D matrix",
                    0, 0, "poly", "", "numkit:poly:notMatrix");
    }
    const keel::usize m = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(1));
    if (m != n) {
        throw Error("poly: matrix must be square (use poly(roots) for vector input)",
                    0, 0, "poly", "", "numkit:poly:notSquare");
    }
    const bool wantSingle = (a.type() == ValueType::SINGLE);
    if (n == 0u) {
        Value out = Value::matrix(1u, 1u, ValueType::DOUBLE, mr);
        out.doubleDataMut()[0] = 1.0;
        return sys::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::c64> evals(n, sa);

    if (!a.isComplex()) {
        const keel::ArrayRef<keel::f64> src = a.viewDouble(scratch);
        keel::Array<keel::f64> t(n * n, sa);
        keel::copy_n(src.data(), n * n, t.data());
        if (!keel::linalg::lapack::schur_real(
                keel::linalg::EigJob::NoVec, n, t.data(), n,
                static_cast<keel::f64 *>(nullptr), n, evals.data(), sa)) {
            throw Error("poly: eigenvalue computation failed to converge",
                        0, 0, "poly", "", "numkit:poly:notConverged");
        }
        Value out = Value::matrixUninit(1u, n + 1u, ValueType::DOUBLE, mr);
        (void)stem::poly::from_roots_into(evals.as_ref(), {out.doubleDataMut(), n + 1u}, sa);
        return sys::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    const keel::ArrayRef<keel::c64> src = a.viewComplex(scratch);
    keel::Array<keel::c64> t(n * n, sa);
    keel::copy_n(src.data(), n * n, t.data());
    if (!keel::linalg::lapack::schur_complex(
            keel::linalg::EigJob::NoVec, n, t.data(), n,
            static_cast<keel::c64 *>(nullptr), n, evals.data(), sa)) {
        throw Error("poly: eigenvalue computation failed to converge",
                    0, 0, "poly", "", "numkit:poly:notConverged");
    }
    Value out = Value::matrixUninit(1u, n + 1u, ValueType::COMPLEX, mr);
    (void)stem::poly::from_roots_into(evals.as_ref(), {out.complexDataMut(), n + 1u});
    if (wantSingle) out.setSingleComplex(true);
    return sys::narrowComplexIfReal(out, mr);
}

inline stem::poly::LatticeMode mp_parseLatticeMode(const Value &arg)
{
    keel::String mode = arg.toString();
    mode.to_ascii_lower_in_place();
    if (mode == "fir") return stem::poly::LatticeMode::Fir;
    if (mode == "iir") return stem::poly::LatticeMode::Iir;
    if (mode == "allpole") return stem::poly::LatticeMode::Allpole;
    if (mode == "allpass") return stem::poly::LatticeMode::Allpass;
    if (mode == "min") return stem::poly::LatticeMode::Min;
    if (mode == "max") return stem::poly::LatticeMode::Max;
    throw Error(keel::format("latc2tf: unknown option '{}'", arg.toString()),
                0, 0, "latc2tf", "", "numkit:latc2tf:badOption");
}

inline Value mp_allocInterpResult(const Value &xq, keel::usize nq, ValueType vt,
                                  bool outSingleComplex, keel::Allocator *mr)
{
    Value out;
    if (!xq.dims().is3D() && xq.dims().ndim() <= 2 && (xq.dims().isVector() || xq.isScalar())) {
        const bool isRow = (xq.dims().rows() == 1u);
        out = isRow ? Value::matrixUninit(1u, nq, vt, mr)
                    : Value::matrixUninit(nq, 1u, vt, mr);
    } else {
        out = createForDimsUninit(xq.dims(), vt, mr);
    }
    if (vt == ValueType::COMPLEX && outSingleComplex)
        out.setSingleComplex(true);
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
        throw Error(keel::format("interp2: '{}' method not yet supported (linear / nearest / cubic / spline available)", m),
                    0, 0, "interp2", "", "numkit:interp2:unsupportedMethod");
    }
    throw Error(keel::format("interp2: unknown method '{}'", m),
                0, 0, "interp2", "", "numkit:interp2:badMethod");
}

inline stem::interp::Interp3Method mp_parseInterp3Method(keel::StringRef m)
{
    if (m.empty() || m.equals_ignore_ascii_case("linear")) return stem::interp::Interp3Method::Linear;
    if (m.equals_ignore_ascii_case("nearest")) return stem::interp::Interp3Method::Nearest;
    if (m.equals_ignore_ascii_case("cubic") || m.equals_ignore_ascii_case("spline") ||
        m.equals_ignore_ascii_case("pchip") || m.equals_ignore_ascii_case("makima")) {
        throw Error(keel::format("interp3: '{}' method not yet supported (linear / nearest available)", m),
                    0, 0, "interp3", "", "numkit:interp3:unsupportedMethod");
    }
    throw Error(keel::format("interp3: unknown method '{}'", m),
                0, 0, "interp3", "", "numkit:interp3:badMethod");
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
    const keel::ArrayRef<keel::f64> gv = g.viewDouble(scratch);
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
            const keel::ArrayRef<keel::f64> gdv = Gd.viewDouble(scratch);
            if (Gd.numel() == sd) {
                gridRefs[d] = gdv;
            } else {
                keel::Array<keel::f64> gdVec(sd, sa);
                (void)stem::interp::extract_strided_grid_axis(gdv, vStrides[d], gdVec.as_mut_ref());
                gridStorage.push_back(keel::move(gdVec));
                gridRefs[d] = gridStorage.back().as_ref();
            }
        }
    }

    const Value &xq0 = queriesIn[0];
    outShape.resize(keel::as<keel::usize>(xq0.dims().ndim()));
    for (keel::i32 k = 0; k < xq0.dims().ndim(); ++k)
        outShape[keel::as<keel::usize>(k)] = keel::as<keel::usize>(xq0.dims().dim(k));

    xqRefs.resize(nDim);
    for (keel::usize d = 0u; d < nDim; ++d)
        xqRefs[d] = queriesIn[d].viewDouble(scratch);
}

} // namespace numkit::math::detail
