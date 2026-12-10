// PRIVATE (src-level) internal helpers for modules/math geom domain.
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
#include <stem/geom.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::math::detail {

inline void mg_checkBoolScalar(const Value &v, keel::i32 argNum, keel::StringRef argName,
                               keel::StringRef fn)
{
    if (v.isLogical()) {
        if (!v.isScalar()) {
            throw Error(keel::format("{}: input {} ({}) must be a logical or 0/1 scalar", fn, argNum, argName),
                        0, 0, fn, "", keel::format("numkit:{}:{}NotScalar", fn, argName));
        }
        return;
    }
    argcheck::expectedFlag01(argcheck::expectedReal(v, argNum, argName, fn), argNum, argName, fn);
}

inline Value mg_iota1Based(keel::usize n, keel::Allocator *mr)
{
    Value out = Value::matrixUninit(n, 1u, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize i = 0u; i < n; ++i) dst[i] = keel::as<keel::f64>(i + 1u);
    return out;
}

inline void mg_extractXY(const Value &x, const Value &y, keel::StringRef fn, bool allowSingleMat,
                         keel::ArenaTemp &scratch, keel::ArrayRef<keel::f64> &xv,
                         keel::ArrayRef<keel::f64> &yv, keel::usize &nPts)
{
    if (allowSingleMat && y.isUnset()) {
        argcheck::requireNumericOrLogical(x, fn, "P", 1, argcheck::Attr::Real | argcheck::Attr::Matrix2D);
        if (x.dims().cols() != 2u) {
            throw Error(keel::format("{}: single matrix input must have 2 columns", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidPoints", fn));
        }
        nPts = x.dims().rows();
        const auto all = x.viewDouble(scratch);
        xv = all.slice(0u, nPts);
        yv = all.slice(nPts, nPts);
        return;
    }
    argcheck::requireNumericOrLogical(x, fn, "x", 1, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(y, fn, "y", 2, argcheck::Attr::Real);
    nPts = x.numel();
    if (y.numel() != nPts) {
        throw Error(keel::format("{}: x and y must have the same numel", fn),
                    0, 0, fn, "", keel::format("numkit:{}:shape", fn));
    }
    xv = x.viewDouble(scratch);
    yv = y.viewDouble(scratch);
}

inline bool mg_isCollinear2D(keel::ArrayRef<keel::f64> xv, keel::ArrayRef<keel::f64> yv,
                             keel::ArrayRef<keel::usize> hullIdx, keel::f64 area) noexcept
{
    if (xv.size() < 3u || hullIdx.size() < 4u || !(area > 0.0)) return true;
    keel::f64 minX = xv[0], maxX = xv[0];
    keel::f64 minY = yv[0], maxY = yv[0];
    for (keel::usize i = 1u; i < xv.size(); ++i) {
        if (xv[i] < minX) minX = xv[i];
        if (xv[i] > maxX) maxX = xv[i];
        if (yv[i] < minY) minY = yv[i];
        if (yv[i] > maxY) maxY = yv[i];
    }
    const keel::f64 dx = maxX - minX;
    const keel::f64 dy = maxY - minY;
    const keel::f64 diagSq = dx * dx + dy * dy;
    return !(diagSq > 0.0) || (area <= 1e-12 * diagSq);
}

inline void mg_extractDelaunayPoints(const Value &x, const Value &y, const Value &z,
                                     keel::ArenaTemp &scratch,
                                     keel::ArrayRef<keel::f64> &xv, keel::ArrayRef<keel::f64> &yv,
                                     keel::ArrayRef<keel::f64> &zv, keel::usize &nPts, bool &is3D)
{
    if (y.isUnset() && z.isUnset()) {
        argcheck::requireNumericOrLogical(x, "delaunay", "P", 1,
                                          argcheck::Attr::Real | argcheck::Attr::Matrix2D);
        const keel::usize cols = x.dims().cols();
        if (cols != 2u && cols != 3u) {
            throw Error("delaunay: single matrix input must have 2 or 3 columns",
                        0, 0, "delaunay", "", "numkit:delaunay:invalidPoints");
        }
        is3D = (cols == 3u);
        nPts = x.dims().rows();
        const auto all = x.viewDouble(scratch);
        xv = all.slice(0u, nPts);
        yv = all.slice(nPts, nPts);
        if (is3D) zv = all.slice(2u * nPts, nPts);
        return;
    }
    if (z.isUnset()) {
        is3D = false;
        mg_extractXY(x, y, "delaunay", false, scratch, xv, yv, nPts);
        return;
    }
    is3D = true;
    argcheck::requireNumericOrLogical(x, "delaunay", "x", 1, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(y, "delaunay", "y", 2, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(z, "delaunay", "z", 3, argcheck::Attr::Real);
    nPts = x.numel();
    if (y.numel() != nPts || z.numel() != nPts) {
        throw Error("delaunay: x, y, and z must have the same numel",
                    0, 0, "delaunay", "", "numkit:delaunay:shape");
    }
    xv = x.viewDouble(scratch);
    yv = y.viewDouble(scratch);
    zv = z.viewDouble(scratch);
}

inline void mg_resolveBoundaryArgs(const Value &x, const Value &y, const Value &s3, const Value &s4,
                                   keel::ArenaTemp &scratch,
                                   keel::ArrayRef<keel::f64> &xv, keel::ArrayRef<keel::f64> &yv,
                                   keel::ArrayRef<keel::f64> &zv, keel::usize &nPts,
                                   keel::f64 &shrink, bool &is3D)
{
    shrink = 0.5;
    is3D = false;
    const keel::usize cols = x.dims().cols();
    if (x.dims().ndim() <= 2 && (cols == 2u || cols == 3u) && x.dims().rows() > 1u &&
        (y.isUnset() || y.isScalar()) && s3.isUnset() && s4.isUnset()) {
        argcheck::requireNumericOrLogical(x, "boundary", "P", 1,
                                          argcheck::Attr::Real | argcheck::Attr::Matrix2D);
        nPts = x.dims().rows();
        const auto all = x.viewDouble(scratch);
        xv = all.slice(0u, nPts);
        yv = all.slice(nPts, nPts);
        if (cols == 3u) {
            zv = all.slice(2u * nPts, nPts);
            is3D = true;
        }
        if (!y.isUnset()) {
            shrink = argcheck::expectedReal(y, 2, "s", "boundary");
            argcheck::expectedBetween(shrink, 0.0, 1.0, 2, "s", "boundary");
        }
        return;
    }

    if (y.isUnset()) {
        throw Error("boundary: not enough input arguments", 0, 0, "boundary", "", "numkit:boundary:nargin");
    }

    if (!s3.isUnset() && (!s4.isUnset() || (s3.numel() == x.numel() && x.numel() > 1u))) {
        is3D = true;
        argcheck::requireNumericOrLogical(x, "boundary", "x", 1, argcheck::Attr::Real);
        argcheck::requireNumericOrLogical(y, "boundary", "y", 2, argcheck::Attr::Real);
        argcheck::requireNumericOrLogical(s3, "boundary", "z", 3, argcheck::Attr::Real);
        nPts = x.numel();
        if (y.numel() != nPts || s3.numel() != nPts) {
            throw Error("boundary: x, y, and z must have the same numel",
                        0, 0, "boundary", "", "numkit:boundary:shape");
        }
        xv = x.viewDouble(scratch);
        yv = y.viewDouble(scratch);
        zv = s3.viewDouble(scratch);
        if (!s4.isUnset()) {
            shrink = argcheck::expectedReal(s4, 4, "s", "boundary");
            argcheck::expectedBetween(shrink, 0.0, 1.0, 4, "s", "boundary");
        }
        return;
    }

    if (!s4.isUnset()) {
        throw Error("boundary: too many input arguments", 0, 0, "boundary", "", "numkit:boundary:nargin");
    }
    mg_extractXY(x, y, "boundary", false, scratch, xv, yv, nPts);
    if (!s3.isUnset()) {
        shrink = argcheck::expectedReal(s3, 3, "s", "boundary");
        argcheck::expectedBetween(shrink, 0.0, 1.0, 3, "s", "boundary");
    }
}

inline void mg_resolveDsearchnArgs(const Value &p, const Value &a1, const Value &a2,
                                   const Value &a3, const Value *&pqVal, const Value *&tVal,
                                   bool &hasOutVal, keel::f64 &outVal)
{
    argcheck::requireNumericOrLogical(p, "dsearchn", "P", 1, argcheck::Attr::Real | argcheck::Attr::Matrix2D);
    argcheck::requireNumericOrLogical(a1, "dsearchn", "a1", 2, argcheck::Attr::Real | argcheck::Attr::Matrix2D);
    pqVal = &a1;
    tVal = nullptr;
    hasOutVal = false;
    outVal = 0.0;
    if (a2.isUnset()) {
        if (a1.dims().cols() != p.dims().cols()) {
            throw Error("dsearchn: PQ must match P columns", 0, 0, "dsearchn", "", "numkit:dsearchn:dimMismatch");
        }
        return;
    }
    if (a1.dims().cols() != p.dims().cols()) {
        argcheck::requireNumericOrLogical(a2, "dsearchn", "PQ", 3, argcheck::Attr::Real | argcheck::Attr::Matrix2D);
        tVal = &a1;
        pqVal = &a2;
        if (!a3.isUnset()) {
            hasOutVal = true;
            outVal = argcheck::expectedReal(a3, 4, "outval", "dsearchn");
        }
    } else {
        if (!a3.isUnset()) {
            throw Error("dsearchn: too many input arguments", 0, 0, "dsearchn", "", "numkit:dsearchn:maxnargin");
        }
        hasOutVal = true;
        outVal = argcheck::expectedReal(a2, 3, "outval", "dsearchn");
    }
    if (pqVal->dims().cols() != p.dims().cols()) {
        throw Error("dsearchn: PQ must match P columns", 0, 0, "dsearchn", "", "numkit:dsearchn:dimMismatch");
    }
}

} // namespace numkit::math::detail
