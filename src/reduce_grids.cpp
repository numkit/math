// src/reduce_grids.cpp
//
// Grid generators: linspace, logspace, meshgrid, ndgrid.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tuple.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value.hpp>

namespace numkit::math {
namespace {

bool isSingleGridScalar(const Value &v) noexcept
{
    return v.type() == ValueType::SINGLE || v.type() == ValueType::COMPLEX_SINGLE;
}

keel::f64 logspaceAdjustPiEndpoint(keel::f64 b, bool allowSinglePi) noexcept
{
    if (b == keel::kPi || (allowSinglePi && b == keel::as<keel::f64>(keel::kPiF)))
        return keel::log10(b);
    return b;
}

Value linspaceComplex64(keel::c64 a, keel::c64 b, keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(1u, 0u, ValueType::COMPLEX, mr);
    auto r = Value::matrixUninit(1u, n, ValueType::COMPLEX, mr);
    keel::c64 *dst = r.complexDataMut();
    if (n == 1u) {
        dst[0] = b;
        return r;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> idx(n, scratch.allocator());
    keel::iota(idx.as_mut_ref(), keel::usize{0});
    const keel::c64 span = b - a;
    const keel::f64 denom = keel::as<keel::f64>(n - 1u);
    keel::for_each(idx.as_ref(), [&](keel::usize i) {
        dst[i] = (i + 1u == n) ? b : (a + span * (keel::as<keel::f64>(i) / denom));
    });
    return r;
}

Value logspaceComplex64(keel::c64 a, keel::c64 b, keel::usize n, bool allowSinglePi, keel::Allocator *mr)
{
    if (b.imag() == 0.0)
        b = keel::c64(logspaceAdjustPiEndpoint(b.real(), allowSinglePi), 0.0);
    Value exps = linspaceComplex64(a, b, n, mr);
    if (n == 0u) return exps;
    auto r = Value::matrixUninit(1u, n, ValueType::COMPLEX, mr);
    const keel::c64 *ep = exps.complexData();
    keel::c64 *dst = r.complexDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> idx(n, scratch.allocator());
    keel::iota(idx.as_mut_ref(), keel::usize{0});
    const keel::f64 ln10 = keel::log(10.0);
    keel::for_each(idx.as_ref(), [&](keel::usize i) {
        const keel::f64 mag = keel::pow(10.0, ep[i].real());
        const keel::f64 ang = ep[i].imag() * ln10;
        dst[i] = keel::c64(mag * keel::cos(ang), mag * keel::sin(ang));
    });
    return r;
}

void collectNdgridShapeStep(keel::usize k, keel::usize D, const Value &x0, keel::ArrayRef<Value> more,
                            keel::Array<keel::usize> &shape)
{
    if (k >= D) return;
    const Value &xk = more.empty() ? x0 : ((k == 0u) ? x0 : more[k - 1u]);
    shape.push_back(xk.numel());
    collectNdgridShapeStep(k + 1u, D, x0, more, shape);
}

void buildNdgridOutsStep(keel::usize m, keel::usize D, keel::usize outCount,
                         const Value &x0, keel::ArrayRef<Value> more,
                         keel::ArrayRef<keel::usize> shape,
                         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (m >= outCount) return;
    const Value &xm = more.empty() ? x0 : ((m == 0u) ? x0 : more[m - 1u]);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> axisDims(D, keel::usize{1}, scratch.allocator());
    keel::Array<keel::usize> tiles(D, keel::usize{1}, scratch.allocator());
    keel::Array<keel::usize> dIdx(D, scratch.allocator());
    keel::iota(dIdx.as_mut_ref(), keel::usize{0});
    keel::for_each(dIdx.as_ref(), [&](keel::usize d) { tiles[d] = shape[d]; });
    axisDims[m] = shape[m];
    tiles[m] = 1u;
    Value shaped = xm.reshapeDims(Dims(axisDims.data(), keel::as<keel::i32>(D)), scratch.allocator());
    outs[m] = numkit::repmatND(shaped, tiles.as_ref(), mr);
    buildNdgridOutsStep(m + 1u, D, outCount, x0, more, shape, outs, mr);
}

} // namespace

Value linspace(keel::f64 a, keel::f64 b, keel::usize n, keel::Allocator *mr)
{
    auto r = Value::matrixUninit(1u, n, ValueType::DOUBLE, mr);
    keel::vmath::linspace_f64(a, b, n, r.doubleDataMut());
    return r;
}

Value logspace(keel::f64 a, keel::f64 b, keel::usize n, keel::Allocator *mr)
{
    const keel::f64 bAdj = logspaceAdjustPiEndpoint(b, false);
    auto r = Value::matrixUninit(1u, n, ValueType::DOUBLE, mr);
    keel::vmath::logspace_f64(a, bAdj, n, r.doubleDataMut());
    return r;
}

Value linspace(const Value &d1, const Value &d2, const Value &n, keel::Allocator *mr)
{
    argcheck::require(d1, "linspace", "x1", 1u, argcheck::kNumericLogicalChar);
    argcheck::require(d2, "linspace", "x2", 2u, argcheck::kNumericLogicalChar);
    if (d1.numel() != 1u || d2.numel() != 1u)
        throw Error("linspace: endpoints must be scalars",
                    0, 0, "linspace", "", "numkit:linspace:notScalar");
    const bool wantSingle = isSingleGridScalar(d1) || isSingleGridScalar(d2);
    const keel::usize count = !n.isUnset()
        ? argcheck::floorLength(n, 3u, "n", "linspace") : 100u;
    if (d1.isComplex() || d2.isComplex()) {
        return numkit::narrowDoubleToSingleIf(
            linspaceComplex64(d1.toComplex(), d2.toComplex(), count, mr),
            wantSingle, mr);
    }
    return numkit::narrowDoubleToSingleIf(
        linspace(d1.toScalar(), d2.toScalar(), count, mr),
        wantSingle, mr);
}

Value logspace(const Value &d1, const Value &d2, const Value &n, keel::Allocator *mr)
{
    argcheck::require(d1, "logspace", "a", 1u, argcheck::kNumericLogicalChar);
    argcheck::require(d2, "logspace", "b", 2u, argcheck::kNumericLogicalChar);
    if (d1.numel() != 1u || d2.numel() != 1u)
        throw Error("logspace: endpoints must be scalars",
                    0, 0, "logspace", "", "numkit:logspace:notScalar");
    const bool wantSingle = isSingleGridScalar(d1) || isSingleGridScalar(d2);
    const keel::usize count = !n.isUnset()
        ? argcheck::floorLength(n, 3u, "n", "logspace") : 50u;
    if (d1.isComplex() || d2.isComplex()) {
        return numkit::narrowDoubleToSingleIf(
            logspaceComplex64(d1.toComplex(), d2.toComplex(), count, wantSingle, mr),
            wantSingle, mr);
    }
    const keel::f64 bAdj = logspaceAdjustPiEndpoint(d2.toScalar(), wantSingle);
    auto r = Value::matrixUninit(1u, count, ValueType::DOUBLE, mr);
    keel::vmath::logspace_f64(d1.toScalar(), bAdj, count, r.doubleDataMut());
    return numkit::narrowDoubleToSingleIf(r, wantSingle, mr);
}

keel::Tuple<Value, Value> meshgrid(const Value &x, keel::Allocator *mr)
{
    return meshgrid(x, x, mr);
}

keel::Tuple<Value, Value> meshgrid(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel();
    if (nx == 0u || ny == 0u) {
        return keel::make_tuple(
            Value::matrix(0u, 0u, x.type(), mr),
            Value::matrix(0u, 0u, y.type(), mr));
    }
    Value xRow = x.reshapeDims(Dims(1u, nx), mr);
    Value yCol = y.reshapeDims(Dims(ny, 1u), mr);
    const keel::usize xTiles[2] = {ny, 1u};
    const keel::usize yTiles[2] = {1u, nx};
    return keel::make_tuple(
        numkit::repmatND(xRow, keel::ArrayRef<keel::usize>(xTiles, 2u), mr),
        numkit::repmatND(yCol, keel::ArrayRef<keel::usize>(yTiles, 2u), mr));
}

keel::Tuple<Value, Value, Value>
meshgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel(), nz = z.numel();
    if (nx == 0u || ny == 0u || nz == 0u) {
        return keel::make_tuple(
            Value::matrix3d(0u, 0u, 0u, x.type(), mr),
            Value::matrix3d(0u, 0u, 0u, y.type(), mr),
            Value::matrix3d(0u, 0u, 0u, z.type(), mr));
    }
    Value xv = x.reshapeDims(Dims(1u, nx, 1u), mr);
    Value yv = y.reshapeDims(Dims(ny, 1u, 1u), mr);
    Value zv = z.reshapeDims(Dims(1u, 1u, nz), mr);
    const keel::usize xTiles[3] = {ny, 1u, nz};
    const keel::usize yTiles[3] = {1u, nx, nz};
    const keel::usize zTiles[3] = {ny, nx, 1u};
    return keel::make_tuple(
        numkit::repmatND(xv, keel::ArrayRef<keel::usize>(xTiles, 3u), mr),
        numkit::repmatND(yv, keel::ArrayRef<keel::usize>(yTiles, 3u), mr),
        numkit::repmatND(zv, keel::ArrayRef<keel::usize>(zTiles, 3u), mr));
}

keel::Tuple<Value, Value> ndgrid(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel();
    Value xCol = x.reshapeDims(Dims(nx, 1u), mr);
    Value yRow = y.reshapeDims(Dims(1u, ny), mr);
    const keel::usize xTiles[2] = {1u, ny};
    const keel::usize yTiles[2] = {nx, 1u};
    return keel::make_tuple(
        numkit::repmatND(xCol, keel::ArrayRef<keel::usize>(xTiles, 2u), mr),
        numkit::repmatND(yRow, keel::ArrayRef<keel::usize>(yTiles, 2u), mr));
}

keel::Tuple<Value, Value, Value>
ndgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel(), nz = z.numel();
    Value xv = x.reshapeDims(Dims(nx, 1u, 1u), mr);
    Value yv = y.reshapeDims(Dims(1u, ny, 1u), mr);
    Value zv = z.reshapeDims(Dims(1u, 1u, nz), mr);
    const keel::usize xTiles[3] = {1u, ny, nz};
    const keel::usize yTiles[3] = {nx, 1u, nz};
    const keel::usize zTiles[3] = {nx, ny, 1u};
    return keel::make_tuple(
        numkit::repmatND(xv, keel::ArrayRef<keel::usize>(xTiles, 3u), mr),
        numkit::repmatND(yv, keel::ArrayRef<keel::usize>(yTiles, 3u), mr),
        numkit::repmatND(zv, keel::ArrayRef<keel::usize>(zTiles, 3u), mr));
}

void meshgrid(const Value &x, const Value &y, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (y.isUnset()) {
        argcheck::checkNargout(outs.size(), 3u, "meshgrid");
        if (outs.size() == 3u) {
            auto [X, Y, Z] = meshgrid(x, x, x, mr);
            outs[0] = keel::move(X);
            outs[1] = keel::move(Y);
            outs[2] = keel::move(Z);
            return;
        }
        auto [X, Y] = meshgrid(x, x, mr);
        if (outs.size() > 0u) outs[0] = keel::move(X);
        if (outs.size() > 1u) outs[1] = keel::move(Y);
        return;
    }
    if (z.isUnset()) {
        argcheck::checkNargout(outs.size(), 2u, "meshgrid");
        auto [X, Y] = meshgrid(x, y, mr);
        if (outs.size() > 0u) outs[0] = keel::move(X);
        if (outs.size() > 1u) outs[1] = keel::move(Y);
        return;
    }
    argcheck::checkNargout(outs.size(), 3u, "meshgrid");
    auto [X, Y, Z] = meshgrid(x, y, z, mr);
    if (outs.size() > 0u) outs[0] = keel::move(X);
    if (outs.size() > 1u) outs[1] = keel::move(Y);
    if (outs.size() > 2u) outs[2] = keel::move(Z);
}

void ndgrid(const Value &x0, keel::ArrayRef<Value> more, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (more.empty()) {
        if (outs.size() <= 1u) {
            if (!outs.empty())
                outs[0] = x0.reshapeDims(Dims(x0.numel(), 1u), mr);
            return;
        }
        if (outs.size() == 2u) {
            auto [X, Y] = ndgrid(x0, x0, mr);
            outs[0] = keel::move(X);
            outs[1] = keel::move(Y);
            return;
        }
        if (outs.size() == 3u) {
            auto [X, Y, Z] = ndgrid(x0, x0, x0, mr);
            outs[0] = keel::move(X);
            outs[1] = keel::move(Y);
            outs[2] = keel::move(Z);
            return;
        }
    } else {
        argcheck::checkNargout(outs.size(), 1u + more.size(), "ndgrid");
        if (more.size() == 1u) {
            auto [X, Y] = ndgrid(x0, more[0], mr);
            if (outs.size() > 0u) outs[0] = keel::move(X);
            if (outs.size() > 1u) outs[1] = keel::move(Y);
            return;
        }
        if (more.size() == 2u) {
            auto [X, Y, Z] = ndgrid(x0, more[0], more[1], mr);
            if (outs.size() > 0u) outs[0] = keel::move(X);
            if (outs.size() > 1u) outs[1] = keel::move(Y);
            if (outs.size() > 2u) outs[2] = keel::move(Z);
            return;
        }
    }

    const keel::usize D = more.empty() ? outs.size() : (1u + more.size());
    const keel::usize outCount = keel::min(outs.size(), D);
    if (D == 0u || outCount == 0u) return;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> shape(scratch.allocator());
    shape.reserve(D);
    collectNdgridShapeStep(0u, D, x0, more, shape);
    buildNdgridOutsStep(0u, D, outCount, x0, more, shape.as_ref(), outs, mr);
}

} // namespace numkit::math
