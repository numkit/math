// src/reduce_grids.cpp
//
// Grid generators: linspace, logspace, meshgrid, ndgrid.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tuple.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>

namespace numkit::math {
namespace {

void collectNdgridAxesStep(keel::usize k, keel::usize D, const Value &x0, keel::ArrayRef<Value> more,
                           keel::ArenaTemp &scratch, keel::Array<keel::ArrayRef<keel::f64>> &axes,
                           keel::Array<keel::usize> &shape)
{
    if (k >= D) return;
    const Value &xk = more.empty() ? x0 : ((k == 0u) ? x0 : more[k - 1u]);
    const keel::ArrayRef<keel::f64> xv = xk.viewDouble(scratch);
    axes.push_back(xv);
    shape.push_back(xv.size());
    collectNdgridAxesStep(k + 1u, D, x0, more, scratch, axes, shape);
}

void allocNdgridOutsStep(keel::usize m, keel::usize outCount, keel::ArrayRef<keel::usize> shape,
                         keel::MutArrayRef<Value> outs, keel::Array<keel::f64 *> &outPtrs,
                         keel::Allocator *mr)
{
    if (m >= outCount) return;
    outs[m] = Value::matrixNDUninit(shape.data(), keel::as<keel::i32>(shape.size()), ValueType::DOUBLE, mr);
    outPtrs.push_back(outs[m].doubleDataMut());
    allocNdgridOutsStep(m + 1u, outCount, shape, outs, outPtrs, mr);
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
    auto r = Value::matrixUninit(1u, n, ValueType::DOUBLE, mr);
    keel::vmath::logspace_f64(a, b, n, r.doubleDataMut());
    return r;
}

Value linspace(const Value &d1, const Value &d2, const Value &n, keel::Allocator *mr)
{
    const keel::f64 a = d1.toScalar();
    const keel::f64 b = d2.toScalar();
    const keel::usize count = !n.isUnset()
        ? argcheck::floorLength(n, 3u, "n", "linspace") : 100u;
    return linspace(a, b, count, mr);
}

Value logspace(const Value &d1, const Value &d2, const Value &n, keel::Allocator *mr)
{
    const keel::f64 a = d1.toScalar();
    const keel::f64 b = d2.toScalar();
    const keel::usize count = !n.isUnset()
        ? argcheck::floorLength(n, 3u, "n", "logspace") : 50u;
    return logspace(a, b, count, mr);
}

keel::Tuple<Value, Value> meshgrid(const Value &x, keel::Allocator *mr)
{
    return meshgrid(x, x, mr);
}

keel::Tuple<Value, Value> meshgrid(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel();
    auto X = Value::matrixUninit(ny, nx, ValueType::DOUBLE, mr);
    auto Y = Value::matrixUninit(ny, nx, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::vmath::meshgrid_2d_f64(
        x.viewDouble(scratch), y.viewDouble(scratch), X.doubleDataMut(), Y.doubleDataMut());
    return keel::make_tuple(keel::move(X), keel::move(Y));
}

keel::Tuple<Value, Value, Value>
meshgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel(), nz = z.numel();
    auto X = Value::matrix3dUninit(ny, nx, nz, ValueType::DOUBLE, mr);
    auto Y = Value::matrix3dUninit(ny, nx, nz, ValueType::DOUBLE, mr);
    auto Z = Value::matrix3dUninit(ny, nx, nz, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::vmath::meshgrid_3d_f64(
        x.viewDouble(scratch), y.viewDouble(scratch), z.viewDouble(scratch),
        X.doubleDataMut(), Y.doubleDataMut(), Z.doubleDataMut());
    return keel::make_tuple(keel::move(X), keel::move(Y), keel::move(Z));
}

keel::Tuple<Value, Value> ndgrid(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel();
    auto X = Value::matrixUninit(nx, ny, ValueType::DOUBLE, mr);
    auto Y = Value::matrixUninit(nx, ny, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::vmath::ndgrid_2d_f64(
        x.viewDouble(scratch), y.viewDouble(scratch), X.doubleDataMut(), Y.doubleDataMut());
    return keel::make_tuple(keel::move(X), keel::move(Y));
}

keel::Tuple<Value, Value, Value>
ndgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel(), nz = z.numel();
    auto X = Value::matrix3dUninit(nx, ny, nz, ValueType::DOUBLE, mr);
    auto Y = Value::matrix3dUninit(nx, ny, nz, ValueType::DOUBLE, mr);
    auto Z = Value::matrix3dUninit(nx, ny, nz, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::vmath::ndgrid_3d_f64(
        x.viewDouble(scratch), y.viewDouble(scratch), z.viewDouble(scratch),
        X.doubleDataMut(), Y.doubleDataMut(), Z.doubleDataMut());
    return keel::make_tuple(keel::move(X), keel::move(Y), keel::move(Z));
}

void meshgrid(const Value &x, const Value &y, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (y.isUnset()) {
        argcheck::checkNargout(outs.size(), 2u, "meshgrid");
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
    keel::Array<keel::ArrayRef<keel::f64>> axes(scratch.allocator());
    keel::Array<keel::usize> shape(scratch.allocator());
    axes.reserve(D);
    shape.reserve(D);
    collectNdgridAxesStep(0u, D, x0, more, scratch, axes, shape);

    keel::Array<keel::f64 *> outPtrs(scratch.allocator());
    outPtrs.reserve(outCount);
    allocNdgridOutsStep(0u, outCount, shape, outs, outPtrs, mr);
    keel::vmath::ndgrid_nd_f64(axes, outPtrs);
}

} // namespace numkit::math
