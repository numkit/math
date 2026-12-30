#include <numkit/math.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/linalg/gallery.h>
#include <keel/math.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::math {

namespace {

Value wholeVec(keel::usize n, keel::Allocator *mr)
{
    Value v = Value::matrix(1u, n, ValueType::DOUBLE, mr);
    if (n == 0u) return v;
    keel::f64 *d = v.dataMut<keel::f64>();
    const keel::f64 step = 2.0 / keel::as<keel::f64>(n);
    keel::iota(d, d + n, 0.0);
    keel::for_each(d, n, [step](keel::f64 &x) { x *= step; });
    return v;
}

Value centeredVec(keel::usize n, keel::Allocator *mr)
{
    Value v = Value::matrix(1u, n, ValueType::DOUBLE, mr);
    if (n == 0u) return v;
    keel::f64 *d = v.dataMut<keel::f64>();
    const keel::f64 start = keel::as<keel::f64>(
        (n % 2u == 0u) ? -keel::as<keel::i64>(n) : -keel::as<keel::i64>(n) + 1);
    const keel::f64 dn = keel::as<keel::f64>(n);
    keel::iota(d, d + n, 0.0);
    keel::for_each(d, n, [start, dn](keel::f64 &x) { x = (start + 2.0 * x) / dn; });
    return v;
}

Value halfVec(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(1u, 0u, ValueType::DOUBLE, mr);
    const bool even = (n % 2u == 0u);
    const keel::usize m = even ? (n / 2u + 1u) : ((n + 1u) / 2u);
    const keel::f64 last = even ? 1.0 : (1.0 - 1.0 / keel::as<keel::f64>(n));
    Value v = Value::matrix(1u, m, ValueType::DOUBLE, mr);
    keel::f64 *d = v.dataMut<keel::f64>();
    if (m == 1u) {
        d[0] = 0.0;
        return v;
    }
    const keel::f64 step = last / keel::as<keel::f64>(m - 1u);
    keel::iota(d, d + m, 0.0);
    keel::for_each(d, m, [step](keel::f64 &x) { x *= step; });
    return v;
}

keel::MutMatRef<keel::f64> matView(Value &v, keel::usize r, keel::usize c) noexcept
{
    return keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(v.dataMut<keel::f64>(), r * c), r, c);
}

void writeSurfaceOuts(Surface3 &s, keel::MutArrayRef<Value> outs)
{
    if (outs.size() > 0u) outs[0] = keel::move(s.X);
    if (outs.size() > 1u) outs[1] = keel::move(s.Y);
    if (outs.size() > 2u) outs[2] = keel::move(s.Z);
}

} // namespace

Value peaks(keel::usize n, keel::Allocator *mr)
{
    if (n == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    Value Z = Value::matrixUninit(n, n, ValueType::DOUBLE, mr);
    keel::linalg::peaks_surface(matView(Z, n, n));
    return Z;
}

void peaks(const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::usize n = 49u;
    if (!nOpt.isUnset()) {
        const keel::f64 dn = nOpt.toScalar();
        if (dn < 0.0 || dn > 1.0e9 || keel::is_nan(dn)) {
            throw Error("peaks: n must be a non-negative integer",
                        0, 0, "peaks", "", "numkit:peaks:badN");
        }
        n = keel::as<keel::usize>(dn);
    }
    if (outs.size() <= 1u) {
        if (!outs.empty()) outs[0] = peaks(n, mr);
        return;
    }
    if (n == 0u) {
        keel::fill(outs, Value::matrix(0u, 0u, ValueType::DOUBLE, mr));
        return;
    }
    Value v = (n == 1u) ? Value::scalar(0.0, mr) : linspace(-3.0, 3.0, n, mr);
    auto [X, Y] = meshgrid(v, v, mr);
    outs[0] = keel::move(X);
    outs[1] = keel::move(Y);
    if (outs.size() >= 3u) outs[2] = peaks(n, mr);
}

Surface3 sphere(keel::usize n, keel::Allocator *mr)
{
    const keel::usize m = n + 1u;
    Value X = Value::matrixUninit(m, m, ValueType::DOUBLE, mr);
    Value Y = Value::matrixUninit(m, m, ValueType::DOUBLE, mr);
    Value Z = Value::matrixUninit(m, m, ValueType::DOUBLE, mr);
    keel::linalg::sphere_grid(n, matView(X, m, m), matView(Y, m, m), matView(Z, m, m));
    return {keel::move(X), keel::move(Y), keel::move(Z)};
}

void sphere(const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::usize n = 20u;
    if (!nOpt.isUnset()) {
        n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(nOpt, 1, "n", "sphere"), 1, "n", "sphere"));
    }
    auto s = sphere(n, mr);
    writeSurfaceOuts(s, outs);
}

Surface3 cylinder(const Value &r, keel::usize n, keel::Allocator *mr)
{
    const keel::usize rawLen = r.numel();
    if (rawLen == 0u) {
        Value empty = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return {empty, empty, empty};
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::f64 scalarPair[2] = {0.0, 0.0};
    keel::ArrayRef<keel::f64> rSpan;
    if (rawLen == 1u) {
        const keel::f64 r0 = coerce::viewDouble(r, scratch)[0];
        scalarPair[0] = r0;
        scalarPair[1] = r0;
        rSpan = keel::ArrayRef<keel::f64>(scalarPair, 2u);
    } else {
        rSpan = coerce::viewDouble(r, scratch);
    }
    const keel::usize rows = rSpan.size();
    const keel::usize cols = n + 1u;
    Value X = Value::matrixUninit(rows, cols, ValueType::DOUBLE, mr);
    Value Y = Value::matrixUninit(rows, cols, ValueType::DOUBLE, mr);
    Value Z = Value::matrixUninit(rows, cols, ValueType::DOUBLE, mr);
    keel::linalg::cylinder_grid(rSpan, n,
                                matView(X, rows, cols), matView(Y, rows, cols), matView(Z, rows, cols));
    return {keel::move(X), keel::move(Y), keel::move(Z)};
}

void cylinder(const Value &rOrN, const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::usize n = 20u;
    Value r;
    if (rOrN.isUnset()) {
        r = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
        r.dataMut<keel::f64>()[0] = 1.0;
        r.dataMut<keel::f64>()[1] = 1.0;
    } else {
        r = rOrN;
        if (!nOpt.isUnset()) {
            n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
                argcheck::expectedReal(nOpt, 2, "n", "cylinder"), 2, "n", "cylinder"));
        }
    }
    auto s = cylinder(r, n, mr);
    writeSurfaceOuts(s, outs);
}

Surface3 ellipsoid(keel::f64 xc, keel::f64 yc, keel::f64 zc,
                   keel::f64 xr, keel::f64 yr, keel::f64 zr,
                   keel::usize n, keel::Allocator *mr)
{
    const keel::usize m = n + 1u;
    Value X = Value::matrixUninit(m, m, ValueType::DOUBLE, mr);
    Value Y = Value::matrixUninit(m, m, ValueType::DOUBLE, mr);
    Value Z = Value::matrixUninit(m, m, ValueType::DOUBLE, mr);
    keel::linalg::ellipsoid_grid(xc, yc, zc, xr, yr, zr, n,
                                 matView(X, m, m), matView(Y, m, m), matView(Z, m, m));
    return {keel::move(X), keel::move(Y), keel::move(Z)};
}

void ellipsoid(const Value &xc, const Value &yc, const Value &zc,
               const Value &xr, const Value &yr, const Value &zr,
               const Value &nOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::usize n = 20u;
    if (!nOpt.isUnset()) {
        n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(nOpt, 7, "n", "ellipsoid"), 7, "n", "ellipsoid"));
    }
    auto s = ellipsoid(xc.toScalar(), yc.toScalar(), zc.toScalar(),
                       xr.toScalar(), yr.toScalar(), zr.toScalar(), n, mr);
    writeSurfaceOuts(s, outs);
}

Value freqspace(keel::usize n, bool whole, keel::Allocator *mr)
{
    return whole ? wholeVec(n, mr) : halfVec(n, mr);
}

keel::Tuple<Value, Value> freqspaceGrid(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    return {centeredVec(cols, mr), centeredVec(rows, mr)};
}

void freqspace(const Value &n, const Value &wholeOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::usize nRows = 0u, nCols = 0u;
    if (n.numel() == 1u) {
        nRows = nCols = argcheck::arrayDim(n, "freqspace");
    } else if (n.numel() == 2u) {
        if (!n.isNumeric() && !n.isLogical()) {
            throw Error("freqspace: N must be a numeric scalar or 2-element vector",
                        0, 0, "freqspace", "", "numkit:freqspace:invalidN");
        }
        argcheck::arrayDimReal(n, "freqspace");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto dv = coerce::viewDouble(n, scratch);
        nRows = argcheck::arrayDim(dv[0], "freqspace");
        nCols = argcheck::arrayDim(dv[1], "freqspace");
    } else {
        throw Error("freqspace: N must be a scalar or 2-element vector",
                    0, 0, "freqspace", "", "numkit:freqspace:invalidN");
    }
    bool whole = false;
    bool isMeshgrid = false;
    if (!wholeOpt.isUnset()) {
        if (!wholeOpt.isText()) {
            throw Error("freqspace: second argument must be 'whole' or 'meshgrid'",
                        0, 0, "freqspace", "", "numkit:freqspace:badOption");
        }
        keel::String s = wholeOpt.toString();
        s.to_ascii_lower_in_place();
        if (s == "whole") {
            whole = true;
        } else if (s == "meshgrid") {
            isMeshgrid = true;
        } else {
            throw Error(keel::format("freqspace: unknown option '{}'", wholeOpt.toString()),
                        0, 0, "freqspace", "", "numkit:freqspace:badOption");
        }
    }
    if (outs.size() > 1u) {
        if (whole) {
            throw Error("freqspace: 2-output 'whole' form is not supported",
                        0, 0, "freqspace", "", "numkit:freqspace:badWhole");
        }
        Value f1 = centeredVec(nCols, mr);
        Value f2 = centeredVec(nRows, mr);
        if (isMeshgrid) {
            auto [F1, F2] = meshgrid(f1, f2, mr);
            outs[0] = keel::move(F1);
            outs[1] = keel::move(F2);
            return;
        }
        outs[0] = keel::move(f1);
        outs[1] = keel::move(f2);
        return;
    }
    if (isMeshgrid) {
        throw Error("freqspace: 'meshgrid' requires 2 output arguments",
                    0, 0, "freqspace", "", "numkit:freqspace:nargout");
    }
    if (n.numel() == 2u) {
        throw Error("freqspace: 2-vec input requires 2 output args",
                    0, 0, "freqspace", "", "numkit:freqspace:nargout");
    }
    if (!outs.empty()) {
        outs[0] = whole ? wholeVec(nRows, mr) : halfVec(nRows, mr);
    }
}

} // namespace numkit::math
