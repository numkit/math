// modules/math/src/gradient.cpp
//
// Finite-difference calculus: gradient and del2.

#include <numkit/math.hpp>
#include "math_quad_geom_internal.hpp"
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::math {
namespace {

Value evalGradAxis2D(const Value &fs, const Value *hVal, keel::i32 argNum, keel::usize inner,
                     keel::usize axisLen, keel::usize outer, keel::ArenaTemp &scratch,
                     keel::Allocator *mr)
{
    const Dims &d = fs.dims();
    const keel::usize n = fs.numel();
    Value out = Value::forDims(d, ValueType::DOUBLE, mr);
    if (hVal && !hVal->isScalar()) {
        argcheck::requireNumericOrLogical(*hVal, "gradient", "h", argNum, argcheck::Attr::Real);
        if (hVal->numel() != axisLen) {
            throw Error("gradient: spacing vector length must match axis length",
                        0, 0, "gradient", "", "numkit:gradient:lengthMismatch");
        }
        keel::discard(stem::quad::gradient_along_axis_coords(
            {fs.data<keel::f64>(), n}, coerce::viewDouble(*hVal, scratch), inner, axisLen, outer,
            {out.dataMut<keel::f64>(), n}));
        return out;
    }
    const keel::f64 h = hVal ? argcheck::expectedReal(*hVal, argNum, "h", "gradient") : 1.0;
    if (!(h > 0.0) || !keel::is_finite(h)) {
        throw Error("gradient: spacing arguments must be positive",
                    0, 0, "gradient", "", "numkit:gradient:badSpacing");
    }
    keel::discard(stem::quad::gradient_along_axis(
        {fs.data<keel::f64>(), n}, inner, axisLen, outer, h, {out.dataMut<keel::f64>(), n}));
    return out;
}

} // namespace

void gradient(const Value &f, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs,
              keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::requireNumericOrLogical(f, "gradient", "F", 1);
    const keel::usize nout = outs.size();

    if (f.isComplex()) {
        const bool wantSingleC = (f.type() == ValueType::COMPLEX_SINGLE);
        Value fr, fi;
        detail::mq_splitComplex(f, fr, fi, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<Value> reOuts(nout, scratch.allocator());
        keel::Array<Value> imOuts(nout, scratch.allocator());
        gradient(fr, opts, reOuts.as_mut_ref(), mr);
        gradient(fi, opts, imOuts.as_mut_ref(), mr);
        fillOutputs(outs, nout, [&](keel::usize idx) {
            return numkit::coerce::narrowDoubleToSingleIf(
                detail::mq_combineComplex(reOuts[idx], imOuts[idx], mr), wantSingleC, mr);
        });
        return;
    }

    const bool wantSingle = (f.type() == ValueType::SINGLE);
    if (f.dims().ndim() <= 2) {
        if (nout > 2u) {
            throw Error("gradient: too many output arguments for input dimensionality",
                        0, 0, "gradient", "", "numkit:gradient:nargout");
        }
        const Dims &d = f.dims();
        const Value fs = numkit::coerce::toDoubleValue(f, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (nout == 1u) {
            const Value *sp = (opts.size() >= 1u) ? &opts[0] : nullptr;
            if (d.isVector() || f.isScalar()) {
                outs[0] = numkit::coerce::narrowDoubleToSingleIf(
                    evalGradAxis2D(fs, sp, 2, 1u, f.numel(), 1u, scratch, mr), wantSingle, mr);
            } else {
                outs[0] = numkit::coerce::narrowDoubleToSingleIf(
                    evalGradAxis2D(fs, sp, 2, d.rows(), d.cols(), 1u, scratch, mr), wantSingle, mr);
            }
            return;
        }
        const Value *hx = (opts.size() >= 1u) ? &opts[0] : nullptr;
        const Value *hy = (opts.size() >= 2u)
            ? &opts[1]
            : ((opts.size() == 1u && opts[0].isScalar()) ? &opts[0] : nullptr);
        outs[0] = numkit::coerce::narrowDoubleToSingleIf(
            evalGradAxis2D(fs, hx, 2, d.rows(), d.cols(), 1u, scratch, mr), wantSingle, mr);
        outs[1] = numkit::coerce::narrowDoubleToSingleIf(
            evalGradAxis2D(fs, hy, 3, 1u, d.rows(), d.cols(), scratch, mr), wantSingle, mr);
        return;
    }

    detail::mq_gradientND(f, opts, outs, mr);
}

Value gradient(const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    gradient(f, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value del2(const Value &u, const Value &hx, const Value &hy, keel::Allocator *mr)
{
    if (u.isComplex()) {
        throw Error("del2: complex inputs are not supported", 0, 0, "del2", "", "numkit:del2:complex");
    }
    argcheck::requireNumericOrLogical(u, "del2", "U", 1, argcheck::Attr::Real);
    const Dims &d = u.dims();
    if (d.ndim() > 2) {
        throw Error("del2: only 1D vector and 2D matrix inputs are supported",
                    0, 0, "del2", "", "numkit:del2:rank");
    }
    const keel::f64 hxv = hx.isUnset() ? 1.0 : argcheck::expectedReal(hx, 2, "hx", "del2");
    const keel::f64 hyv = hy.isUnset() ? hxv : argcheck::expectedReal(hy, 3, "hy", "del2");
    if (!(hxv > 0.0) || !keel::is_finite(hxv) || !(hyv > 0.0) || !keel::is_finite(hyv)) {
        throw Error("del2: spacing h must be positive", 0, 0, "del2", "", "numkit:del2:badSpacing");
    }
    const bool wantSingle = (u.type() == ValueType::SINGLE);
    const keel::usize total = u.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (wantSingle) {
        Value out = Value::forDims(d, ValueType::SINGLE, mr);
        if (total == 0u) return out;
        const auto uv = coerce::viewSingle(u, scratch);
        const keel::f32 hx32 = keel::as<keel::f32>(hxv);
        const keel::f32 hy32 = keel::as<keel::f32>(hyv);
        if (d.isVector() || u.isScalar()) {
            keel::discard(stem::quad::del2_1d_scaled_f32(
                uv, hx32, keel::MutArrayRef<keel::f32>(out.dataMut<keel::f32>(), total)));
            return out;
        }
        keel::discard(stem::quad::del2_2d_f32(
            keel::MatRef<keel::f32>(uv, d.rows(), d.cols()), hx32, hy32,
            keel::MutMatRef<keel::f32>({out.dataMut<keel::f32>(), total}, d.rows(), d.cols()),
            scratch.allocator()));
        return out;
    }

    Value out = Value::forDims(d, ValueType::DOUBLE, mr);
    if (total == 0u) return out;
    const auto uv = coerce::viewDouble(u, scratch);
    if (d.isVector() || u.isScalar()) {
        keel::discard(stem::quad::del2_1d_scaled(uv, hxv, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), total)));
        return out;
    }
    keel::discard(stem::quad::del2_2d(
        keel::MatRef<keel::f64>(uv, d.rows(), d.cols()), hxv, hyv,
        keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), total}, d.rows(), d.cols()),
        scratch.allocator()));
    return out;
}

} // namespace numkit::math
