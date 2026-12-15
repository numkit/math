// src/reduce_diff.cpp
//
// Discrete differences (diff) over numkit::Value.

#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>

namespace numkit::math {
namespace {

Value makeDiffOutput(const Dims &srcDims, keel::i32 d, keel::usize step, ValueType vt,
                     keel::Allocator *mr)
{
    const keel::i32 nd = srcDims.ndim();
    if (nd > Dims::kMaxRank)
        throw Error("diff: rank exceeds 32",
                    0, 0, "diff", "", "numkit:diff:tooManyDims");
    keel::usize outDims[Dims::kMaxRank];
    srcDims.toPaddedArray(keel::MutArrayRef<keel::usize>(outDims, keel::as<keel::usize>(nd)), 1u);
    outDims[d - 1] = (outDims[d - 1] >= step) ? (outDims[d - 1] - step) : 0u;
    return Value::matrixND(outDims, nd, vt, mr);
}

template <typename StepFn>
Value diffPasses(Value cur, keel::i32 remaining, keel::i32 d, ValueType vt,
                 keel::Allocator *mr, StepFn &&stepFn)
{
    if (remaining <= 0) return cur;
    const auto &curDims = cur.dims();
    Value out = makeDiffOutput(curDims, d, 1u, vt, mr);
    const auto ext = bnoExtentForDim(curDims, d);
    stepFn(cur, ext.B, ext.N, ext.O, out);
    return diffPasses(keel::move(out), remaining - 1, d, vt, mr, keel::forward<StepFn>(stepFn));
}

Value diffInteger(const Value &x, keel::i32 n, keel::i32 d, keel::Allocator *mr)
{
    const ValueType vt = x.type();
    return dispatchIntegerType(vt, [&](auto tag) {
        using T = decltype(tag);
        return diffPasses(x, n, d, vt, mr,
            [](const Value &cur, keel::usize b, keel::usize ns, keel::usize o, Value &out) {
                keel::vmath::diff_once_bno_int_sat<T>(cur.data<T>(), b, ns, o, out.dataMut<T>());
            });
    });
}

} // namespace

Value diff(const Value &x, keel::Allocator *mr)
{
    return diff(x, 1, 0, mr);
}

Value diff(const Value &x, keel::i32 n, keel::i32 dim, keel::Allocator *mr)
{
    if (n < 1)
        throw Error("diff: Difference order N must be a positive integer scalar",
                    0, 0, "diff", "", "numkit:diff:badOrder");

    const bool isInt = isIntegerType(x.type());
    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    const ValueType emptyVt = (isInt || isSingle) ? x.type() : ValueType::DOUBLE;
    if (x.isScalar())
        return Value::matrix(1u, 0u, emptyVt, mr);

    const keel::i32 d = resolveDim(x, dim, "diff");
    const auto &dd = x.dims();
    const keel::usize sliceLen = (d >= 1 && d <= dd.ndim()) ? dd.dim(d - 1) : 1u;

    if (sliceLen <= keel::as<keel::usize>(n)) {
        if (isInt || isSingle) {
            const keel::i32 nd = dd.ndim();
            keel::usize outDims[Dims::kMaxRank];
            dd.toPaddedArray(keel::MutArrayRef<keel::usize>(outDims, keel::as<keel::usize>(nd)), 1u);
            outDims[d - 1] = 0u;
            return Value::matrixND(outDims, nd, x.type(), mr);
        }
        return makeDiffOutput(dd, d, sliceLen, ValueType::DOUBLE, mr);
    }

    if (isInt)
        return diffInteger(x, n, d, mr);

    if (x.type() == ValueType::SINGLE) {
        return diffPasses(x, n, d, ValueType::SINGLE, mr,
            [](const Value &cur, keel::usize b, keel::usize ns, keel::usize o, Value &out) {
                keel::vmath::diff_bno<keel::f32>(cur.data<keel::f32>(), b, ns, o, out.dataMut<keel::f32>());
            });
    }
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        return diffPasses(x, n, d, ValueType::COMPLEX_SINGLE, mr,
            [](const Value &cur, keel::usize b, keel::usize ns, keel::usize o, Value &out) {
                keel::vmath::diff_once_bno_c32(cur.data<keel::c32>(), b, ns, o, out.dataMut<keel::c32>());
            });
    }
    if (x.type() == ValueType::COMPLEX) {
        return diffPasses(x, n, d, ValueType::COMPLEX, mr,
            [](const Value &cur, keel::usize b, keel::usize ns, keel::usize o, Value &out) {
                keel::vmath::diff_once_bno_c64(cur.data<keel::c64>(), b, ns, o, out.dataMut<keel::c64>());
            });
    }

    return diffPasses(coerce::toDoubleValue(x, mr), n, d, ValueType::DOUBLE, mr,
        [](const Value &cur, keel::usize b, keel::usize ns, keel::usize o, Value &out) {
            keel::vmath::diff_once_bno_f64(cur.data<keel::f64>(), b, ns, o, out.dataMut<keel::f64>());
        });
}

Value diff(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (opts.size() > 2u)
        argcheck::checkNargin(1u + opts.size(), 1u, 3u, "diff");

    keel::i32 n = 1;
    keel::i32 dim = 0;
    if (!opts.empty() && !opts[0].isEmpty()) {
        if (opts[0].numel() != 1u)
            throw Error("diff: Difference order N must be a positive integer scalar",
                        0, 0, "diff", "", "numkit:diff:badOrder");
        const keel::f64 nv = opts[0].toScalar();
        if (!keel::is_finite(nv) || nv != keel::floor(nv) || nv < 1.0)
            throw Error("diff: Difference order N must be a positive integer scalar",
                        0, 0, "diff", "", "numkit:diff:badOrder");
        n = keel::as<keel::i32>(nv);
    }
    if (opts.size() >= 2u && !opts[1].isEmpty())
        dim = argcheck::dimArg(opts[1], "diff");
    return coerce::narrowComplex(diff(x, n, dim, mr), mr);
}

} // namespace numkit::math
