// modules/math/src/rat.cpp
//
// Rational continued-fraction approximation and formatting (rat, rats).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::math {
namespace {

keel::String formatRatCf(keel::f64 v, keel::f64 tol, keel::Allocator *alloc)
{
    if (!keel::is_finite(v)) {
        return keel::String::from(keel::is_nan(v) ? "NaN" : (v > 0.0 ? "Inf" : "-Inf"), alloc);
    }
    const keel::RatApprox r = keel::rat_approx(v, tol > 0.0 ? tol : -1.0);
    return keel::rat_cf_string(r, alloc);
}

keel::String formatRatsField(keel::f64 v, keel::i32 effLen, keel::usize fw, keel::Allocator *alloc)
{
    keel::String s = keel::rats_format_value(v, effLen, alloc);
    if (s.size() <= fw) {
        return s;
    }
    keel::String star(alloc);
    star.resize(fw, ' ');
    star[fw / 2u] = '*';
    return star;
}

keel::f64 extractTolOpt(keel::ArrayRef<Value> opts)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 2u, "rat");
    if (opts.empty() || opts[0].isUnset() || opts[0].isEmpty()) {
        return 0.0;
    }
    return argcheck::expectedReal(opts[0], 2, "tol", "rat");
}

} // namespace

Value rat(const Value &x, keel::f64 tol, keel::Allocator *mr)
{
    argcheck::require(x, "rat", "X", 1, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    if (x.isEmpty()) {
        return Value::matrix(0u, 0u, ValueType::CHAR, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    if (x.numel() == 1u) {
        const keel::String cf = formatRatCf(x.toScalar(), tol, sa);
        return Value::fromString(cf.as_ref(), mr);
    }
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    const keel::usize n = xv.size();
    keel::Array<keel::String> rows(n, sa);
    keel::Array<keel::usize> rowIdx(n, sa);
    keel::iota(rowIdx.as_mut_ref(), keel::usize{0});
    keel::usize maxCols = 0u;
    keel::for_each(rowIdx.as_ref(), [&](keel::usize r) {
        rows[r] = formatRatCf(xv[r], tol, sa);
        maxCols = keel::max(maxCols, rows[r].size());
    });
    Value out = Value::matrixUninit(n, maxCols, ValueType::CHAR, mr);
    char *dst = out.dataMut<char>();
    keel::fill_n(dst, n * maxCols, ' ');
    keel::Array<keel::usize> colIdx(maxCols, sa);
    keel::iota(colIdx.as_mut_ref(), keel::usize{0});
    keel::for_each(rowIdx.as_ref(), [&](keel::usize r) {
        const keel::StringRef sr = rows[r].as_ref();
        keel::for_each(keel::ArrayRef<keel::usize>(colIdx.data(), sr.size()), [&](keel::usize c) {
            dst[c * n + r] = sr[c];
        });
    });
    return out;
}

void rat(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::require(x, "rat", "X", 1, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    const keel::f64 tol = extractTolOpt(opts);
    if (outs.empty()) {
        return;
    }
    if (outs.size() == 1u) {
        outs[0] = rat(x, tol, mr);
        return;
    }
    if (x.isEmpty()) {
        outs[0] = Value::forDims(x.dims(), ValueType::DOUBLE, mr);
        outs[1] = Value::forDims(x.dims(), ValueType::DOUBLE, mr);
        return;
    }
    Value num = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    Value den = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    keel::f64 *nd = num.dataMut<keel::f64>();
    keel::f64 *dd = den.dataMut<keel::f64>();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    const keel::usize n = xv.size();
    keel::Array<keel::usize> idx(n, scratch.allocator());
    keel::iota(idx.as_mut_ref(), keel::usize{0});
    const keel::f64 effTol = (tol > 0.0) ? tol : -1.0;
    keel::for_each(idx.as_ref(), [&](keel::usize i) {
        const keel::f64 v = xv[i];
        if (!keel::is_finite(v)) {
            nd[i] = v;
            dd[i] = 0.0;
            return;
        }
        const keel::RatApprox r = keel::rat_approx(v, effTol);
        nd[i] = keel::as<keel::f64>(r.num);
        dd[i] = keel::as<keel::f64>(r.den);
    });
    outs[0] = keel::move(num);
    outs[1] = keel::move(den);
}

Value rats(const Value &x, keel::i32 len, keel::Allocator *mr)
{
    argcheck::require(x, "rats", "X", 1, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    if (x.isEmpty()) {
        return Value::matrix(0u, 0u, ValueType::CHAR, mr);
    }
    const keel::i32 effLen = (len <= 0) ? 13 : len;
    const keel::usize fw = keel::as<keel::usize>(effLen) + 1u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    if (x.numel() == 1u) {
        const keel::String field = formatRatsField(x.toScalar(), effLen, fw, sa);
        return Value::fromString(field.as_ref(), mr);
    }
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    const keel::usize n = xv.size();
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = n / rows;
    Value out = Value::matrixUninit(rows, cols * fw, ValueType::CHAR, mr);
    char *dst = out.dataMut<char>();
    keel::Array<keel::usize> elemIdx(n, sa);
    keel::iota(elemIdx.as_mut_ref(), keel::usize{0});
    keel::Array<keel::usize> charIdx(fw, sa);
    keel::iota(charIdx.as_mut_ref(), keel::usize{0});
    keel::for_each(elemIdx.as_ref(), [&](keel::usize idx) {
        const keel::usize r = idx % rows;
        const keel::usize c = idx / rows;
        const keel::String field = formatRatsField(xv[idx], effLen, fw, sa);
        const keel::StringRef fr = field.as_ref();
        keel::for_each(charIdx.as_ref(), [&](keel::usize k) {
            dst[(c * fw + k) * rows + r] = fr[k];
        });
    });
    return out;
}

Value rats(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::require(x, "rats", "X", 1, argcheck::kNumericLogicalChar, argcheck::Attr::Real);
    argcheck::checkNargin(1u + opts.size(), 1u, 2u, "rats");
    keel::i32 len = 13;
    if (!opts.empty() && !opts[0].isUnset() && !opts[0].isEmpty()) {
        len = argcheck::expectedInteger(
            argcheck::expectedReal(opts[0], 2, "len", "rats"), 2, "len", "rats");
    }
    return rats(x, len, mr);
}

} // namespace numkit::math
