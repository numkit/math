// PRIVATE (src-level) internal helpers for modules/math set operations.
// Never part of the public <numkit/math.hpp> API.
#pragma once

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/stats.h>

namespace numkit::math::detail {

inline Value mdEmptyBinarySetVec(const Value &a, const Value &b, stem::stats::BinarySetOp op,
                                 bool asCol, ValueType t, keel::Allocator *mr)
{
    auto is0x0 = [](const Value &v) noexcept {
        return !v.dims().is3D() && v.dims().ndim() == 2 && v.dims().rows() == 0u && v.dims().cols() == 0u;
    };
    const bool ret0x0 = (op == stem::stats::BinarySetOp::Intersect)
        ? (is0x0(a) || is0x0(b))
        : (op == stem::stats::BinarySetOp::Diff ? is0x0(a) : (is0x0(a) && is0x0(b)));
    if (ret0x0) return Value::matrix(0u, 0u, t, mr);
    return Value::matrix(asCol ? 0u : 1u, asCol ? 1u : 0u, t, mr);
}

inline void mdParseTolSetOpts(keel::ArrayRef<Value> opts, keel::StringRef fn, keel::i32 firstOptPos,
                              keel::f64 defaultTol, keel::usize byRowsCols, bool validateCols,
                              keel::Array<keel::f64> &dsBuf, keel::f64 &outTol,
                              stem::stats::TolSetOptions &outOpts)
{
    outTol = defaultTol;
    outOpts = stem::stats::TolSetOptions{};
    keel::usize i = 0u;
    if (i < opts.size() && !opts[i].isText()) {
        if (!opts[i].isEmpty()) {
            outTol = argcheck::expectedReal(opts[i], firstOptPos, "tol", fn);
            argcheck::expectedNonNegative(outTol, firstOptPos, "tol", fn);
            if (!keel::is_finite(outTol))
                throw Error(keel::format("{}: tol must be finite", fn),
                            0, 0, fn, "", keel::format("numkit:{}:tolNotFinite", fn));
        }
        ++i;
    }
    auto parseBoolOpt = [&](const Value &v, keel::StringRef name) -> bool {
        if (v.isComplex() || !v.isScalar() || (!v.isNumeric() && !v.isLogical()))
            throw Error(keel::format("{}: '{}' must be a logical or numeric scalar", fn, name),
                        0, 0, fn, "", keel::format("numkit:{}:badNVValue", fn));
        const keel::f64 dv = v.toScalar();
        if (keel::is_nan(dv) || (dv != 0.0 && dv != 1.0))
            throw Error(keel::format("{}: '{}' must be true or false", fn, name),
                        0, 0, fn, "", keel::format("numkit:{}:badNVValue", fn));
        return dv != 0.0;
    };
    while (i < opts.size()) {
        if (!opts[i].isText())
            throw Error(keel::format("{}: Name-Value parameter name must be text", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badNVName", fn));
        if (i + 1u >= opts.size())
            throw Error(keel::format("{}: missing value for Name-Value option '{}'", fn, opts[i].toString()),
                        0, 0, fn, "", keel::format("numkit:{}:missingNVValue", fn));
        const keel::String key = opts[i].toString();
        const keel::StringRef kr(key);
        const Value &val = opts[i + 1u];
        if (kr.equals_ignore_ascii_case("ByRows")) {
            outOpts.by_rows = parseBoolOpt(val, "ByRows");
        } else if (kr.equals_ignore_ascii_case("OutputAllIndices")) {
            outOpts.output_all_indices = parseBoolOpt(val, "OutputAllIndices");
        } else if (kr.equals_ignore_ascii_case("DataScale")) {
            argcheck::require(val, fn, "DataScale", firstOptPos + keel::as<keel::i32>(i) + 1,
                              argcheck::kRealNumeric, argcheck::Attr::Real);
            const keel::usize dn = val.numel();
            if (dn == 0u)
                throw Error(keel::format("{}: 'DataScale' cannot be empty", fn),
                            0, 0, fn, "", keel::format("numkit:{}:badDataScale", fn));
            dsBuf.clear();
            dsBuf.reserve(dn);
            keel::ArenaTemp scratch = keel::get_scratch(dsBuf.allocator());
            const auto dv = numkit::coerce::viewDouble(val, scratch);
            for (keel::usize k = 0u; k < dn; ++k) {
                if (keel::is_nan(dv[k]) || dv[k] < 0.0)
                    throw Error(keel::format("{}: 'DataScale' values must be non-negative real", fn),
                                0, 0, fn, "", keel::format("numkit:{}:badDataScale", fn));
                dsBuf.push_back(dv[k]);
            }
            outOpts.has_data_scale = true;
            outOpts.data_scale = dsBuf.as_ref();
        } else {
            throw Error(keel::format("{}: unrecognized option '{}'", fn, key.as_ref()),
                        0, 0, fn, "", keel::format("numkit:{}:unknownOption", fn));
        }
        i += 2u;
    }
    if (outOpts.has_data_scale) {
        const keel::usize dn = dsBuf.size();
        if (!outOpts.by_rows && dn != 1u)
            throw Error(keel::format("{}: 'DataScale' must be a scalar unless 'ByRows' is true", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badDataScale", fn));
        if (outOpts.by_rows && validateCols && dn != 1u && dn != byRowsCols)
            throw Error(keel::format("{}: 'DataScale' vector length must match number of columns", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badDataScale", fn));
    }
}

inline Value mdBuildTolAllIndicesCell(const Dims &d, keel::ArrayRef<keel::usize> offsets,
                                      keel::ArrayRef<keel::f64> flatIdx, keel::Allocator *mr)
{
    Value cell;
    if (d.ndim() >= 4) {
        keel::usize buf[Dims::kMaxRank];
        for (keel::i32 k = 0; k < d.ndim(); ++k) buf[k] = d.dim(k);
        cell = numkit::cells::createND(buf, d.ndim(), mr);
    } else if (d.ndim() == 3) {
        cell = numkit::cells::create3D(d.rows(), d.cols(), d.pages(), mr);
    } else {
        cell = numkit::cells::create(d.rows(), d.cols(), mr);
    }
    const keel::usize nc = d.numel();
    for (keel::usize i = 0u; i < nc; ++i) {
        const keel::usize s = offsets[i];
        const keel::usize e = offsets[i + 1u];
        numkit::cells::atMut(cell, i) = fromCol(keel::ArrayRef<keel::f64>(flatIdx.data() + s, e - s), mr);
    }
    return cell;
}

} // namespace numkit::math::detail
