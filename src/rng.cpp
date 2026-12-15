// src/rng.cpp
//
// Value-producing random generators delegating to RngContext and keel::random.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/random.h>
#include <keel/ref.h>

#include <numkit/math.hpp>
#include <numkit/sys/rng_context.hpp>
#include <numkit/value/error.hpp>

namespace numkit::math {
namespace {

Value makeIntMatrix(RngContext &rng, keel::i64 lo, keel::i64 hi, keel::usize rows, keel::usize cols,
                    keel::usize pages, keel::Allocator *mr)
{
    auto m = (pages > 0u) ? Value::matrix3d(rows, cols, pages, ValueType::DOUBLE, mr)
                          : Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    if (keel::random::fill_uniform_int_f64(
            rng.session(), lo, hi, keel::MutArrayRef<keel::f64>(m.dataMut<keel::f64>(), m.numel())).is_err()) {
        throw Error("randi: low bound must be <= high bound",
                    0, 0, "randi", "", "numkit:randi:badRange");
    }
    return m;
}

} // namespace

Value rand(RngContext &rng, keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    auto m = (pages > 0u) ? Value::matrix3d(rows, cols, pages, ValueType::DOUBLE, mr)
                          : Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    rng.fillUniform(keel::MutArrayRef<keel::f64>(m.dataMut<keel::f64>(), m.numel()));
    return m;
}

Value randn(RngContext &rng, keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    auto m = (pages > 0u) ? Value::matrix3d(rows, cols, pages, ValueType::DOUBLE, mr)
                          : Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    rng.fillNormal(keel::MutArrayRef<keel::f64>(m.dataMut<keel::f64>(), m.numel()));
    return m;
}

Value randND(RngContext &rng, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr)
{
    auto m = Value::matrixND(dims.data(), keel::as<keel::i32>(dims.size()), ValueType::DOUBLE, mr);
    rng.fillUniform(keel::MutArrayRef<keel::f64>(m.dataMut<keel::f64>(), m.numel()));
    return m;
}

Value randnND(RngContext &rng, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr)
{
    auto m = Value::matrixND(dims.data(), keel::as<keel::i32>(dims.size()), ValueType::DOUBLE, mr);
    rng.fillNormal(keel::MutArrayRef<keel::f64>(m.dataMut<keel::f64>(), m.numel()));
    return m;
}

Value randi(RngContext &rng, keel::i64 imax, keel::Allocator *mr)
{
    keel::f64 v = 0.0;
    if (keel::random::fill_uniform_int_f64(rng.session(), 1, imax, keel::MutArrayRef<keel::f64>(&v, 1u)).is_err()) {
        throw Error("randi: low bound must be <= high bound",
                    0, 0, "randi", "", "numkit:randi:badRange");
    }
    return Value::scalar(v, mr);
}

Value randi(RngContext &rng, keel::i64 imax, keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    return makeIntMatrix(rng, 1, imax, rows, cols, pages, mr);
}

Value randi(RngContext &rng, keel::i64 imin, keel::i64 imax, keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    return makeIntMatrix(rng, imin, imax, rows, cols, pages, mr);
}

Value randperm(RngContext &rng, keel::usize n, keel::Allocator *mr)
{
    auto r = Value::matrixUninit(1u, n, ValueType::DOUBLE, mr);
    if (n == 0u) return r;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::random::randperm_sort_1based(
        rng.session(), keel::MutArrayRef<keel::f64>(r.dataMut<keel::f64>(), n), scratch.allocator());
    return r;
}

Value randperm(RngContext &rng, keel::usize n, keel::usize k, keel::Allocator *mr)
{
    if (k > n) {
        throw Error("randperm: k must not exceed n",
                    0, 0, "randperm", "", "numkit:randperm:badK");
    }
    auto r = Value::matrixUninit(1u, k, ValueType::DOUBLE, mr);
    if (k == 0u) return r;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(keel::random::randperm_k_1based(
        rng.session(), n, k, keel::MutArrayRef<keel::f64>(r.dataMut<keel::f64>(), k), scratch.allocator()));
    return r;
}

} // namespace numkit::math
