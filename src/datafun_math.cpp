#include <numkit/math.hpp>

#include <keel/algo.h>
#include <keel/array.h>

#include <numkit/sys/datafun.hpp>
#include <numkit/sys/rng.hpp>

namespace numkit::math {

Value sum(const Value &x, keel::Allocator *mr) { return sys::sum(x, mr); }
Value sum(const Value &x, keel::i32 dim, keel::Allocator *mr) { return sys::sum(x, dim, mr); }
Value sum(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return sys::sum(x, opts, mr); }

Value prod(const Value &x, keel::Allocator *mr) { return sys::prod(x, mr); }
Value prod(const Value &x, keel::i32 dim, keel::Allocator *mr) { return sys::prod(x, dim, mr); }
Value prod(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return sys::prod(x, opts, mr); }

Value mean(const Value &x, keel::Allocator *mr) { return sys::mean(x, mr); }
Value mean(const Value &x, keel::i32 dim, keel::Allocator *mr) { return sys::mean(x, dim, mr); }
Value mean(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return sys::mean(x, opts, mr); }

keel::Tuple<Value, Value> max(const Value &x, keel::Allocator *mr) { return sys::max(x, mr); }
keel::Tuple<Value, Value> max(const Value &x, keel::i32 dim, keel::Allocator *mr) { return sys::max(x, dim, mr); }
Value max(const Value &a, const Value &b, keel::Allocator *mr) { return sys::max(a, b, mr); }
void max(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { sys::max(a, opts, outs, mr); }

keel::Tuple<Value, Value> min(const Value &x, keel::Allocator *mr) { return sys::min(x, mr); }
keel::Tuple<Value, Value> min(const Value &x, keel::i32 dim, keel::Allocator *mr) { return sys::min(x, dim, mr); }
Value min(const Value &a, const Value &b, keel::Allocator *mr) { return sys::min(a, b, mr); }
void min(const Value &a, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { sys::min(a, opts, outs, mr); }

keel::Tuple<Value, Value> bounds(const Value &x, keel::Allocator *mr) { return sys::bounds(x, mr); }
keel::Tuple<Value, Value> bounds(const Value &x, keel::i32 dim, keel::Allocator *mr) { return sys::bounds(x, dim, mr); }
void bounds(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { sys::bounds(x, opts, outs, mr); }

Value cumsum(const Value &x, keel::Allocator *mr) { return sys::cumsum(x, mr); }
Value cumsum(const Value &x, keel::i32 dim, keel::Allocator *mr) { return sys::cumsum(x, dim, mr); }
Value cumsum(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return sys::cumsum(x, opts, mr); }

Value cumprod(const Value &x, keel::Allocator *mr) { return sys::cumprod(x, mr); }
Value cumprod(const Value &x, keel::i32 dim, keel::Allocator *mr) { return sys::cumprod(x, dim, mr); }
Value cumprod(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return sys::cumprod(x, opts, mr); }

Value cummax(const Value &x, keel::Allocator *mr) { return sys::cummax(x, mr); }
Value cummax(const Value &x, keel::i32 dim, keel::Allocator *mr) { return sys::cummax(x, dim, mr); }
void cummax(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { sys::cummax(x, opts, outs, mr); }

Value cummin(const Value &x, keel::Allocator *mr) { return sys::cummin(x, mr); }
Value cummin(const Value &x, keel::i32 dim, keel::Allocator *mr) { return sys::cummin(x, dim, mr); }
void cummin(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { sys::cummin(x, opts, outs, mr); }

Value diff(const Value &x, keel::Allocator *mr) { return sys::diff(x, mr); }
Value diff(const Value &x, keel::i32 n, keel::i32 dim, keel::Allocator *mr) { return sys::diff(x, n, dim, mr); }
Value diff(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return sys::diff(x, opts, mr); }

Value anyOf(const Value &x, keel::i32 dim, keel::Allocator *mr) { return sys::anyOf(x, dim, mr); }
Value allOf(const Value &x, keel::i32 dim, keel::Allocator *mr) { return sys::allOf(x, dim, mr); }
Value any(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return sys::any(x, opts, mr); }
Value all(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return sys::all(x, opts, mr); }

Value linspace(keel::f64 a, keel::f64 b, keel::usize n, keel::Allocator *mr) { return sys::linspace(a, b, n, mr); }
Value linspace(const Value &d1, const Value &d2, const Value &n, keel::Allocator *mr) { return sys::linspace(d1, d2, n, mr); }
Value logspace(keel::f64 a, keel::f64 b, keel::usize n, keel::Allocator *mr) { return sys::logspace(a, b, n, mr); }
Value logspace(const Value &d1, const Value &d2, const Value &n, keel::Allocator *mr) { return sys::logspace(d1, d2, n, mr); }

keel::Tuple<Value, Value> meshgrid(const Value &x, keel::Allocator *mr) { return sys::meshgrid(x, mr); }
keel::Tuple<Value, Value> meshgrid(const Value &x, const Value &y, keel::Allocator *mr) { return sys::meshgrid(x, y, mr); }
keel::Tuple<Value, Value, Value> meshgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr) { return sys::meshgrid(x, y, z, mr); }
void meshgrid(const Value &x, const Value &y, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { sys::meshgrid(x, y, z, outs, mr); }

keel::Tuple<Value, Value> ndgrid(const Value &x, const Value &y, keel::Allocator *mr) { return sys::ndgrid(x, y, mr); }
keel::Tuple<Value, Value, Value> ndgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr) { return sys::ndgrid(x, y, z, mr); }
void ndgrid(const Value &x0, keel::ArrayRef<Value> more, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { sys::ndgrid(x0, more, outs, mr); }

Value rand(RngContext &rng, keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr) { return sys::rand(rng, rows, cols, pages, mr); }
Value rand(keel::ArrayRef<Value> opts, RngContext *rngCtx, keel::Allocator *mr) { return sys::rand(opts, rngCtx, mr); }
Value randND(RngContext &rng, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr) { return sys::randND(rng, dims, mr); }
Value randn(RngContext &rng, keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr) { return sys::randn(rng, rows, cols, pages, mr); }
Value randn(keel::ArrayRef<Value> opts, RngContext *rngCtx, keel::Allocator *mr) { return sys::randn(opts, rngCtx, mr); }
Value randnND(RngContext &rng, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr) { return sys::randnND(rng, dims, mr); }
Value randi(RngContext &rng, keel::i64 imax, keel::Allocator *mr) { return sys::randi(rng, imax, mr); }
Value randi(RngContext &rng, keel::i64 imax, keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr) { return sys::randi(rng, imax, rows, cols, pages, mr); }
Value randi(RngContext &rng, keel::i64 imin, keel::i64 imax, keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr) { return sys::randi(rng, imin, imax, rows, cols, pages, mr); }
Value randi(keel::ArrayRef<Value> opts, RngContext *rngCtx, keel::Allocator *mr) { return sys::randi(opts, rngCtx, mr); }
Value randperm(RngContext &rng, keel::usize n, keel::Allocator *mr) { return sys::randperm(rng, n, mr); }
Value randperm(RngContext &rng, keel::usize n, keel::usize k, keel::Allocator *mr) { return sys::randperm(rng, n, k, mr); }
Value randperm(keel::ArrayRef<Value> opts, RngContext *rngCtx, keel::Allocator *mr) { return sys::randperm(opts, rngCtx, mr); }

void rng(const Value &seedOrMode, keel::ArrayRef<Value> opts, RngContext *rngCtx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (seedOrMode.isUnset()) {
        sys::rng(opts, rngCtx, outs, mr);
        return;
    }
    keel::SmallArray<Value, 8> packed(mr);
    packed.reserve(1u + opts.size());
    packed.push_back(seedOrMode);
    keel::for_each(opts, [&](const Value &opt) { packed.push_back(opt); });
    sys::rng(packed.as_ref(), rngCtx, outs, mr);
}

Value rands(keel::ArrayRef<Value> opts, RngContext *rngCtx, keel::Allocator *mr) { return sys::rands(opts, rngCtx, mr); }

} // namespace numkit::math
