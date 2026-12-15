// src/rng_ops.cpp
//
// Option-aware RNG functions (rand, randn, randi, randperm, rng)
// over RngContext and RandStreamPayload.

#include "randstream_payload.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/random.h>
#include <keel/ref.h>
#include <keel/small_array.h>
#include <keel/string.h>

#include <numkit/math.hpp>
#include <numkit/sys/rng_context.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::math {
namespace {

Value castRandiOutput(const Value &src, ValueType t, keel::Allocator *mr)
{
    if (t == ValueType::DOUBLE) return src;
    if (t == ValueType::SINGLE || isIntegerType(t))
        return coerce::castDoubleToValueType(src, t, mr);
    throw Error("randi: unsupported type for cast",
                0, 0, "randi", "", "numkit:randi:badType");
}

void rngImpl(keel::ArrayRef<Value> opts, RngContext *rngCtx,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!rngCtx)
        throw Error("rng: null RngContext", 0, 0, "rng", "", "numkit:rng:nullRng");
    argcheck::checkNargin(opts.size(), 0u, 2u, "rng");

    Value prev;
    if (!outs.empty())
        prev = rngCtx->state(mr);

    if (opts.empty()) {
        if (!outs.empty()) outs[0] = keel::move(prev);
        return;
    }

    const Value &a = opts[0];
    if (a.isStruct()) {
        rngCtx->restore(a);
    } else if (a.isText()) {
        const auto s = a.toString();
        if (s == "default") rngCtx->seed(0u);
        else if (s == "shuffle") rngCtx->shuffle();
        else
            throw Error("rng: string argument must be 'default' or 'shuffle'",
                        0, 0, "rng", "", "numkit:rng:badStringArg");
    } else if (a.isScalar() || a.numel() == 1u) {
        const keel::f64 sd = a.toScalar();
        if (sd < 0.0)
            throw Error("rng: seed must be a non-negative integer",
                        0, 0, "rng", "", "numkit:rng:badSeed");
        const auto seedVal = keel::as<keel::u64>(sd);
        if (opts.size() == 2u && opts[1].isText()) {
            const auto genName = opts[1].toString();
            if (genName == "v4")
                rngCtx->setLegacyV4(seedVal);
            else if (genName == "v5normal")
                rngCtx->setLegacyV5Randn(seedVal);
            else
                rngCtx->seed(seedVal);
        } else {
            rngCtx->seed(seedVal);
        }
    } else {
        throw Error("rng: argument must be a non-negative integer, "
                    "a struct from rng(), 'default', or 'shuffle'",
                    0, 0, "rng", "", "numkit:rng:badArg");
    }

    if (!outs.empty())
        outs[0] = keel::move(prev);
}

} // namespace

Value rand(keel::ArrayRef<Value> opts, RngContext *rngCtx, keel::Allocator *mr)
{
    auto &rngRef = detail::resolveRngAndStripStream(opts, rngCtx, "rand");
    ValueType t;
    auto dimArgs = extractTypeArg(opts, t);
    if (t != ValueType::DOUBLE && t != ValueType::SINGLE)
        throw Error("rand: type must be 'double' or 'single'",
                    0, 0, "rand", "", "numkit:rand:badType");

    if (dimArgs.size() == 1u && dimArgs[0].isText()) {
        const keel::String flag = dimArgs[0].toString();
        if (flag == "seed")
            return Value::scalar(keel::as<keel::f64>(rngRef.legacyRandSeed()), mr);
        if (flag == "state") {
            auto st = Value::matrix(35u, 1u, ValueType::DOUBLE, mr);
            keel::f64 *d = st.dataMut<keel::f64>();
            keel::copy_n(rngRef.v5SwbZ(), 32u, d);
            d[32] = keel::as<keel::f64>(rngRef.v5SwbIdx());
            d[33] = rngRef.v5SwbBorrow();
            d[34] = keel::as<keel::f64>(rngRef.v5SwbJ()) * 2.2204460492503131e-16;
            return st;
        }
        if (flag == "twister") {
            keel::u32 mt[keel::random::Mt19937::kStateSize];
            keel::i32 idx = 0;
            rngRef.getTwisterState(mt, idx);
            auto st = Value::matrix(625u, 1u, ValueType::UINT32, mr);
            keel::u32 *d = st.dataMut<keel::u32>();
            keel::copy_n(mt, 624u, d);
            d[624] = keel::as<keel::u32>(idx);
            return st;
        }
    }

    if (dimArgs.size() == 2u && dimArgs[0].isText() && !dimArgs[1].isChar()) {
        const keel::String flag = dimArgs[0].toString();
        if (flag == "seed" || flag == "state" || flag == "twister") {
            if (!dimArgs[1].isNumeric() && !dimArgs[1].isLogical())
                throw Error("rand: state/seed argument must be numeric",
                            0, 0, "rand", "", "numkit:rand:invalidState");
        }
        if (flag == "seed" && dimArgs[1].isScalar()) {
            rngRef.setLegacyV4Rand(keel::as<keel::u64>(dimArgs[1].toScalar()));
            return Value();
        }
        if (flag == "state") {
            if (dimArgs[1].isScalar()) {
                rngRef.setLegacyV5Rand(keel::as<keel::u64>(dimArgs[1].toScalar()));
                return Value();
            }
            if (dimArgs[1].numel() == 35u) {
                keel::f64 stBuf[35];
                coerce::copyAsDouble(dimArgs[1], stBuf);
                keel::f64 z[32];
                keel::copy_n(stBuf, 32u, z);
                const keel::f64 idxD = stBuf[32];
                const keel::f64 borrow = stBuf[33];
                const keel::f64 jD = stBuf[34];
                if (!keel::is_finite(idxD) || idxD < 0.0 || !keel::is_finite(jD) || jD < 0.0)
                    throw Error("rand: invalid legacy state vector",
                                0, 0, "rand", "", "numkit:rand:invalidState");
                const keel::usize idx = keel::as<keel::usize>(idxD);
                const keel::u32 j = keel::as<keel::u32>(keel::round(jD / 2.2204460492503131e-16));
                rngRef.setLegacyV5RandState(z, idx, borrow, j);
                return Value();
            }
        }
        if (flag == "twister") {
            if (dimArgs[1].isScalar()) {
                rngRef.setLegacyTwisterRand(keel::as<keel::u64>(dimArgs[1].toScalar()));
                return Value();
            }
            if (dimArgs[1].numel() == 625u) {
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                const keel::ArrayRef<keel::f64> sv = coerce::viewDouble(dimArgs[1], scratch);
                keel::u32 mt[keel::random::Mt19937::kStateSize];
                keel::transform(sv.slice(0u, 624u),
                                [](keel::f64 v) noexcept { return keel::as<keel::u32>(v); },
                                keel::MutArrayRef<keel::u32>(mt, 624u));
                const keel::f64 idxD = sv[624];
                if (!keel::is_finite(idxD))
                    throw Error("rand: invalid twister state vector",
                                0, 0, "rand", "", "numkit:rand:invalidState");
                const keel::i32 idx = keel::as<keel::i32>(idxD);
                rngRef.setLegacyTwisterRandState(mt, idx);
                return Value();
            }
        }
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto dims = parseDimsArgsND(dimArgs, "rand", scratch.allocator());
    stripTrailingOnes(dims);
    Value out;
    if (dims.size() <= 3u) {
        const keel::usize r = dims.size() >= 1u ? dims[0] : 1u;
        const keel::usize c = dims.size() >= 2u ? dims[1] : 1u;
        const keel::usize p = dims.size() >= 3u ? dims[2] : 0u;
        out = rand(rngRef, r, c, p, mr);
    } else {
        out = randND(rngRef, keel::ArrayRef<keel::usize>(dims.data(), dims.size()), mr);
    }
    return (t == ValueType::SINGLE) ? coerce::narrowDoubleToSingle(out, mr) : keel::move(out);
}

Value randn(keel::ArrayRef<Value> opts, RngContext *rngCtx, keel::Allocator *mr)
{
    auto &rngRef = detail::resolveRngAndStripStream(opts, rngCtx, "randn");
    ValueType t;
    auto dimArgs = extractTypeArg(opts, t);
    if (t != ValueType::DOUBLE && t != ValueType::SINGLE)
        throw Error("randn: type must be 'double' or 'single'",
                    0, 0, "randn", "", "numkit:randn:badType");

    if (dimArgs.size() == 1u && dimArgs[0].isText()) {
        const keel::String flag = dimArgs[0].toString();
        if (flag == "seed")
            return Value::scalar(keel::as<keel::f64>(rngRef.legacyRandnSeed()), mr);
        if (flag == "state") {
            auto st = Value::matrix(2u, 1u, ValueType::DOUBLE, mr);
            st.dataMut<keel::f64>()[0] = keel::as<keel::f64>(rngRef.v5RandnIcng());
            st.dataMut<keel::f64>()[1] = keel::as<keel::f64>(rngRef.v5RandnJsr());
            return st;
        }
    }

    if (dimArgs.size() == 2u && dimArgs[0].isText() && !dimArgs[1].isChar()) {
        const keel::String flag = dimArgs[0].toString();
        if (flag == "seed" || flag == "state" || flag == "twister") {
            if (!dimArgs[1].isNumeric() && !dimArgs[1].isLogical())
                throw Error("randn: state/seed argument must be numeric",
                            0, 0, "randn", "", "numkit:randn:invalidState");
        }
        if (flag == "seed" && dimArgs[1].isScalar()) {
            rngRef.setLegacyV4Randn(keel::as<keel::u64>(dimArgs[1].toScalar()));
            return Value();
        }
        if (flag == "state") {
            if (dimArgs[1].isScalar()) {
                rngRef.setLegacyV5Randn(keel::as<keel::u64>(dimArgs[1].toScalar()));
                return Value();
            }
            if (dimArgs[1].numel() == 2u) {
                keel::f64 stBuf[2];
                coerce::copyAsDouble(dimArgs[1], stBuf);
                const keel::f64 s0 = stBuf[0];
                const keel::f64 s1 = stBuf[1];
                if (!keel::is_finite(s0) || !keel::is_finite(s1))
                    throw Error("randn: invalid legacy state vector",
                                0, 0, "randn", "", "numkit:randn:invalidState");
                rngRef.setLegacyV5RandnState(keel::as<keel::u32>(s0), keel::as<keel::u32>(s1));
                return Value();
            }
        }
        if (flag == "twister" && dimArgs[1].isScalar()) {
            rngRef.seed(keel::as<keel::u64>(dimArgs[1].toScalar()));
            return Value();
        }
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto dims = parseDimsArgsND(dimArgs, "randn", scratch.allocator());
    stripTrailingOnes(dims);
    Value out;
    if (dims.size() <= 3u) {
        const keel::usize r = dims.size() >= 1u ? dims[0] : 1u;
        const keel::usize c = dims.size() >= 2u ? dims[1] : 1u;
        const keel::usize p = dims.size() >= 3u ? dims[2] : 0u;
        out = randn(rngRef, r, c, p, mr);
    } else {
        out = randnND(rngRef, keel::ArrayRef<keel::usize>(dims.data(), dims.size()), mr);
    }
    return (t == ValueType::SINGLE) ? coerce::narrowDoubleToSingle(out, mr) : keel::move(out);
}

Value randi(keel::ArrayRef<Value> opts, RngContext *rngCtx, keel::Allocator *mr)
{
    auto &rngRef = detail::resolveRngAndStripStream(opts, rngCtx, "randi");
    argcheck::checkNargin(opts.size(), 1u, "randi");

    keel::i64 imin = 1;
    keel::i64 imax = 0;
    const Value &first = opts[0];
    if (!first.isScalar() && first.numel() == 2u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> fv = coerce::viewDouble(first, scratch);
        imin = keel::as<keel::i64>(fv[0]);
        imax = keel::as<keel::i64>(fv[1]);
    } else {
        imax = keel::as<keel::i64>(first.toScalar());
    }

    keel::ArrayRef<Value> dimArgs = (opts.size() > 1u) ? opts.slice(1) : keel::ArrayRef<Value>{};
    ValueType t;
    dimArgs = extractTypeArg(dimArgs, t);

    Value dblOut;
    if (dimArgs.empty()) {
        dblOut = randi(rngRef, imin, imax, 1u, 1u, 0u, mr);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto dims = parseDimsArgsND(dimArgs, "randi", scratch.allocator());
        stripTrailingOnes(dims);
        if (dims.size() <= 3u) {
            const keel::usize r = dims.size() >= 1u ? dims[0] : 1u;
            const keel::usize c = dims.size() >= 2u ? dims[1] : 1u;
            const keel::usize p = dims.size() >= 3u ? dims[2] : 0u;
            dblOut = randi(rngRef, imin, imax, r, c, p, mr);
        } else {
            auto m = Value::matrixND(dims.data(), keel::as<keel::i32>(dims.size()),
                                     ValueType::DOUBLE, mr);
            if (keel::random::fill_uniform_int_f64(
                    rngRef.session(), imin, imax,
                    keel::MutArrayRef<keel::f64>(m.dataMut<keel::f64>(), m.numel())).is_err()) {
                throw Error("randi: low bound must be <= high bound",
                            0, 0, "randi", "", "numkit:randi:badRange");
            }
            dblOut = keel::move(m);
        }
    }
    return castRandiOutput(dblOut, t, mr);
}

Value randperm(keel::ArrayRef<Value> opts, RngContext *rngCtx, keel::Allocator *mr)
{
    auto &rngRef = detail::resolveRngAndStripStream(opts, rngCtx, "randperm");
    argcheck::checkNargin(opts.size(), 1u, 2u, "randperm");
    const keel::usize n = argcheck::arrayDim(opts[0], "randperm");
    if (opts.size() == 1u)
        return randperm(rngRef, n, mr);
    const keel::usize k = argcheck::arrayDim(opts[1], "randperm");
    return randperm(rngRef, n, k, mr);
}

void rng(const Value &seedOrMode, keel::ArrayRef<Value> opts, RngContext *rngCtx,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (seedOrMode.isUnset()) {
        rngImpl(opts, rngCtx, outs, mr);
        return;
    }
    keel::SmallArray<Value, 4> allOpts;
    allOpts.push_back(seedOrMode);
    keel::for_each(opts.data(), opts.size(), [&](const Value &v) { allOpts.push_back(v); });
    rngImpl(allOpts, rngCtx, outs, mr);
}

} // namespace numkit::math
