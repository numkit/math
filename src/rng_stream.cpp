// src/rng_stream.cpp
//
// Uniform symmetric RNG (rands) and RandStream class registration on PluginContext.

#include "math_internal.hpp"
#include "randstream_payload.hpp"

#include <keel/algo.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/random.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

#include <numkit/math.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/sys/rng_context.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>

namespace numkit::math {
namespace {

RngContext *resolveMethodStream(Value &self, CallContext &ctx)
{
    if (auto *st = objects::stateMut(self)) {
        if (auto *p = dynamic_cast<detail::RandStreamPayload *>(st->native.get()))
            return &p->rng;
    }
    return ctx.engine ? &ctx.engine->rng() : nullptr;
}

void parseSeedKvStep(keel::ArrayRef<Value> args, keel::usize idx, keel::u64 &seedVal)
{
    if (idx + 1u >= args.size()) return;
    if (args[idx].isText()) {
        const keel::String k = args[idx].toString();
        if (k.equals_ignore_ascii_case("seed"))
            seedVal = keel::as<keel::u64>(keel::max(0.0, args[idx + 1u].toScalar()));
    }
    parseSeedKvStep(args, idx + 2u, seedVal);
}

} // namespace

Value rands(keel::ArrayRef<Value> opts, RngContext *rng, keel::Allocator *mr)
{
    if (!rng)
        throw Error("rands: null RngContext", 0, 0, "rands", "", "numkit:rands:nullContext");
    keel::usize m = 1u, n = 1u;
    if (opts.size() >= 2u) {
        m = argcheck::arrayDim(opts[0], "rands");
        n = argcheck::arrayDim(opts[1], "rands");
    } else if (opts.size() == 1u) {
        m = argcheck::arrayDim(opts[0], "rands");
        n = 1u;
    }
    auto out = Value::matrix(m, n, ValueType::DOUBLE, mr);
    keel::for_each(out.dataMut<keel::f64>(), m * n,
                   [rng](keel::f64 &v) { v = keel::random::uniform_f64(*rng, -1.0, 1.0); });
    return out;
}

namespace detail {

void registerRandStreamClass(PluginContext &ctx)
{
    auto *clsAlloc = ctx.allocator();
    BuiltinClass rs;
    rs.name = keel::String("RandStream", clsAlloc);
    rs.isHandle = true;
    rs.propNames.push_back(keel::String("Type", clsAlloc));
    rs.propNames.push_back(keel::String("Seed", clsAlloc));
    rs.construct = [](keel::ArrayRef<Value> args, CallContext &c) -> Value {
        auto *mr = c.engine ? c.engine->allocator() : nullptr;
        auto st = keel::make_arc_in<ObjectState>(mr, mr);
        auto payload = keel::make_arc_in<RandStreamPayload>(mr);
        keel::String genType("mt19937ar", mr);
        keel::u64 seedVal = 0u;
        if (!args.empty() && args[0].isText())
            genType = args[0].toString();
        parseSeedKvStep(args, 1u, seedVal);
        payload->rng.seed(seedVal);
        st->props.put(keel::String("Type", mr), Value::fromString(genType, mr));
        st->props.put(keel::String("Seed", mr), Value::scalar(keel::as<keel::f64>(seedVal), mr));
        st->native = keel::move(payload);
        return objects::create("RandStream", keel::move(st), true, mr);
    };
    rs.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &) -> bool {
        const auto *st = objects::stateConst(self);
        if (!st) return false;
        const Value *v = st->props.get(name);
        if (!v) return false;
        out = *v;
        return true;
    };
    rs.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &c) -> bool {
        if (auto *st = objects::stateMut(self)) {
            auto *mr = c.engine ? c.engine->allocator() : nullptr;
            st->props.put(keel::String(name, mr), val);
            return true;
        }
        return false;
    };
    rs.methods.put(keel::String("reset", clsAlloc),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &) {
            if (auto *st = objects::stateMut(self)) {
                keel::u64 sd = 0u;
                if (!args.empty() && args[0].isNumeric())
                    sd = keel::as<keel::u64>(keel::max(0.0, args[0].toScalar()));
                else if (const Value *sv = st->props.get("Seed"))
                    sd = keel::as<keel::u64>(keel::max(0.0, sv->toScalar()));
                if (auto *p = dynamic_cast<RandStreamPayload *>(st->native.get()))
                    p->rng.seed(sd);
            }
        });
    rs.methods.put(keel::String("rand", clsAlloc),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargout(nargout, 1u, "rand");
            keel::Allocator *mr = c.engine ? c.engine->allocator() : nullptr;
            Value res = numkit::math::rand(args, resolveMethodStream(self, c), mr);
            if (!outs.empty()) outs[0] = keel::move(res);
        });
    rs.methods.put(keel::String("randn", clsAlloc),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargout(nargout, 1u, "randn");
            keel::Allocator *mr = c.engine ? c.engine->allocator() : nullptr;
            Value res = numkit::math::randn(args, resolveMethodStream(self, c), mr);
            if (!outs.empty()) outs[0] = keel::move(res);
        });
    rs.methods.put(keel::String("randi", clsAlloc),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargout(nargout, 1u, "randi");
            keel::Allocator *mr = c.engine ? c.engine->allocator() : nullptr;
            Value res = numkit::math::randi(args, resolveMethodStream(self, c), mr);
            if (!outs.empty()) outs[0] = keel::move(res);
        });
    rs.methods.put(keel::String("randperm", clsAlloc),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &c) {
            argcheck::checkNargout(nargout, 1u, "randperm");
            keel::Allocator *mr = c.engine ? c.engine->allocator() : nullptr;
            Value res = numkit::math::randperm(args, resolveMethodStream(self, c), mr);
            if (!outs.empty()) outs[0] = keel::move(res);
        });
    ctx.registerClass(keel::move(rs));
}

} // namespace detail
} // namespace numkit::math
