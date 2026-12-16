// src/randstream_payload.hpp
//
// Shared RandStream native payload and stream-argument helper for RNG ops
// and RandStream class registration.
#pragma once

#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>

#include <numkit/sys/rng_context.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>

namespace numkit::math::detail {

struct RandStreamPayload : numkit::NativePayload {
    RngContext rng;
    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override {
        return keel::make_arc_in<RandStreamPayload>(alloc, *this);
    }
};

inline RngContext &resolveRngAndStripStream(keel::ArrayRef<Value> &opts,
                                            RngContext *fallback,
                                            keel::StringRef fn)
{
    if (!opts.empty() && opts[0].isObject() && numkit::objects::classNameRef(opts[0]) == "RandStream") {
        const ObjectState *st = numkit::objects::stateConst(opts[0]);
        opts = opts.slice(1);
        if (st && st->native) {
            if (auto *p = dynamic_cast<RandStreamPayload *>(st->native.get()))
                return p->rng;
        }
    }
    if (!fallback) {
        throw Error(keel::format("{}: null RngContext", fn),
                    0, 0, fn, "", keel::format_small<96>("numkit:{}:nullRng", fn));
    }
    return *fallback;
}

} // namespace numkit::math::detail
