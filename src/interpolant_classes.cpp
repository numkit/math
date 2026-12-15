#include "math_internal.hpp"
#include "interpolant_internal.hpp"
#include <numkit/value/object.hpp>

namespace numkit::math::detail {

namespace {

keel::Allocator *allocOf(CallContext &ctx) noexcept
{
    return ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
}

void attachDefaultPropAccessors(BuiltinClass &cls)
{
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &) -> bool {
        if (!self.isObject() || !numkit::objects::stateConst(self)) return false;
        const Value *found = mi_findProp(numkit::objects::stateConst(self)->props, name);
        if (!found) return false;
        out = *found;
        return true;
    };
    cls.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &ctx) -> bool {
        if (!self.isObject() || !numkit::objects::stateMut(self)) return false;
        keel::Allocator *a = allocOf(ctx);
        numkit::objects::stateMut(self)->props.put(keel::String(name, a), val);
        return true;
    };
}

} // namespace

void registerInterpolantClasses(PluginContext &ctx)
{
    keel::Allocator *clsAlloc = ctx.allocator() ? ctx.allocator() : keel::default_allocator();

    BuiltinClass gi;
    gi.name = keel::String("griddedInterpolant", clsAlloc);
    gi.propNames.push_back(keel::String("GridVectors", clsAlloc));
    gi.propNames.push_back(keel::String("Values", clsAlloc));
    gi.propNames.push_back(keel::String("Method", clsAlloc));
    gi.propNames.push_back(keel::String("ExtrapolationMethod", clsAlloc));
    attachDefaultPropAccessors(gi);
    gi.construct = [](keel::ArrayRef<Value> args, CallContext &c) -> Value {
        return mi_giConstruct(args, allocOf(c));
    };
    gi.subsref = [](Value &self, keel::ArrayRef<Value> args, keel::usize,
                    keel::MutArrayRef<Value> outs, CallContext &c) {
        if (!outs.empty()) outs[0] = mi_giEval(self, args, allocOf(c));
    };
    ctx.registerClass(keel::move(gi));

    BuiltinClass si;
    si.name = keel::String("scatteredInterpolant", clsAlloc);
    si.propNames.push_back(keel::String("Points", clsAlloc));
    si.propNames.push_back(keel::String("Values", clsAlloc));
    si.propNames.push_back(keel::String("Method", clsAlloc));
    si.propNames.push_back(keel::String("ExtrapolationMethod", clsAlloc));
    attachDefaultPropAccessors(si);
    si.construct = [](keel::ArrayRef<Value> args, CallContext &c) -> Value {
        return mi_siConstruct(args, allocOf(c));
    };
    si.subsref = [](Value &self, keel::ArrayRef<Value> args, keel::usize,
                    keel::MutArrayRef<Value> outs, CallContext &c) {
        if (!outs.empty()) outs[0] = mi_siEval(self, args, allocOf(c));
    };
    ctx.registerClass(keel::move(si));
}

} // namespace numkit::math::detail
