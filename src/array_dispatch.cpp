#include "math_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/format.h>

#include <numkit/math.hpp>
#include <numkit/sys/datafun.hpp>
#include <numkit/sys/elfun.hpp>
#include <numkit/sys/ops.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/sys/rng.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>

namespace numkit::math {

namespace {

struct BsxfunOpEntry {
    const char *name;
    Value (*fn)(const Value &, const Value &, keel::Allocator *);
};

constexpr BsxfunOpEntry kBsxfunOps[] = {
    {"plus", &sys::plus},
    {"minus", &sys::minus},
    {"times", &sys::times},
    {"rdivide", &sys::rdivide},
    {"ldivide", &sys::ldivide},
    {"power", &sys::power},
    {"eq", &sys::eq},
    {"ne", &sys::ne},
    {"lt", &sys::lt},
    {"le", &sys::le},
    {"gt", &sys::gt},
    {"ge", &sys::ge},
    {"and", &sys::logical_and},
    {"or", &sys::logical_or},
    {"xor", &sys::logical_xor},
    {"max", static_cast<Value (*)(const Value &, const Value &, keel::Allocator *)>(&sys::max)},
    {"min", static_cast<Value (*)(const Value &, const Value &, keel::Allocator *)>(&sys::min)},
    {"atan2", &sys::atan2},
    {"hypot", &sys::hypot},
    {"mod", &sys::mod},
    {"rem", &sys::rem},
};

void dispatchColon(keel::ArrayRef<Value> args, keel::usize nargout,
                   keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2u, 3u, "colon");
    argcheck::checkNargout(nargout, 1u, "colon");
    const keel::usize idx = keel::find_if(args, [](const Value &v) { return v.isObject(); });
    if (idx < args.size() && ctx.engine) {
        if (const BuiltinClass *cls = ctx.engine->findClass(args[idx].objectClassNameRef())) {
            if (const ObjectMethod *op = cls->ops.get("colon")) {
                Value self = args[idx];
                (*op)(self, args, 1u, outs, ctx);
                return;
            }
        }
    }
    if (!outs.empty()) {
        outs[0] = numkit::math::colon(args, ctx.engine ? ctx.engine->allocator() : nullptr);
    }
}

void dispatchCat(keel::ArrayRef<Value> args, keel::usize nargout,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2u, "cat");
    argcheck::checkNargout(nargout, 1u, "cat");
    const keel::ArrayRef<Value> tail = args.slice(1u);
    const keel::usize idx = keel::find_if(tail, [](const Value &v) { return v.isObject(); });
    if (idx < tail.size() && ctx.engine) {
        if (const BuiltinClass *cls = ctx.engine->findClass(tail[idx].objectClassNameRef())) {
            if (const ObjectMethod *op = cls->ops.get("cat")) {
                Value self = tail[idx];
                (*op)(self, args, nargout, outs, ctx);
                return;
            }
        }
    }
    if (!outs.empty()) {
        outs[0] = numkit::math::cat(args, ctx.engine ? ctx.engine->allocator() : nullptr);
    }
}

void dispatchHorzcat(keel::ArrayRef<Value> args, keel::usize nargout,
                     keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargout(nargout, 1u, "horzcat");
    if (!args.empty() && args[0].isObject() && ctx.engine) {
        if (const BuiltinClass *cls = ctx.engine->findClass(args[0].objectClassNameRef())) {
            if (const ObjectMethod *op = cls->ops.get("horzcat")) {
                Value lhs = args[0];
                (*op)(lhs, args.slice(1u), nargout, outs, ctx);
                return;
            }
        }
    }
    if (!outs.empty()) {
        outs[0] = numkit::math::horzcat(args, ctx.engine ? ctx.engine->allocator() : nullptr);
    }
}

void dispatchVertcat(keel::ArrayRef<Value> args, keel::usize nargout,
                     keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargout(nargout, 1u, "vertcat");
    if (!args.empty() && args[0].isObject() && ctx.engine) {
        if (const BuiltinClass *cls = ctx.engine->findClass(args[0].objectClassNameRef())) {
            if (const ObjectMethod *op = cls->ops.get("vertcat")) {
                Value lhs = args[0];
                (*op)(lhs, args.slice(1u), nargout, outs, ctx);
                return;
            }
        }
    }
    if (!outs.empty()) {
        outs[0] = numkit::math::vertcat(args, ctx.engine ? ctx.engine->allocator() : nullptr);
    }
}

} // namespace

Value bsxfun(keel::StringRef op, const Value &a, const Value &b, keel::Allocator *mr)
{
    const keel::StringRef cleanOp = (!op.empty() && op[0] == '@') ? op.substr(1u) : op;
    const keel::ArrayRef<BsxfunOpEntry> entries(kBsxfunOps);
    const keel::usize idx = keel::find_if(entries, [cleanOp](const BsxfunOpEntry &e) {
        return cleanOp == e.name;
    });
    if (idx < entries.size()) {
        return entries[idx].fn(a, b, mr);
    }
    throw Error(keel::format("bsxfun: unsupported function '{}'", op),
                0, 0, "bsxfun", "", "numkit:bsxfun:unsupported");
}

Value bsxfun(const Value &fn, const Value &a, const Value &b, PluginContext *pctx, keel::Allocator *mr)
{
    if (fn.isFuncHandle()) {
        const keel::StringRef name = fn.funcHandleNameRef();
        if (!name.empty() && name[0] != '@') {
            try {
                return bsxfun(name, a, b, mr);
            } catch (...) {
            }
        }
    } else if (fn.isText()) {
        try {
            return bsxfun(fn.asStringRef(), a, b, mr);
        } catch (...) {
        }
    }

    if (a.isEmpty() || b.isEmpty()) return Value::Empty;

    const keel::usize ar = a.dims().rows(), ac = a.dims().cols();
    const keel::usize br = b.dims().rows(), bc = b.dims().cols();
    if ((ar != br && ar != 1u && br != 1u) || (ac != bc && ac != 1u && bc != 1u)) {
        throw Error("bsxfun: non-singleton dimensions must match",
                    0, 0, "bsxfun", "", "numkit:bsxfun:dimMismatch");
    }

    PluginContext::requireContext(pctx, "bsxfun", mr);

    const keel::usize outR = keel::max(ar, br);
    const keel::usize outC = keel::max(ac, bc);
    const keel::usize total = outR * outC;
    Value res;
    keel::f64 *outData = nullptr;
    keel::u8 *outLog = nullptr;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> av = a.isLogical() ? keel::ArrayRef<keel::f64>{} : a.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> bv = b.isLogical() ? keel::ArrayRef<keel::f64>{} : b.viewDouble(scratch);

    keel::Array<keel::usize> linIdx(total, scratch.allocator());
    keel::iota(linIdx, keel::usize{0});
    keel::for_each(linIdx, [&](keel::usize idx) {
        const keel::usize r = idx % outR;
        const keel::usize c = idx / outR;
        const keel::usize arIdx = (ar == 1u) ? 0u : r;
        const keel::usize acIdx = (ac == 1u) ? 0u : c;
        const keel::usize brIdx = (br == 1u) ? 0u : r;
        const keel::usize bcIdx = (bc == 1u) ? 0u : c;
        Value elemA = a.isLogical()
            ? Value::logicalScalar(a.logicalData()[acIdx * ar + arIdx] != 0u, mr)
            : Value::scalar(av[acIdx * ar + arIdx], mr);
        Value elemB = b.isLogical()
            ? Value::logicalScalar(b.logicalData()[bcIdx * br + brIdx] != 0u, mr)
            : Value::scalar(bv[bcIdx * br + brIdx], mr);
        Value argsArr[2] = {elemA, elemB};
        Value callOut = pctx->callFunctionHandle(fn, keel::ArrayRef<Value>(argsArr, 2u));
        if (idx == 0u) {
            if (callOut.isLogical()) {
                res = Value::matrix(outR, outC, ValueType::LOGICAL, mr);
                outLog = res.logicalDataMut();
            } else {
                res = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
                outData = res.doubleDataMut();
            }
        }
        if (outLog != nullptr) outLog[c * outR + r] = keel::as<keel::u8>(callOut.toScalar() != 0.0);
        else outData[c * outR + r] = callOut.toScalar();
    });
    return res;
}

namespace detail {

void registerArrayDispatch(PluginContext &ctx)
{
    ctx.registerFunction("", "cat", &dispatchCat);
    ctx.registerFunction("", "colon", &dispatchColon);
    ctx.registerFunction("", "horzcat", &dispatchHorzcat);
    ctx.registerFunction("", "vertcat", &dispatchVertcat);
}

void registerBaseOperators(PluginContext &ctx)
{
    ctx.registerBinaryOpFn("+",  &sys::plus);
    ctx.registerBinaryOpFn("-",  &sys::minus);
    ctx.registerBinaryOpFn(".*", &sys::times);
    ctx.registerBinaryOpFn("./", &sys::rdivide);
    ctx.registerBinaryOpFn(".^", &sys::elementPower);
    ctx.registerBinaryOpFn("==", &sys::eq);
    ctx.registerBinaryOpFn("~=", &sys::ne);
    ctx.registerBinaryOpFn("<",  &sys::lt);
    ctx.registerBinaryOpFn(">",  &sys::gt);
    ctx.registerBinaryOpFn("<=", &sys::le);
    ctx.registerBinaryOpFn(">=", &sys::ge);
    ctx.registerBinaryOpFn("&",  &sys::logical_and);
    ctx.registerBinaryOpFn("|",  &sys::logical_or);

    ctx.registerUnaryOpFn("-",  &sys::uminus);
    ctx.registerUnaryOpFn("+",  &sys::uplus);
    ctx.registerUnaryOpFn("~",  &sys::logical_not);
    ctx.registerUnaryOpFn("'",  &sys::ctranspose);
    ctx.registerUnaryOpFn(".'", &sys::transposeNC);
}

void registerMathHelpers(PluginContext &ctx)
{
    registerArrayDispatch(ctx);
    registerBaseOperators(ctx);
    registerEmbeddedMath(ctx);
    sys::registerRandStreamClass(ctx);
}

} // namespace detail

} // namespace numkit::math
