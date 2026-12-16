#include "math_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/format.h>
#include <keel/ref.h>

#include <numkit/math.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/fn_handle.hpp>

namespace numkit::math {

namespace {

struct BsxfunOpEntry {
    keel::StringRef name;
    Value (*fn)(const Value &, const Value &, keel::Allocator *);
};

constexpr BsxfunOpEntry kBsxfunOps[] = {
    {"plus", &plus},
    {"minus", &minus},
    {"times", &times},
    {"rdivide", &rdivide},
    {"ldivide", &ldivide},
    {"power", &power},
    {"eq", &eq},
    {"ne", &ne},
    {"lt", &lt},
    {"le", &le},
    {"gt", &gt},
    {"ge", &ge},
    {"and", &logical_and},
    {"or", &logical_or},
    {"xor", &logical_xor},
    {"max", static_cast<Value (*)(const Value &, const Value &, keel::Allocator *)>(&max)},
    {"min", static_cast<Value (*)(const Value &, const Value &, keel::Allocator *)>(&min)},
    {"atan2", &atan2},
    {"hypot", &hypot},
    {"mod", &mod},
    {"rem", &rem},
};

void dispatchColon(keel::ArrayRef<Value> args, keel::usize nargout,
                   keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2u, 3u, "colon");
    argcheck::checkNargout(nargout, 1u, "colon");
    const keel::usize idx = keel::find_if(args, [](const Value &v) { return v.isObject(); });
    if (idx < args.size() && ctx.engine) {
        if (const BuiltinClass *cls = ctx.engine->findClass(objects::classNameRef(args[idx]))) {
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
        if (const BuiltinClass *cls = ctx.engine->findClass(objects::classNameRef(tail[idx]))) {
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
        if (const BuiltinClass *cls = ctx.engine->findClass(objects::classNameRef(args[0]))) {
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
        if (const BuiltinClass *cls = ctx.engine->findClass(objects::classNameRef(args[0]))) {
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
    if (!fn.isFuncHandle()) {
        throw Error("bsxfun: first argument must be a function handle",
                    0, 0, "bsxfun", "", "numkit:bsxfun:notFunctionHandle");
    }
    const keel::StringRef name = fn_handle::nameRef(fn);
    if (!name.empty() && name[0] != '@') {
        const keel::ArrayRef<BsxfunOpEntry> entries(kBsxfunOps);
        const keel::usize idx = keel::find_if(entries, [name](const BsxfunOpEntry &e) {
            return name == e.name;
        });
        if (idx < entries.size()) {
            return entries[idx].fn(a, b, mr);
        }
    }

    Dims outD;
    validateBroadcastDimsOrThrow(a, b, outD, "bsxfun");
    if (outD.numel() == 0u) {
        return createForDims(outD, (a.isLogical() && b.isLogical()) ? ValueType::LOGICAL : ValueType::DOUBLE, mr);
    }

    PluginContext::requireContext(pctx, "bsxfun", mr);

    Value res;
    keel::f64 *outData = nullptr;
    keel::u8 *outLog = nullptr;
    keel::c64 *outCx = nullptr;
    keel::f32 *outF32 = nullptr;
    keel::c32 *outC32 = nullptr;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool aLog = a.isLogical();
    const bool bLog = b.isLogical();
    const bool aSingle = (a.type() == ValueType::SINGLE || a.type() == ValueType::COMPLEX_SINGLE);
    const bool bSingle = (b.type() == ValueType::SINGLE || b.type() == ValueType::COMPLEX_SINGLE);
    const keel::ArrayRef<keel::f64> av = (!aLog && !a.isComplex()) ? coerce::viewDouble(a, scratch) : keel::ArrayRef<keel::f64>{};
    const keel::ArrayRef<keel::f64> bv = (!bLog && !b.isComplex()) ? coerce::viewDouble(b, scratch) : keel::ArrayRef<keel::f64>{};
    const keel::ArrayRef<keel::c64> acv = (!aLog && a.isComplex()) ? coerce::viewComplex(a, scratch) : keel::ArrayRef<keel::c64>{};
    const keel::ArrayRef<keel::c64> bcv = (!bLog && b.isComplex()) ? coerce::viewComplex(b, scratch) : keel::ArrayRef<keel::c64>{};

    numkit::forEachBroadcastND(a.dims(), b.dims(), outD, [&](keel::usize outIdx, keel::usize ia, keel::usize ib) {
        Value elemA = aLog
            ? Value::logicalScalar(a.logicalSpan().data()[ia] != 0u, mr)
            : (a.isComplex()
                   ? (aSingle ? Value::complexSingleScalar(keel::as<keel::f32>(acv[ia].real()),
                                                           keel::as<keel::f32>(acv[ia].imag()), mr)
                              : Value::complexScalar(acv[ia], mr))
                   : numkit::coerce::narrowDoubleToSingleIf(Value::scalar(av[ia], mr), aSingle, mr));
        Value elemB = bLog
            ? Value::logicalScalar(b.logicalSpan().data()[ib] != 0u, mr)
            : (b.isComplex()
                   ? (bSingle ? Value::complexSingleScalar(keel::as<keel::f32>(bcv[ib].real()),
                                                           keel::as<keel::f32>(bcv[ib].imag()), mr)
                              : Value::complexScalar(bcv[ib], mr))
                   : numkit::coerce::narrowDoubleToSingleIf(Value::scalar(bv[ib], mr), bSingle, mr));
        Value argsArr[2] = {elemA, elemB};
        Value callOut = pctx->callFunctionHandle(fn, keel::ArrayRef<Value>(argsArr, 2u));
        if (callOut.numel() != 1u) {
            throw Error("bsxfun: function must return scalar values",
                        0, 0, "bsxfun", "", "numkit:bsxfun:nonScalarReturn");
        }
        if (outIdx == 0u) {
            if (callOut.isLogical()) {
                res = createForDims(outD, ValueType::LOGICAL, mr);
                outLog = res.logicalSpanMut().data();
            } else if (callOut.isComplex()) {
                if (callOut.type() == ValueType::COMPLEX_SINGLE) {
                    res = createForDims(outD, ValueType::COMPLEX_SINGLE, mr);
                    outC32 = res.dataMut<keel::c32>();
                } else {
                    res = createForDims(outD, ValueType::COMPLEX, mr);
                    outCx = res.dataMut<keel::c64>();
                }
            } else if (callOut.type() == ValueType::SINGLE) {
                res = createForDims(outD, ValueType::SINGLE, mr);
                outF32 = res.dataMut<keel::f32>();
            } else {
                res = createForDims(outD, ValueType::DOUBLE, mr);
                outData = res.dataMut<keel::f64>();
            }
        }
        if (outLog != nullptr) {
            outLog[outIdx] = keel::as<keel::u8>(callOut.toScalar() != 0.0);
        } else if (outCx != nullptr) {
            outCx[outIdx] = coerce::toComplex(callOut);
        } else if (outC32 != nullptr) {
            const keel::c64 z = coerce::toComplex(callOut);
            outC32[outIdx] = keel::c32(keel::as<keel::f32>(z.real()), keel::as<keel::f32>(z.imag()));
        } else if (outF32 != nullptr) {
            outF32[outIdx] = keel::as<keel::f32>(callOut.toScalar());
        } else if (callOut.isComplex()) {
            Value promoted = createForDims(outD, ValueType::COMPLEX, mr);
            keel::c64 *pCx = promoted.dataMut<keel::c64>();
            keel::transform(keel::ArrayRef<keel::f64>(outData, outIdx),
                            [](keel::f64 v) { return keel::c64(v, 0.0); },
                            keel::MutArrayRef<keel::c64>(pCx, outIdx));
            res = keel::move(promoted);
            outData = nullptr;
            outCx = res.dataMut<keel::c64>();
            outCx[outIdx] = coerce::toComplex(callOut);
        } else {
            outData[outIdx] = callOut.toScalar();
        }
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
    ctx.registerBinaryOpFn("+",   &plus);
    ctx.registerBinaryOpFn("-",   &minus);
    ctx.registerBinaryOpFn(".*",  &times);
    ctx.registerBinaryOpFn("./",  &rdivide);
    ctx.registerBinaryOpFn(".\\", &ldivide);
    ctx.registerBinaryOpFn(".^",  &elementPower);
    ctx.registerBinaryOpFn("==",  &eq);
    ctx.registerBinaryOpFn("~=",  &ne);
    ctx.registerBinaryOpFn("<",   &lt);
    ctx.registerBinaryOpFn(">",   &gt);
    ctx.registerBinaryOpFn("<=",  &le);
    ctx.registerBinaryOpFn(">=",  &ge);
    ctx.registerBinaryOpFn("&",   &logical_and);
    ctx.registerBinaryOpFn("|",   &logical_or);

    ctx.registerUnaryOpFn("-",  &uminus);
    ctx.registerUnaryOpFn("+",  &uplus);
    ctx.registerUnaryOpFn("~",  &logical_not);
    ctx.registerUnaryOpFn("'",  &ctranspose);
    ctx.registerUnaryOpFn(".'", &transposeNC);
}

void registerMathHelpers(PluginContext &ctx)
{
    registerArrayDispatch(ctx);
    registerBaseOperators(ctx);
    registerInterpolantClasses(ctx);
}

} // namespace detail

} // namespace numkit::math
