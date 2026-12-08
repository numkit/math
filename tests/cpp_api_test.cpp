#include <cmath>

#include <gtest/gtest.h>

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/math.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/error.hpp>

namespace {

using namespace numkit;

struct MockMathContext final : PluginContext {
    struct Rec { keel::String name; BuiltinFn fn; };
    keel::Array<Rec> funcs;

    keel::Allocator *allocator() const noexcept override { return nullptr; }
    void registerFunction(keel::StringRef, keel::StringRef name, BuiltinFn fn) override {
        funcs.push_back(Rec{keel::String(name), fn});
    }
    void registerFunction(keel::StringRef name, BuiltinFn fn) override {
        funcs.push_back(Rec{keel::String(name), fn});
    }
    void registerHostCallback(keel::StringRef, keel::StringRef, HostCallbackFn,
                              OpaqueFnPtr, void *) override {}
    sys::RngContext &rng() override { throw Error("unused", 0, 0, "mock", "", "numkit:mock:unused"); }
    FsContext::ResolvedPath resolvePath(keel::StringRef) const override { return {}; }

    Value callFunctionHandle(const Value &handle, keel::ArrayRef<Value> args, Environment *) override {
        const keel::StringRef tag = handle.isFuncHandle() ? handle.funcHandleNameRef() : handle.toString();
        const Value &x = args[0];
        if (tag == "sq") {
            Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE);
            for (keel::usize i = 0u; i < x.numel(); ++i) {
                const keel::f64 v = x.doubleData()[i];
                out.doubleDataMut()[i] = v * v;
            }
            return out;
        }
        if (tag == "sum") {
            keel::f64 s = 0.0;
            for (keel::usize i = 0u; i < x.numel(); ++i) s += x.doubleData()[i];
            return Value::scalar(s);
        }
        if (tag == "prod_xy") {
            const Value &y = args[1];
            Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE);
            for (keel::usize i = 0u; i < x.numel(); ++i)
                out.doubleDataMut()[i] = x.doubleData()[i] * y.doubleData()[i];
            return out;
        }
        throw Error("mock: unknown callback", 0, 0, "mock", "", "numkit:mock:badHandle");
    }

    keel::Array<Value> callFunctionHandleMulti(const Value &handle, keel::ArrayRef<Value> args,
                                               keel::usize, Environment *env) override {
        keel::Array<Value> out(1);
        out[0] = callFunctionHandle(handle, args, env);
        return out;
    }

    const Rec *findFn(const char *n) const {
        for (keel::usize i = 0u; i < funcs.size(); ++i) {
            if (funcs[i].name == n) return &funcs[i];
        }
        return nullptr;
    }
};

TEST(MathCppApiTest, InstallRegistersAllAppliedMathBuiltins)
{
    MockMathContext ctx;
    math::install(ctx);
    EXPECT_EQ(ctx.funcs.size(), 104u);
    EXPECT_NE(ctx.findFn("roots"), nullptr);
    EXPECT_NE(ctx.findFn("interp1"), nullptr);
    EXPECT_NE(ctx.findFn("__gk15_nodes"), nullptr);
    EXPECT_NE(ctx.findFn("inpolygon"), nullptr);
    EXPECT_NE(ctx.findFn("besselj"), nullptr);
    EXPECT_NE(ctx.findFn("lambertw"), nullptr);
    EXPECT_NE(ctx.findFn("symrcm"), nullptr);
    EXPECT_NE(ctx.findFn("union"), nullptr);
    EXPECT_NE(ctx.findFn("histcounts2"), nullptr);
    EXPECT_NE(ctx.findFn("splitapply"), nullptr);
    EXPECT_NE(ctx.findFn("vec2ind"), nullptr);
    EXPECT_NE(ctx.findFn("dist"), nullptr);
}

TEST(MathCppApiTest, PolyAndInterpApis)
{
    Value r = Value::matrix(1u, 2u, ValueType::DOUBLE);
    r.doubleDataMut()[0] = 1.0;
    r.doubleDataMut()[1] = 2.0;
    Value c = math::poly(r);
    EXPECT_EQ(c.numel(), 3u);
    EXPECT_NEAR(c.doubleData()[0], 1.0, 1e-12);
    EXPECT_NEAR(c.doubleData()[1], -3.0, 1e-12);
    EXPECT_NEAR(c.doubleData()[2], 2.0, 1e-12);

    Value rt = math::roots(c);
    EXPECT_EQ(rt.numel(), 2u);
    EXPECT_NEAR(rt.doubleData()[0], 2.0, 1e-10);
    EXPECT_NEAR(rt.doubleData()[1], 1.0, 1e-10);

    Value px = Value::matrix(1u, 4u, ValueType::DOUBLE);
    Value py = Value::matrix(1u, 4u, ValueType::DOUBLE);
    for (keel::usize i = 0u; i < 4u; ++i) {
        px.doubleDataMut()[i] = keel::as<keel::f64>(i);
        py.doubleDataMut()[i] = 2.0 * keel::as<keel::f64>(i) + 1.0;
    }
    auto [pFit, S, mu] = math::polyfit<3>(px, py, Value::scalar(1.0));
    EXPECT_EQ(pFit.numel(), 2u);
    EXPECT_NEAR(pFit.doubleData()[0], 2.0 * std::sqrt(5.0 / 3.0), 1.0); // scaled mu form
    EXPECT_EQ(mu.numel(), 2u);
    (void)S;

    auto [yEval, delta] = math::polyval<2>(pFit, Value::scalar(1.5), S, mu);
    EXPECT_NEAR(yEval.toScalar(), 4.0, 1e-12);
    (void)delta;

    Value xq = Value::scalar(1.5);
    Value yq = math::interp1(px, py, {xq});
    EXPECT_NEAR(yq.toScalar(), 4.0, 1e-12);
    Value ySpline = math::spline(px, py, xq);
    EXPECT_NEAR(ySpline.toScalar(), 4.0, 1e-10);
    Value yPchip = math::pchip(px, py, xq);
    EXPECT_NEAR(yPchip.toScalar(), 4.0, 1e-10);
}

TEST(MathCppApiTest, QuadAndGeomApis)
{
    Value y = Value::matrix(1u, 4u, ValueType::DOUBLE);
    y.doubleDataMut()[0] = 0.0;
    y.doubleDataMut()[1] = 1.0;
    y.doubleDataMut()[2] = 4.0;
    y.doubleDataMut()[3] = 9.0;
    Value tr = math::trapz(y);
    EXPECT_NEAR(tr.toScalar(), 9.5, 1e-12);

    MockMathContext ctx;
    Value fn = Value::funcHandle("sq");
    auto [q1, err1] = math::quadgk<2>(fn, Value::scalar(0.0), Value::scalar(3.0), {}, &ctx);
    EXPECT_NEAR(q1.toScalar(), 9.0, 1e-8);
    EXPECT_LT(err1.toScalar(), 1e-6);

    Value fn2 = Value::funcHandle("prod_xy");
    Value q2 = math::integral2(fn2, Value::scalar(0.0), Value::scalar(2.0),
                               Value::scalar(0.0), Value::scalar(3.0), {}, &ctx);
    EXPECT_NEAR(q2.toScalar(), 9.0, 1e-8);

    Value xv = Value::matrix(1u, 4u, ValueType::DOUBLE);
    Value yv = Value::matrix(1u, 4u, ValueType::DOUBLE);
    xv.doubleDataMut()[0] = 0.0; yv.doubleDataMut()[0] = 0.0;
    xv.doubleDataMut()[1] = 2.0; yv.doubleDataMut()[1] = 0.0;
    xv.doubleDataMut()[2] = 2.0; yv.doubleDataMut()[2] = 2.0;
    xv.doubleDataMut()[3] = 0.0; yv.doubleDataMut()[3] = 2.0;
    EXPECT_NEAR(math::polyarea(xv, yv).toScalar(), 4.0, 1e-12);

    auto [in, on] = math::inpolygon<2>(Value::scalar(1.0), Value::scalar(1.0), xv, yv);
    EXPECT_TRUE(in.toBool());
    EXPECT_FALSE(on.toBool());
}

TEST(MathCppApiTest, SpecfunAndCombinatoricsApis)
{
    EXPECT_NEAR(math::gamma(Value::scalar(5.0)).toScalar(), 24.0, 1e-12);
    EXPECT_NEAR(math::erf(Value::scalar(0.0)).toScalar(), 0.0, 1e-15);
    EXPECT_NEAR(math::erfcinv(math::erfc(Value::scalar(0.7))).toScalar(), 0.7, 1e-11);
    EXPECT_NEAR(math::heaviside(Value::scalar(0.0)).toScalar(), 0.5, 1e-12);
    EXPECT_NEAR(math::sinint(Value::scalar(1.0)).toScalar(), 0.946083070367183, 1e-10);
    EXPECT_NEAR(math::cosint(Value::scalar(1.0)).toScalar(), 0.337403922900968, 1e-10);
    EXPECT_NEAR(math::lambertw(Value::scalar(0.0)).toScalar(), 0.0, 1e-12);

    EXPECT_NEAR(math::factorial(Value::scalar(5.0)).toScalar(), 120.0, 1e-12);
    auto [g, u, v] = math::gcd<3>(Value::scalar(48.0), Value::scalar(18.0));
    EXPECT_NEAR(g.toScalar(), 6.0, 1e-12);
    EXPECT_NEAR(48.0 * u.toScalar() + 18.0 * v.toScalar(), 6.0, 1e-12);
    EXPECT_EQ(math::primes(Value::scalar(10.0)).numel(), 4u);

    Value emp = Value::matrix(0u, 0u, ValueType::DOUBLE);
    EXPECT_TRUE(math::besselj(Value::scalar(0.0), emp).isEmpty());
    EXPECT_TRUE(math::gammainc(emp, Value::scalar(1.0)).isEmpty());
    EXPECT_TRUE(math::betainc(emp, Value::scalar(1.0), Value::scalar(1.0)).isEmpty());
    EXPECT_TRUE(math::gcd(Value::scalar(0.0), emp).isEmpty());
    EXPECT_TRUE(math::lcm(Value::scalar(1.0), emp).isEmpty());
}

TEST(MathCppApiTest, SetsHistGroupApis)
{
    Value a = Value::matrix(1u, 5u, ValueType::DOUBLE);
    a.doubleDataMut()[0] = 3.0;
    a.doubleDataMut()[1] = 1.0;
    a.doubleDataMut()[2] = 2.0;
    a.doubleDataMut()[3] = 1.0;
    a.doubleDataMut()[4] = 3.0;
    auto [u, ia, ic] = math::unique<3>(a);
    EXPECT_EQ(u.numel(), 3u);
    EXPECT_NEAR(u.doubleData()[0], 1.0, 1e-12);
    EXPECT_EQ(ia.numel(), 3u);
    EXPECT_EQ(ic.numel(), 5u);

    math::HistBinSpec spec;
    spec.method = math::HistBinMethod::Integers;
    Value edges = math::histcountsAutoEdges(a, spec);
    Value counts = math::histcounts(a, edges, math::HistNorm::Count);
    EXPECT_EQ(counts.numel(), 3u);
    EXPECT_NEAR(counts.doubleData()[0], 2.0, 1e-12);
    EXPECT_NEAR(counts.doubleData()[1], 1.0, 1e-12);
    EXPECT_NEAR(counts.doubleData()[2], 2.0, 1e-12);

    MockMathContext ctx;
    Value gx = Value::matrix(4u, 1u, ValueType::DOUBLE);
    Value G = Value::matrix(4u, 1u, ValueType::DOUBLE);
    gx.doubleDataMut()[0] = 10.0; G.doubleDataMut()[0] = 1.0;
    gx.doubleDataMut()[1] = 20.0; G.doubleDataMut()[1] = 1.0;
    gx.doubleDataMut()[2] = 3.0;  G.doubleDataMut()[2] = 2.0;
    gx.doubleDataMut()[3] = 4.0;  G.doubleDataMut()[3] = 2.0;
    Value fnSum = Value::funcHandle("sum");
    Value spArgs[2] = {gx, G};
    Value spOut = math::splitapply(fnSum, keel::ArrayRef<Value>(spArgs, 2u), &ctx);
    EXPECT_EQ(spOut.numel(), 2u);
    EXPECT_NEAR(spOut.doubleData()[0], 30.0, 1e-12);
    EXPECT_NEAR(spOut.doubleData()[1], 7.0, 1e-12);

    Value P = Value::matrix(2u, 2u, ValueType::DOUBLE);
    P.doubleDataMut()[0] = 0.0; P.doubleDataMut()[1] = 0.0;
    P.doubleDataMut()[2] = 3.0; P.doubleDataMut()[3] = 4.0;
    Value D = math::dist(P);
    EXPECT_EQ(D.dims().rows(), 2u);
    EXPECT_NEAR(D.doubleData()[2], 5.0, 1e-12);
}

} // namespace
