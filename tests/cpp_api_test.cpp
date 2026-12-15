#include <cmath>
#include <initializer_list>

#include <gtest/gtest.h>

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/array.h>

#include <numkit/math.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>

namespace {

using namespace numkit;

Value makeRowVec(std::initializer_list<double> vals)
{
    Value v = Value::matrix(1u, vals.size(), ValueType::DOUBLE);
    double *dst = v.dataMut<keel::f64>();
    keel::usize i = 0u;
    for (double x : vals) dst[i++] = x;
    return v;
}

struct MockMathContext final : PluginContext {
    struct Rec { keel::String name; BuiltinFn fn; };
    keel::Array<Rec> funcs;
    keel::Array<keel::String> binOps;
    keel::Array<keel::String> unOps;
    keel::Array<keel::String> mSources;
    keel::Array<keel::String> classSources;
    keel::Array<BuiltinClass> classes;
    sys::RngContext rngState;

    keel::Allocator *allocator() const noexcept override { return nullptr; }
    void registerFunction(keel::StringRef, keel::StringRef name, BuiltinFn fn) override {
        funcs.push_back(Rec{keel::String(name), fn});
    }
    void registerFunction(keel::StringRef name, BuiltinFn fn) override {
        funcs.push_back(Rec{keel::String(name), fn});
    }
    void registerHostCallback(keel::StringRef, keel::StringRef, HostCallbackFn,
                              OpaqueFnPtr, void *) override {}
    void registerBinaryOpFn(keel::StringRef op, BinaryOpFn) override {
        binOps.push_back(keel::String(op));
    }
    void registerUnaryOpFn(keel::StringRef op, UnaryOpFn) override {
        unOps.push_back(keel::String(op));
    }
    void registerBuiltinMSource(keel::StringRef src) override {
        mSources.push_back(keel::String(src));
    }
    void registerBuiltinClassSource(keel::StringRef src) override {
        classSources.push_back(keel::String(src));
    }
    void registerClass(BuiltinClass cls) override {
        classes.push_back(keel::move(cls));
    }
    const BuiltinClass *findClass(keel::StringRef name) const override {
        for (keel::usize i = 0u; i < classes.size(); ++i) {
            if (classes[i].name == name) return &classes[i];
        }
        return nullptr;
    }
    sys::RngContext &rng() override { return rngState; }
    FsContext::ResolvedPath resolvePath(keel::StringRef) const override { return {}; }

    Value callFunctionHandle(const Value &handle, keel::ArrayRef<Value> args, Environment *) override {
        const keel::StringRef tag = handle.isFuncHandle() ? fn_handle::nameRef(handle) : handle.toString();
        const Value &x = args[0];
        if (tag == "sq") {
            Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE);
            for (keel::usize i = 0u; i < x.numel(); ++i) {
                const keel::f64 v = x.data<keel::f64>()[i];
                out.dataMut<keel::f64>()[i] = v * v;
            }
            return out;
        }
        if (tag == "sum") {
            keel::f64 s = 0.0;
            for (keel::usize i = 0u; i < x.numel(); ++i) s += x.data<keel::f64>()[i];
            return Value::scalar(s);
        }
        if (tag == "prod_xy") {
            const Value &y = args[1];
            Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE);
            for (keel::usize i = 0u; i < x.numel(); ++i)
                out.dataMut<keel::f64>()[i] = x.data<keel::f64>()[i] * y.data<keel::f64>()[i];
            return out;
        }
        if (tag == "custom_add_sq") {
            const keel::f64 a = args[0].toScalar();
            const keel::f64 b = args[1].toScalar();
            return Value::scalar(a + b * b);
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
    EXPECT_EQ(ctx.funcs.size(), 364u);
    EXPECT_NE(ctx.findFn("missing"), nullptr);
    EXPECT_NE(ctx.findFn("rectint"), nullptr);
    EXPECT_EQ(ctx.binOps.size(), 14u);
    EXPECT_EQ(ctx.unOps.size(), 5u);
    EXPECT_EQ(ctx.mSources.size(), 0u);
    EXPECT_EQ(ctx.classSources.size(), 0u);
    EXPECT_NE(ctx.findClass("RandStream"), nullptr);
    EXPECT_NE(ctx.findClass("griddedInterpolant"), nullptr);
    EXPECT_NE(ctx.findClass("scatteredInterpolant"), nullptr);
    EXPECT_NE(ctx.findFn("integral"), nullptr);
    EXPECT_NE(ctx.findFn("quad"), nullptr);

    EXPECT_NE(ctx.findFn("speye"), nullptr);
    EXPECT_NE(ctx.findFn("spones"), nullptr);
    EXPECT_NE(ctx.findFn("spalloc"), nullptr);
    EXPECT_NE(ctx.findFn("nzmax"), nullptr);
    EXPECT_NE(ctx.findFn("spfun"), nullptr);
    EXPECT_NE(ctx.findFn("roots"), nullptr);
    EXPECT_NE(ctx.findFn("interp1"), nullptr);
    EXPECT_NE(ctx.findFn("__gk15_nodes"), nullptr);
    EXPECT_NE(ctx.findFn("inpolygon"), nullptr);
    EXPECT_NE(ctx.findFn("besselj"), nullptr);
    EXPECT_NE(ctx.findFn("lambertw"), nullptr);
    EXPECT_NE(ctx.findFn("symrcm"), nullptr);
    EXPECT_NE(ctx.findFn("rat"), nullptr);
    EXPECT_NE(ctx.findFn("rats"), nullptr);
    EXPECT_NE(ctx.findFn("union"), nullptr);
    EXPECT_NE(ctx.findFn("histcounts2"), nullptr);
    EXPECT_NE(ctx.findFn("splitapply"), nullptr);
    EXPECT_NE(ctx.findFn("vec2ind"), nullptr);
    EXPECT_NE(ctx.findFn("dist"), nullptr);

    // Wave 2 consolidated domains
    EXPECT_NE(ctx.findFn("sin"), nullptr);
    EXPECT_NE(ctx.findFn("plus"), nullptr);
    EXPECT_NE(ctx.findFn("idivide"), nullptr);
    EXPECT_NE(ctx.findFn("sum"), nullptr);
    EXPECT_NE(ctx.findFn("double"), nullptr);
    EXPECT_NE(ctx.findFn("zeros"), nullptr);
    EXPECT_NE(ctx.findFn("circshift"), nullptr);
    EXPECT_NE(ctx.findFn("freqspace"), nullptr);
    EXPECT_NE(ctx.findFn("peaks"), nullptr);
    EXPECT_NE(ctx.findFn("cat"), nullptr);
    EXPECT_NE(ctx.findFn("colon"), nullptr);
    EXPECT_NE(ctx.findFn("horzcat"), nullptr);
    EXPECT_NE(ctx.findFn("vertcat"), nullptr);
    EXPECT_NE(ctx.findFn("bsxfun"), nullptr);
    EXPECT_EQ(ctx.findFn("mtimes"), nullptr);
    EXPECT_EQ(ctx.findFn("tril"), nullptr);
}

TEST(MathCppApiTest, PolyAndInterpApis)
{
    Value r = Value::matrix(1u, 2u, ValueType::DOUBLE);
    r.dataMut<keel::f64>()[0] = 1.0;
    r.dataMut<keel::f64>()[1] = 2.0;
    Value c = math::poly(r);
    EXPECT_EQ(c.numel(), 3u);
    EXPECT_NEAR(c.data<keel::f64>()[0], 1.0, 1e-12);
    EXPECT_NEAR(c.data<keel::f64>()[1], -3.0, 1e-12);
    EXPECT_NEAR(c.data<keel::f64>()[2], 2.0, 1e-12);

    Value rt = math::roots(c);
    EXPECT_EQ(rt.numel(), 2u);
    EXPECT_NEAR(rt.data<keel::f64>()[0], 2.0, 1e-10);
    EXPECT_NEAR(rt.data<keel::f64>()[1], 1.0, 1e-10);

    Value px = Value::matrix(1u, 4u, ValueType::DOUBLE);
    Value py = Value::matrix(1u, 4u, ValueType::DOUBLE);
    for (keel::usize i = 0u; i < 4u; ++i) {
        px.dataMut<keel::f64>()[i] = keel::as<keel::f64>(i);
        py.dataMut<keel::f64>()[i] = 2.0 * keel::as<keel::f64>(i) + 1.0;
    }
    auto [pFit, S, mu] = math::polyfit<3>(px, py, Value::scalar(1.0));
    EXPECT_EQ(pFit.numel(), 2u);
    EXPECT_NEAR(pFit.data<keel::f64>()[0], 2.0 * std::sqrt(5.0 / 3.0), 1.0); // scaled mu form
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
    y.dataMut<keel::f64>()[0] = 0.0;
    y.dataMut<keel::f64>()[1] = 1.0;
    y.dataMut<keel::f64>()[2] = 4.0;
    y.dataMut<keel::f64>()[3] = 9.0;
    Value tr = math::trapz(y);
    EXPECT_NEAR(tr.toScalar(), 9.5, 1e-12);

    MockMathContext ctx;
    Value fn = fn_handle::create("sq");
    auto [q1, err1] = math::quadgk<2>(fn, Value::scalar(0.0), Value::scalar(3.0), {}, &ctx);
    EXPECT_NEAR(q1.toScalar(), 9.0, 1e-8);
    EXPECT_LT(err1.toScalar(), 1e-6);

    Value fn2 = fn_handle::create("prod_xy");
    Value q2 = math::integral2(fn2, Value::scalar(0.0), Value::scalar(2.0),
                               Value::scalar(0.0), Value::scalar(3.0), {}, &ctx);
    EXPECT_NEAR(q2.toScalar(), 9.0, 1e-8);

    Value xv = Value::matrix(1u, 4u, ValueType::DOUBLE);
    Value yv = Value::matrix(1u, 4u, ValueType::DOUBLE);
    xv.dataMut<keel::f64>()[0] = 0.0; yv.dataMut<keel::f64>()[0] = 0.0;
    xv.dataMut<keel::f64>()[1] = 2.0; yv.dataMut<keel::f64>()[1] = 0.0;
    xv.dataMut<keel::f64>()[2] = 2.0; yv.dataMut<keel::f64>()[2] = 2.0;
    xv.dataMut<keel::f64>()[3] = 0.0; yv.dataMut<keel::f64>()[3] = 2.0;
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
    a.dataMut<keel::f64>()[0] = 3.0;
    a.dataMut<keel::f64>()[1] = 1.0;
    a.dataMut<keel::f64>()[2] = 2.0;
    a.dataMut<keel::f64>()[3] = 1.0;
    a.dataMut<keel::f64>()[4] = 3.0;
    auto [u, ia, ic] = math::unique<3>(a);
    EXPECT_EQ(u.numel(), 3u);
    EXPECT_NEAR(u.data<keel::f64>()[0], 1.0, 1e-12);
    EXPECT_EQ(ia.numel(), 3u);
    EXPECT_EQ(ic.numel(), 5u);

    math::HistBinSpec spec;
    spec.method = math::HistBinMethod::Integers;
    Value edges = math::histcountsAutoEdges(a, spec);
    Value counts = math::histcounts(a, edges, math::HistNorm::Count);
    EXPECT_EQ(counts.numel(), 3u);
    EXPECT_NEAR(counts.data<keel::f64>()[0], 2.0, 1e-12);
    EXPECT_NEAR(counts.data<keel::f64>()[1], 1.0, 1e-12);
    EXPECT_NEAR(counts.data<keel::f64>()[2], 2.0, 1e-12);

    MockMathContext ctx;
    Value gx = Value::matrix(4u, 1u, ValueType::DOUBLE);
    Value G = Value::matrix(4u, 1u, ValueType::DOUBLE);
    gx.dataMut<keel::f64>()[0] = 10.0; G.dataMut<keel::f64>()[0] = 1.0;
    gx.dataMut<keel::f64>()[1] = 20.0; G.dataMut<keel::f64>()[1] = 1.0;
    gx.dataMut<keel::f64>()[2] = 3.0;  G.dataMut<keel::f64>()[2] = 2.0;
    gx.dataMut<keel::f64>()[3] = 4.0;  G.dataMut<keel::f64>()[3] = 2.0;
    Value fnSum = fn_handle::create("sum");
    Value spArgs[2] = {gx, G};
    Value spOut = math::splitapply(fnSum, keel::ArrayRef<Value>(spArgs, 2u), &ctx);
    EXPECT_EQ(spOut.numel(), 2u);
    EXPECT_NEAR(spOut.data<keel::f64>()[0], 30.0, 1e-12);
    EXPECT_NEAR(spOut.data<keel::f64>()[1], 7.0, 1e-12);

    Value P = Value::matrix(2u, 2u, ValueType::DOUBLE);
    P.dataMut<keel::f64>()[0] = 0.0; P.dataMut<keel::f64>()[1] = 0.0;
    P.dataMut<keel::f64>()[2] = 3.0; P.dataMut<keel::f64>()[3] = 4.0;
    Value D = math::dist(P);
    EXPECT_EQ(D.dims().rows(), 2u);
    EXPECT_NEAR(D.data<keel::f64>()[2], 5.0, 1e-12);
}

TEST(MathCppApiTest, ElementwiseOpsAndMathApis)
{
    const Value a = makeRowVec({1.0, 2.0, 3.0});
    const Value b = makeRowVec({4.0, 5.0, 6.0});
    const Value s = math::plus(a, b);
    EXPECT_EQ(s.dims().rows(), 1u);
    EXPECT_EQ(s.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(doubleElem(s, 0), 5.0);
    EXPECT_DOUBLE_EQ(doubleElem(s, 2), 9.0);

    const Value p = math::times(a, Value::scalar(2.0));
    EXPECT_DOUBLE_EQ(doubleElem(p, 1), 4.0);

    const Value x = makeRowVec({0.0, keel::kPi / 2.0});
    const Value y = math::sin(x);
    EXPECT_NEAR(doubleElem(y, 0), 0.0, 1e-12);
    EXPECT_NEAR(doubleElem(y, 1), 1.0, 1e-12);

    const Value r = math::round(makeRowVec({-2.5, 2.5}));
    EXPECT_DOUBLE_EQ(doubleElem(r, 0), -3.0);
    EXPECT_DOUBLE_EQ(doubleElem(r, 1), 3.0);

    const Value cx = math::complex(makeRowVec({1.0, 2.0}), makeRowVec({3.0, -4.0}));
    EXPECT_TRUE(cx.isComplex());
    EXPECT_DOUBLE_EQ(cx.data<keel::c64>()[1].real(), 2.0);
    EXPECT_DOUBLE_EQ(cx.data<keel::c64>()[1].imag(), -4.0);

    const Value a1 = math::asecd(Value::scalar(2.0));
    EXPECT_NEAR(a1.toScalar(), 60.0, 1e-11);

    const Value a2 = math::asecd(Value::scalar(0.5));
    EXPECT_TRUE(a2.isComplex());
    EXPECT_NE(a2.toComplexScalar().imag(), 0.0);
}

TEST(MathCppApiTest, ArrayManipulationGridsAndSortApis)
{
    const Value l = math::linspace(0.0, 10.0, 6u);
    EXPECT_EQ(l.numel(), 6u);
    EXPECT_DOUBLE_EQ(doubleElem(l, 0), 0.0);
    EXPECT_DOUBLE_EQ(doubleElem(l, 5), 10.0);

    const Value mat = math::reshape(l, 2u, 3u);
    EXPECT_EQ(mat.dims().rows(), 2u);
    EXPECT_EQ(mat.dims().cols(), 3u);

    const auto [gx, gy] = math::meshgrid(makeRowVec({1.0, 2.0}), makeRowVec({10.0, 20.0, 30.0}));
    EXPECT_EQ(gx.dims().rows(), 3u);
    EXPECT_EQ(gx.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(doubleElem(gx, 2, 1), 2.0);
    EXPECT_DOUBLE_EQ(doubleElem(gy, 2, 1), 30.0);

    const auto [nx, ny] = math::ndgrid(makeRowVec({1.0, 2.0}), makeRowVec({10.0, 20.0, 30.0}));
    EXPECT_EQ(nx.dims().rows(), 2u);
    EXPECT_EQ(nx.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(doubleElem(nx, 1, 2), 2.0);
    EXPECT_DOUBLE_EQ(doubleElem(ny, 1, 2), 30.0);

    const auto [sv, idx] = math::sort(makeRowVec({3.0, 1.0, 2.0}));
    EXPECT_DOUBLE_EQ(doubleElem(sv, 0), 1.0);
    EXPECT_DOUBLE_EQ(doubleElem(sv, 2), 3.0);
    EXPECT_DOUBLE_EQ(doubleElem(idx, 0), 2.0);

    const Value v = makeRowVec({1.0, 2.0, 3.0, 2.0});
    EXPECT_DOUBLE_EQ(math::sum(v).toScalar(), 8.0);
    EXPECT_DOUBLE_EQ(math::mean(v).toScalar(), 2.0);
    EXPECT_TRUE(math::anyOf(v).toBool());
    EXPECT_TRUE(math::allOf(v).toBool());
}

TEST(MathCppApiTest, DatatypesRngEqualityAndFindApis)
{
    const Value ch = math::toChar(makeRowVec({65.0, 66.0, 67.0}));
    EXPECT_TRUE(ch.isChar());
    EXPECT_EQ(ch.toString(), "ABC");

    const Value st = math::toString(makeRowVec({1.0, 2.5}));
    EXPECT_TRUE(st.isString());
    EXPECT_EQ(strings::elemRef(st, 1), "2.5");

    const Value lg = math::logical(makeRowVec({0.0, -3.0, 2.0}));
    EXPECT_TRUE(lg.isLogical());
    EXPECT_EQ(lg.logicalSpan().data()[0], 0u);
    EXPECT_EQ(lg.logicalSpan().data()[1], 1u);

    const Value nanVec = makeRowVec({1.0, keel::Limits<double>::quiet_nan()});
    const Value miss = math::ismissing(nanVec);
    EXPECT_EQ(miss.logicalSpan().data()[0], 0u);
    EXPECT_EQ(miss.logicalSpan().data()[1], 1u);

    math::RngContext rngCtx;
    rngCtx.seed(42u);
    const Value rn = math::rand(rngCtx, 2u, 3u);
    EXPECT_EQ(rn.dims().rows(), 2u);
    EXPECT_EQ(rn.dims().cols(), 3u);
    const Value ri = math::randi(rngCtx, 10, 1u, 4u);
    EXPECT_EQ(ri.numel(), 4u);

    const Value nanB = makeRowVec({1.0, keel::Limits<double>::quiet_nan()});
    EXPECT_FALSE(math::valuesEqual(nanVec, nanB, false));
    EXPECT_TRUE(math::valuesEqual(nanVec, nanB, true));

    Value m = Value::matrix(3u, 2u, ValueType::DOUBLE);
    doubleElemMut(m, 0, 0) = 1.0; doubleElemMut(m, 0, 1) = 10.0;
    doubleElemMut(m, 1, 0) = 1.0; doubleElemMut(m, 1, 1) = 20.0;
    doubleElemMut(m, 2, 0) = 2.0; doubleElemMut(m, 2, 1) = 5.0;
    const keel::i32 tkCols[2] = {1, 2};
    const bool tkDesc[2] = {false, true};
    const auto [tkB, tkI] = math::topkrows(
        m, 2u, keel::ArrayRef<keel::i32>(tkCols, 2u), keel::ArrayRef<bool>(tkDesc, 2u));
    EXPECT_DOUBLE_EQ(doubleElem(tkB, 0, 0), 1.0);
    EXPECT_DOUBLE_EQ(doubleElem(tkB, 0, 1), 20.0);
    EXPECT_DOUBLE_EQ(doubleElem(tkI, 0), 2.0);
    EXPECT_DOUBLE_EQ(doubleElem(tkI, 1), 1.0);

    Value cm = Value::matrix(3u, 1u, ValueType::COMPLEX);
    cm.dataMut<keel::c64>()[0] = keel::c64(-5.0, 0.0);
    cm.dataMut<keel::c64>()[1] = keel::c64(1.0, 3.0);
    cm.dataMut<keel::c64>()[2] = keel::c64(2.0, 0.0);
    const Value tkAbs = math::topkrowsValues(cm, 1u, {}, {}, "abs");
    EXPECT_DOUBLE_EQ(tkAbs.data<keel::c64>()[0].real(), -5.0);

    const auto [fr, fc, fv] = math::find<3>(m, 2u, true);
    EXPECT_EQ(fr.numel(), 2u);
    EXPECT_DOUBLE_EQ(doubleElem(fr, 0), 2.0);
    EXPECT_DOUBLE_EQ(doubleElem(fc, 0), 2.0);
    EXPECT_DOUBLE_EQ(doubleElem(fv, 0), 20.0);
    EXPECT_DOUBLE_EQ(doubleElem(fv, 1), 5.0);

    const Value rot = math::rot90(m, 1);
    EXPECT_EQ(rot.dims().rows(), 2u);
    EXPECT_EQ(rot.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(doubleElem(rot, 0, 0), 10.0);
}

TEST(MathCppApiTest, PromotedAndComplexSingleMathApis)
{
    EXPECT_DOUBLE_EQ(math::bitshift(Value::scalar(3.0), Value::scalar(2.0)).toScalar(), 12.0);
    EXPECT_DOUBLE_EQ(math::bitget(math::bitset(Value::scalar(0.0), Value::scalar(3.0)), Value::scalar(3.0)).toScalar(), 1.0);
    EXPECT_NEAR(math::round(Value::scalar(3.14159), Value::scalar(2.0)).toScalar(), 3.14, 1e-12);

    auto [l2f, l2e] = math::log2<2>(Value::scalar(12.0));
    EXPECT_NEAR(l2f.toScalar(), 0.75, 1e-12);
    EXPECT_DOUBLE_EQ(l2e.toScalar(), 4.0);

    auto [px, py] = math::pol2cart<2>(Value::scalar(0.0), Value::scalar(5.0));
    EXPECT_NEAR(px.toScalar(), 5.0, 1e-12);
    EXPECT_NEAR(py.toScalar(), 0.0, 1e-12);
    EXPECT_DOUBLE_EQ(math::idivide(math::int32(Value::scalar(7.0)), Value::scalar(2.0), Value::fromString("round")).toScalar(), 4.0);

    const Value vecNan = makeRowVec({1.0, keel::Limits<double>::quiet_nan(), 4.0, 2.0});
    const Value omitOpts[1] = {Value::fromString("omitnan")};
    EXPECT_DOUBLE_EQ(math::sum(vecNan, keel::ArrayRef<Value>(omitOpts, 1u)).toScalar(), 7.0);

    auto [maxV, maxI] = math::max<2>(vecNan, keel::ArrayRef<Value>(omitOpts, 1u));
    EXPECT_DOUBLE_EQ(maxV.toScalar(), 4.0);
    EXPECT_DOUBLE_EQ(maxI.toScalar(), 3.0);

    const Value seq = makeRowVec({1.0, 2.0, 4.0});
    EXPECT_DOUBLE_EQ(numkit::doubleElem(math::cumsum(seq, keel::ArrayRef<Value>{}), 2), 7.0);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(math::diff(seq, keel::ArrayRef<Value>{}), 1), 2.0);

    math::RngContext rngCtx;
    (void)math::rng(Value::scalar(123.0), {}, &rngCtx);
    const Value szArgs[2] = {Value::scalar(2.0), Value::scalar(3.0)};
    const Value rMat = math::rand(keel::ArrayRef<Value>(szArgs, 2u), &rngCtx);
    EXPECT_EQ(rMat.dims().rows(), 2u);
    EXPECT_EQ(rMat.dims().cols(), 3u);

    const Value zeroArgs[4] = {Value::scalar(2.0), Value::scalar(2.0), Value::fromString("like"), Value::scalar(1.0)};
    const Value zMat = math::zeros(keel::ArrayRef<Value>(zeroArgs, 4u));
    EXPECT_EQ(zMat.type(), ValueType::DOUBLE);
    EXPECT_EQ(zMat.numel(), 4u);

    const Value rep = math::repmat(makeRowVec({5.0, 6.0}), Value::scalar(2.0), {});
    EXPECT_EQ(rep.dims().rows(), 2u);
    EXPECT_EQ(rep.dims().cols(), 4u);

    const Value castRes = math::cast(Value::scalar(3.9), Value::fromString("int32"));
    EXPECT_EQ(castRes.type(), ValueType::INT32);
    EXPECT_DOUBLE_EQ(castRes.toScalar(), 4.0);
    const Value tc = math::typecast(castRes, Value::fromString("uint8"));
    EXPECT_EQ(tc.type(), ValueType::UINT8);
    EXPECT_EQ(tc.numel(), 4u);

    const Value eqArgs[2] = {vecNan, vecNan};
    EXPECT_FALSE(math::isequal(keel::ArrayRef<Value>(eqArgs, 2u)).toBool());
    EXPECT_TRUE(math::isequaln(keel::ArrayRef<Value>(eqArgs, 2u)).toBool());

    const Value zs = math::single(Value::complexScalar(1.5, -2.5));
    EXPECT_EQ(zs.type(), ValueType::COMPLEX_SINGLE);
    Value reS = Value::matrix(1u, 3u, ValueType::SINGLE);
    Value imS = Value::matrix(1u, 3u, ValueType::SINGLE);
    reS.dataMut<keel::f32>()[0] = 3.0f;  reS.dataMut<keel::f32>()[1] = -1.0f; reS.dataMut<keel::f32>()[2] = 0.0f;
    imS.dataMut<keel::f32>()[0] = 4.0f;  imS.dataMut<keel::f32>()[1] = 2.0f;  imS.dataMut<keel::f32>()[2] = -5.0f;
    const Value zv = math::complex(reS, imS);
    EXPECT_EQ(zv.type(), ValueType::COMPLEX_SINGLE);
    EXPECT_FLOAT_EQ(math::abs(zv).data<keel::f32>()[0], 5.0f);
    const Value canceled = math::plus(zv, math::conj(zv));
    EXPECT_EQ(canceled.type(), ValueType::SINGLE);
    EXPECT_FLOAT_EQ(canceled.data<keel::f32>()[0], 6.0f);
}

TEST(MathCppApiTest, SurfaceAndFreqspaceApis)
{
    const auto [px, py, pz] = math::peaks<3>(Value::scalar(5.0));
    EXPECT_EQ(px.dims().rows(), 5u);
    EXPECT_EQ(py.dims().cols(), 5u);
    EXPECT_EQ(pz.dims().rows(), 5u);
    EXPECT_DOUBLE_EQ(doubleElem(math::peaks(5u), 2, 2), doubleElem(pz, 2, 2));

    const auto [sx, sy, sz] = math::sphere(4u);
    EXPECT_EQ(sx.dims().rows(), 5u);
    EXPECT_DOUBLE_EQ(doubleElem(sz, 0, 0), -1.0);

    const auto [cx, cy, cz] = math::cylinder(makeRowVec({2.0, 4.0}), 4u);
    EXPECT_EQ(cx.dims().rows(), 2u);
    EXPECT_EQ(cy.dims().cols(), 5u);
    EXPECT_DOUBLE_EQ(doubleElem(cz, 1, 0), 1.0);

    const auto [ex, ey, ez] = math::ellipsoid(1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 4u);
    EXPECT_DOUBLE_EQ(doubleElem(ex, 0, 0), 1.0);
    EXPECT_DOUBLE_EQ(doubleElem(ey, 0, 0), 2.0);
    EXPECT_NEAR(doubleElem(ez, 4, 0), 7.0, 1e-13);

    const Value fHalf = math::freqspace(4u, false);
    EXPECT_EQ(fHalf.numel(), 3u);
    EXPECT_DOUBLE_EQ(doubleElem(fHalf, 0), 0.0);
    EXPECT_DOUBLE_EQ(doubleElem(fHalf, 1), 0.5);
    EXPECT_DOUBLE_EQ(doubleElem(fHalf, 2), 1.0);

    const Value fWhole = math::freqspace(4u, true);
    EXPECT_EQ(fWhole.numel(), 4u);
    EXPECT_DOUBLE_EQ(doubleElem(fWhole, 0), 0.0);
    EXPECT_DOUBLE_EQ(doubleElem(fWhole, 3), 1.5);

    auto [f1, f2] = math::freqspace<2>(makeRowVec({3.0, 4.0}));
    EXPECT_EQ(f1.numel(), 4u);
    EXPECT_EQ(f2.numel(), 3u);
    EXPECT_DOUBLE_EQ(doubleElem(f1, 0), -1.0);
    EXPECT_NEAR(doubleElem(f2, 0), -2.0 / 3.0, 1e-12);
    EXPECT_DOUBLE_EQ(doubleElem(f2, 1), 0.0);
}

TEST(MathCppApiTest, CircshiftBsxfunAndDispatchApis)
{
    const Value v = makeRowVec({10.0, 20.0, 30.0, 40.0});
    const Value vs = math::circshift(v, 1);
    EXPECT_DOUBLE_EQ(doubleElem(vs, 0), 40.0);
    EXPECT_DOUBLE_EQ(doubleElem(vs, 1), 10.0);

    Value m = Value::matrix(2u, 3u, ValueType::DOUBLE);
    doubleElemMut(m, 0, 0) = 1.0; doubleElemMut(m, 0, 1) = 3.0; doubleElemMut(m, 0, 2) = 5.0;
    doubleElemMut(m, 1, 0) = 2.0; doubleElemMut(m, 1, 1) = 4.0; doubleElemMut(m, 1, 2) = 6.0;
    const Value ms = math::circshift(m, 1, -1);
    EXPECT_DOUBLE_EQ(doubleElem(ms, 0, 0), 4.0);
    EXPECT_DOUBLE_EQ(doubleElem(ms, 1, 2), 1.0);

    const Value iv = math::int32(makeRowVec({1.0, 2.0, 3.0}));
    const Value ivs = math::circshift(iv, 1);
    EXPECT_EQ(ivs.type(), ValueType::INT32);
    EXPECT_EQ(ivs.data<keel::i32>()[0], 3);
    EXPECT_EQ(ivs.data<keel::i32>()[1], 1);

    Value cube = Value::matrix3d(2u, 2u, 2u, ValueType::DOUBLE);
    cube.dataMut<keel::f64>()[0] = 1.0; cube.dataMut<keel::f64>()[1] = 2.0;
    cube.dataMut<keel::f64>()[2] = 3.0; cube.dataMut<keel::f64>()[3] = 4.0;
    cube.dataMut<keel::f64>()[4] = 5.0; cube.dataMut<keel::f64>()[5] = 6.0;
    cube.dataMut<keel::f64>()[6] = 7.0; cube.dataMut<keel::f64>()[7] = 8.0;
    const Value cubeS = math::circshift(cube, makeRowVec({1.0, 0.0, 1.0}));
    EXPECT_DOUBLE_EQ(cubeS.data<keel::f64>()[0], 6.0);
    EXPECT_DOUBLE_EQ(cubeS.data<keel::f64>()[4], 2.0);

    MockMathContext ctx;
    math::install(ctx);

    const Value colA = math::transpose(makeRowVec({1.0, 2.0}));
    const Value rowB = makeRowVec({10.0, 20.0, 30.0});
    const Value bsBuiltin = math::bsxfun("plus", colA, rowB);
    EXPECT_EQ(bsBuiltin.dims().rows(), 2u);
    EXPECT_EQ(bsBuiltin.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(doubleElem(bsBuiltin, 1, 2), 32.0);

    const Value bsCb = math::bsxfun(fn_handle::create("custom_add_sq"), colA, rowB, &ctx);
    EXPECT_EQ(bsCb.dims().rows(), 2u);
    EXPECT_EQ(bsCb.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(doubleElem(bsCb, 1, 1), 402.0);

    const auto *catRec = ctx.findFn("cat");
    ASSERT_NE(catRec, nullptr);
    Value catOut[1];
    const Value catArgs[3] = {Value::scalar(2.0), Value::scalar(7.0), Value::scalar(9.0)};
    CallContext cctx{&ctx, nullptr};
    catRec->fn(keel::ArrayRef<Value>(catArgs, 3u), 1u, keel::MutArrayRef<Value>(catOut, 1u), cctx);
    EXPECT_EQ(catOut[0].numel(), 2u);
    EXPECT_DOUBLE_EQ(doubleElem(catOut[0], 1), 9.0);
}

TEST(MathCppApiTest, RatAndRatsApis)
{
    // 1-output continued-fraction char strings
    EXPECT_EQ(math::rat(Value::scalar(0.5)).toString(), "1 + 1/(-2)");
    EXPECT_EQ(math::rat(Value::scalar(1.0 / 3.0)).toString(), "0 + 1/(3)");
    EXPECT_EQ(math::rat(Value::scalar(2.0)).toString(), "2");
    EXPECT_EQ(math::rat(Value::scalar(0.0)).toString(), "0");
    EXPECT_EQ(math::rat(Value::scalar(keel::kInf)).toString(), "Inf");
    EXPECT_EQ(math::rat(Value::scalar(-keel::kInf)).toString(), "-Inf");
    EXPECT_EQ(math::rat(Value::scalar(keel::kNaN)).toString(), "NaN");

    // 1-output with custom tolerance
    EXPECT_EQ(math::rat(Value::scalar(keel::kPi), 1e-3).toString(), "3 + 1/(7 + 1/(16))");
    EXPECT_EQ(math::rat(Value::scalar(keel::kPi), 0.1).toString(), "3 + 1/(7)");

    // 2-output [N, D]
    auto [nPi, dPi] = math::rat<2>(Value::scalar(keel::kPi));
    EXPECT_DOUBLE_EQ(nPi.toScalar(), 355.0);
    EXPECT_DOUBLE_EQ(dPi.toScalar(), 113.0);

    auto [nTol, dTol] = math::rat<2>(Value::scalar(keel::kPi), 0.1);
    EXPECT_DOUBLE_EQ(nTol.toScalar(), 22.0);
    EXPECT_DOUBLE_EQ(dTol.toScalar(), 7.0);

    auto [nNeg, dNeg] = math::rat<2>(Value::scalar(-0.5));
    EXPECT_DOUBLE_EQ(nNeg.toScalar(), -1.0);
    EXPECT_DOUBLE_EQ(dNeg.toScalar(), 2.0);

    // Matrix & 3-D N-D inputs
    Value mat = Value::matrix(2u, 2u, ValueType::DOUBLE);
    doubleElemMut(mat, 0, 0) = 0.5;
    doubleElemMut(mat, 1, 0) = 2.0;
    doubleElemMut(mat, 0, 1) = 1.0 / 3.0;
    doubleElemMut(mat, 1, 1) = keel::kPi;

    const Value matCf = math::rat(mat, 1e-3);
    EXPECT_EQ(matCf.type(), ValueType::CHAR);
    EXPECT_EQ(matCf.dims().rows(), 4u);
    EXPECT_EQ(matCf.dims().cols(), 18u);
    EXPECT_EQ(charRow(matCf, 0), "1 + 1/(-2)        ");
    EXPECT_EQ(charRow(matCf, 1), "2                 ");
    EXPECT_EQ(charRow(matCf, 2), "0 + 1/(3)         ");
    EXPECT_EQ(charRow(matCf, 3), "3 + 1/(7 + 1/(16))");

    const Value tolOpt[1] = {Value::scalar(1e-3)};
    auto [nMat, dMat] = math::rat<2>(mat, keel::ArrayRef<Value>(tolOpt, 1u));
    EXPECT_EQ(nMat.dims().rows(), 2u);
    EXPECT_EQ(nMat.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(doubleElem(nMat, 0, 0), 1.0);
    EXPECT_DOUBLE_EQ(doubleElem(dMat, 0, 0), 2.0);
    EXPECT_DOUBLE_EQ(doubleElem(nMat, 1, 1), 355.0);
    EXPECT_DOUBLE_EQ(doubleElem(dMat, 1, 1), 113.0);

    Value cube = Value::matrix3d(2u, 2u, 2u, ValueType::DOUBLE);
    for (keel::usize i = 0u; i < 8u; ++i) {
        cube.dataMut<keel::f64>()[i] = keel::as<keel::f64>(i + 1u) * 0.5;
    }
    auto [nCube, dCube] = math::rat<2>(cube);
    EXPECT_EQ(nCube.dims().ndim(), 3);
    EXPECT_EQ(nCube.dims().pages(), 2u);
    EXPECT_EQ(dCube.dims().pages(), 2u);
    EXPECT_DOUBLE_EQ(doubleElem(nCube, 1, 1, 1), 4.0);
    EXPECT_DOUBLE_EQ(doubleElem(dCube, 1, 1, 1), 1.0);
    const Value cubeCf = math::rat(cube);
    EXPECT_EQ(cubeCf.dims().rows(), 8u);

    // Empty input handling
    const Value emptyMat = Value::matrix(0u, 3u, ValueType::DOUBLE);
    EXPECT_TRUE(math::rat(emptyMat).isEmpty());
    auto [nEmp, dEmp] = math::rat<2>(emptyMat);
    EXPECT_EQ(nEmp.dims().rows(), 0u);
    EXPECT_EQ(nEmp.dims().cols(), 3u);
    EXPECT_EQ(dEmp.dims().cols(), 3u);

    // rats: default len=13 (width 14), custom len, asterisk overflow, vector & matrix
    const Value rsHalf = math::rats(Value::scalar(0.5));
    EXPECT_EQ(rsHalf.type(), ValueType::CHAR);
    EXPECT_EQ(rsHalf.dims().cols(), 14u);
    EXPECT_EQ(rsHalf.toString(), "      1/2     ");

    const Value rsInt = math::rats(Value::scalar(3.0));
    EXPECT_EQ(rsInt.toString(), "             3");

    const Value rsCustom = math::rats(Value::scalar(0.5), 5);
    EXPECT_EQ(rsCustom.dims().cols(), 6u);
    EXPECT_EQ(rsCustom.toString(), "  1/2 ");

    // Asterisk overflow when representation exceeds field width
    const Value rsStarSmall = math::rats(Value::scalar(keel::kPi), 4);
    EXPECT_EQ(rsStarSmall.dims().cols(), 5u);
    EXPECT_EQ(rsStarSmall.toString(), "  *  ");

    const Value rsStarHuge = math::rats(Value::scalar(1e15));
    EXPECT_EQ(rsStarHuge.dims().cols(), 14u);
    EXPECT_EQ(rsStarHuge.toString(), "       *      ");

    // Vector & column/matrix layout
    const Value rsRow = math::rats(makeRowVec({0.5, 1.0 / 3.0, keel::kPi}));
    EXPECT_EQ(rsRow.dims().rows(), 1u);
    EXPECT_EQ(rsRow.dims().cols(), 42u);

    Value colVec = Value::matrix(2u, 1u, ValueType::DOUBLE);
    colVec.dataMut<keel::f64>()[0] = 0.5;
    colVec.dataMut<keel::f64>()[1] = 3.0;
    const Value rsCol = math::rats(colVec);
    EXPECT_EQ(rsCol.dims().rows(), 2u);
    EXPECT_EQ(rsCol.dims().cols(), 14u);
    EXPECT_EQ(charRow(rsCol, 0), "      1/2     ");
    EXPECT_EQ(charRow(rsCol, 1), "             3");

    // Builtin registration dispatch checks
    MockMathContext ctx;
    math::install(ctx);
    CallContext cctx{&ctx, nullptr};
    const auto *ratRec = ctx.findFn("rat");
    ASSERT_NE(ratRec, nullptr);
    Value ratOuts[2];
    const Value ratArgs[2] = {Value::scalar(keel::kPi), Value::scalar(1e-3)};
    ratRec->fn(keel::ArrayRef<Value>(ratArgs, 2u), 2u, keel::MutArrayRef<Value>(ratOuts, 2u), cctx);
    EXPECT_DOUBLE_EQ(ratOuts[0].toScalar(), 355.0);
    EXPECT_DOUBLE_EQ(ratOuts[1].toScalar(), 113.0);

    const auto *ratsRec = ctx.findFn("rats");
    ASSERT_NE(ratsRec, nullptr);
    Value ratsOut[1];
    const Value ratsArgs[2] = {Value::scalar(0.5), Value::scalar(5.0)};
    ratsRec->fn(keel::ArrayRef<Value>(ratsArgs, 2u), 1u, keel::MutArrayRef<Value>(ratsOut, 1u), cctx);
    EXPECT_EQ(ratsOut[0].toString(), "  1/2 ");
}

TEST(MathCppApiTest, Wave3B2Coverage)
{
    Value aRect = Value::matrix(2u, 4u, ValueType::DOUBLE);
    aRect.dataMut<keel::f64>()[0] = 0.0; aRect.dataMut<keel::f64>()[1] = 2.0;
    aRect.dataMut<keel::f64>()[2] = 0.0; aRect.dataMut<keel::f64>()[3] = 2.0;
    aRect.dataMut<keel::f64>()[4] = 2.0; aRect.dataMut<keel::f64>()[5] = 2.0;
    aRect.dataMut<keel::f64>()[6] = 2.0; aRect.dataMut<keel::f64>()[7] = 2.0;
    Value bRect = Value::matrix(1u, 4u, ValueType::DOUBLE);
    bRect.dataMut<keel::f64>()[0] = 0.0;
    bRect.dataMut<keel::f64>()[1] = 0.0;
    bRect.dataMut<keel::f64>()[2] = 2.0;
    bRect.dataMut<keel::f64>()[3] = 2.0;
    const Value area = math::rectint(aRect, bRect);
    EXPECT_EQ(area.dims().rows(), 2u);
    EXPECT_EQ(area.dims().cols(), 1u);
    EXPECT_DOUBLE_EQ(area.data<keel::f64>()[0], 4.0);
    EXPECT_DOUBLE_EQ(area.data<keel::f64>()[1], 0.0);

    auto [num, den] = math::padecoef<2>(Value::scalar(0.5));
    ASSERT_EQ(num.numel(), 2u);
    EXPECT_DOUBLE_EQ(num.data<keel::f64>()[0], -1.0);
    EXPECT_DOUBLE_EQ(num.data<keel::f64>()[1], 4.0);
    EXPECT_DOUBLE_EQ(den.data<keel::f64>()[0], 1.0);
    EXPECT_DOUBLE_EQ(den.data<keel::f64>()[1], 4.0);

    Value r = Value::matrix(2u, 1u, ValueType::DOUBLE);
    r.dataMut<keel::f64>()[0] = 2.0; r.dataMut<keel::f64>()[1] = -1.0;
    Value p = Value::matrix(2u, 1u, ValueType::DOUBLE);
    p.dataMut<keel::f64>()[0] = -1.0; p.dataMut<keel::f64>()[1] = -2.0;
    auto [bPoly, aPoly] = math::residue<2>(r, p, Value::scalar(3.0));
    ASSERT_EQ(bPoly.numel(), 3u);
    EXPECT_NEAR(bPoly.data<keel::f64>()[0], 3.0, 1e-12);
    EXPECT_NEAR(bPoly.data<keel::f64>()[1], 10.0, 1e-12);
    EXPECT_NEAR(bPoly.data<keel::f64>()[2], 9.0, 1e-12);
    EXPECT_NEAR(aPoly.data<keel::f64>()[0], 1.0, 1e-12);
    EXPECT_NEAR(aPoly.data<keel::f64>()[1], 3.0, 1e-12);
    EXPECT_NEAR(aPoly.data<keel::f64>()[2], 2.0, 1e-12);

    const Value px = Value({0.0, 1.0, 2.0});
    const Value py = Value({0.0, 1.0, 4.0});
    const Value ppOpts[2] = {Value::fromString("linear"), Value::fromString("pp")};
    const Value pp = math::interp1(px, py, keel::ArrayRef<Value>(ppOpts, 2u));
    ASSERT_TRUE(pp.isStruct());
    EXPECT_TRUE(structs::hasField(pp, "orient"));
    EXPECT_EQ(structs::field(pp, "orient").toString(), "first");

    const Value clampedY = Value({0.0, 0.0, 1.0, 4.0, 4.0});
    const Value ys = math::spline(px, clampedY, Value::scalar(0.5));
    EXPECT_NEAR(ys.toScalar(), 0.25, 1e-10);

    Value vol = Value::matrix3dUninit(2u, 2u, 2u, ValueType::DOUBLE);
    for (keel::usize i = 0u; i < 8u; ++i) vol.dataMut<keel::f64>()[i] = keel::as<keel::f64>(i + 1u);
    const Value vRef = math::interp3(vol);
    EXPECT_EQ(vRef.dims().rows(), 3u);
    EXPECT_EQ(vRef.dims().cols(), 3u);
    EXPECT_EQ(vRef.dims().pages(), 3u);

    Value pts = Value::matrix(5u, 3u, ValueType::DOUBLE);
    const keel::f64 coords[15] = {
        0.0, 1.0, 0.0, 0.0, 0.25,
        0.0, 0.0, 1.0, 0.0, 0.25,
        0.0, 0.0, 0.0, 1.0, 0.25
    };
    for (keel::usize i = 0u; i < 15u; ++i) pts.dataMut<keel::f64>()[i] = coords[i];
    const Value tets = math::delaunay(pts);
    EXPECT_EQ(tets.dims().cols(), 4u);
    EXPECT_GT(tets.dims().rows(), 0u);
    auto [bfacets, bvol] = math::boundary<2>(pts, Value::scalar(0.0));
    EXPECT_EQ(bfacets.dims().cols(), 3u);
    EXPECT_NEAR(bvol.toScalar(), 1.0 / 6.0, 1e-10);

    // Complex airy & single-output besselh C++ API checks.
    const Value zCx = Value::complexScalar(0.5, 0.5);
    const Value aiCx = math::airy(Value::scalar(0.0), zCx);
    const Value aipCx = math::airy(Value::scalar(1.0), zCx);
    const Value biCx = math::airy(Value::scalar(2.0), zCx);
    const Value bipCx = math::airy(Value::scalar(3.0), zCx);
    ASSERT_TRUE(aiCx.isComplex() && aipCx.isComplex() && biCx.isComplex() && bipCx.isComplex());
    const keel::c64 wrAiry = aiCx.toComplexScalar() * bipCx.toComplexScalar()
                           - aipCx.toComplexScalar() * biCx.toComplexScalar();
    EXPECT_NEAR(keel::abs(wrAiry - keel::c64(keel::kInvPi, 0.0)), 0.0, 1e-11);

    const Value hcx = math::besselh(Value::scalar(1.0), Value::complexScalar(1.5, 0.5));
    ASSERT_TRUE(hcx.isComplex());
    EXPECT_TRUE(keel::is_finite(hcx.toComplexScalar().real()));

    // 4-arg residue with tol & 3-arg inverse residuez.
    auto [bTol, aTol] = math::residue<2>(r, p, Value::scalar(3.0), Value::scalar(1e-6));
    ASSERT_EQ(bTol.numel(), 3u);
    EXPECT_NEAR(bTol.data<keel::f64>()[0], 3.0, 1e-12);
    EXPECT_NEAR(aTol.data<keel::f64>()[2], 2.0, 1e-12);

    Value rzMut = Value::matrix(2u, 1u, ValueType::DOUBLE);
    rzMut.dataMut<keel::f64>()[0] = 2.0; rzMut.dataMut<keel::f64>()[1] = -1.0;
    Value pz = Value::matrix(2u, 1u, ValueType::DOUBLE);
    pz.dataMut<keel::f64>()[0] = 0.5; pz.dataMut<keel::f64>()[1] = 0.25;
    auto [bzOut, azOut] = math::residuez<2>(rzMut, pz, Value::scalar(3.0));
    ASSERT_EQ(bzOut.numel(), 3u);
    EXPECT_NEAR(bzOut.data<keel::f64>()[0], 4.0, 1e-12);
    EXPECT_NEAR(bzOut.data<keel::f64>()[1], -2.25, 1e-12);
    EXPECT_NEAR(azOut.data<keel::f64>()[1], -0.75, 1e-12);
}

} // namespace
