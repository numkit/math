// tests/datafun_rng_test.cpp
#include <gtest/gtest.h>

#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>

#include <numkit/math.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/sys/rng_context.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/subscripts.hpp>

#include "../src/math_internal.hpp"

namespace {

using numkit::BuiltinClass;
using numkit::BuiltinFn;
using numkit::BinaryOpFn;
using numkit::Environment;
using numkit::FsContext;
using numkit::HostCallbackFn;
using numkit::OpaqueFnPtr;
using numkit::PluginContext;
using numkit::UnaryOpFn;
using numkit::Value;
using numkit::ValueType;

struct MockRngContext final : PluginContext {
    keel::Array<BuiltinClass> classes;
    numkit::sys::RngContext rngState;
    keel::Allocator *alloc = nullptr;

    explicit MockRngContext(keel::Allocator *mr) : alloc(mr) {}

    keel::Allocator *allocator() const noexcept override { return alloc; }
    void registerFunction(keel::StringRef, keel::StringRef, BuiltinFn) override {}
    void registerFunction(keel::StringRef, BuiltinFn) override {}
    void registerHostCallback(keel::StringRef, keel::StringRef, HostCallbackFn,
                              OpaqueFnPtr, void *) override {}
    void registerBinaryOpFn(keel::StringRef, BinaryOpFn) override {}
    void registerUnaryOpFn(keel::StringRef, UnaryOpFn) override {}
    void registerBuiltinMSource(keel::StringRef) override {}
    void registerBuiltinClassSource(keel::StringRef) override {}
    void registerClass(BuiltinClass cls) override { classes.push_back(keel::move(cls)); }
    const BuiltinClass *findClass(keel::StringRef name) const override {
        for (keel::usize i = 0u; i < classes.size(); ++i) {
            if (classes[i].name == name) return &classes[i];
        }
        return nullptr;
    }
    numkit::sys::RngContext &rng() override { return rngState; }
    FsContext::ResolvedPath resolvePath(keel::StringRef) const override { return {}; }
    Value callFunctionHandle(const Value &, keel::ArrayRef<Value>, Environment *) override { return {}; }
    keel::Array<Value> callFunctionHandleMulti(const Value &, keel::ArrayRef<Value>,
                                               keel::usize, Environment *) override {
        return {};
    }
};

TEST(MathDatafunTest, ReductionsScansDiffLogicalAndGrids)
{
    auto *mr = keel::default_allocator();
    Value m = Value::matrix(2u, 3u, ValueType::DOUBLE, mr);
    m.dataMut<keel::f64>()[0] = 1.0;
    m.dataMut<keel::f64>()[1] = 4.0;
    m.dataMut<keel::f64>()[2] = 2.0;
    m.dataMut<keel::f64>()[3] = 5.0;
    m.dataMut<keel::f64>()[4] = 3.0;
    m.dataMut<keel::f64>()[5] = 6.0;

    Value s = numkit::math::sum(m, 1, mr);
    EXPECT_DOUBLE_EQ(s.data<keel::f64>()[0], 5.0);
    EXPECT_DOUBLE_EQ(s.data<keel::f64>()[1], 7.0);
    EXPECT_DOUBLE_EQ(s.data<keel::f64>()[2], 9.0);

    Value mn = numkit::math::mean(m, 2, mr);
    EXPECT_DOUBLE_EQ(mn.data<keel::f64>()[0], 2.0);
    EXPECT_DOUBLE_EQ(mn.data<keel::f64>()[1], 5.0);

    auto [lo, hi] = numkit::math::bounds(m, 1, mr);
    EXPECT_DOUBLE_EQ(lo.data<keel::f64>()[0], 1.0);
    EXPECT_DOUBLE_EQ(hi.data<keel::f64>()[2], 6.0);

    Value cs = numkit::math::cumsum(m, 1, mr);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(cs, 1u, 2u), 9.0);

    Value df = numkit::math::diff(m, 1, 2, mr);
    EXPECT_EQ(df.dims().rows(), 2u);
    EXPECT_EQ(df.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(df, 0u, 0u), 1.0);

    Value a = numkit::math::allOf(m, 1, mr);
    EXPECT_EQ(a.type(), ValueType::LOGICAL);
    EXPECT_EQ(a.logicalSpan().data()[0], 1u);

    Value ls = numkit::math::linspace(0.0, 10.0, 5u, mr);
    EXPECT_EQ(ls.numel(), 5u);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(ls, 2u), 5.0);

    auto [mgX, mgY] = numkit::math::meshgrid(ls, Value::matrix(1u, 2u, ValueType::DOUBLE, mr), mr);
    EXPECT_EQ(mgX.dims().rows(), 2u);
    EXPECT_EQ(mgY.dims().cols(), 5u);
}

TEST(MathDatatypesTest, CastsPredicatesLimitsAndEquality)
{
    auto *mr = keel::default_allocator();
    Value d = Value::scalar(300.0, mr);
    Value u8 = numkit::math::uint8(d, mr);
    EXPECT_EQ(u8.type(), ValueType::UINT8);
    EXPECT_EQ(u8.data<keel::u8>()[0], 255u);

    Value c = numkit::math::cast(Value::scalar(5.0, mr), "int32", mr);
    EXPECT_EQ(c.type(), ValueType::INT32);
    EXPECT_EQ(c.data<keel::i32>()[0], 5);

    Value u32v = Value::matrix(1u, 1u, ValueType::UINT32, mr);
    u32v.dataMut<keel::u32>()[0] = 0x04030201u;
    Value tc = numkit::math::typecast(u32v, "uint8", mr);
    EXPECT_EQ(tc.numel(), 4u);

    Value u16v = Value::matrix(1u, 1u, ValueType::UINT16, mr);
    u16v.dataMut<keel::u16>()[0] = 0x1234u;
    Value sb = numkit::math::swapbytes(u16v, mr);
    EXPECT_EQ(sb.data<keel::u16>()[0], 0x3412u);

    EXPECT_TRUE(numkit::math::isnumeric(d, mr).toBool());
    EXPECT_TRUE(numkit::math::allfinite(d, mr).toBool());
    EXPECT_DOUBLE_EQ(numkit::math::eps(mr).toScalar(), keel::Limits<keel::f64>::kEpsilon);

    Value nanVal = Value::scalar(keel::Limits<keel::f64>::quiet_nan(), mr);
    EXPECT_FALSE(numkit::math::isequal(nanVal, nanVal, mr).toBool());
    EXPECT_TRUE(numkit::math::isequaln(nanVal, nanVal, mr).toBool());
}

TEST(MathRngOpsTest, RngOptionsAndRandStream)
{
    auto *mr = keel::default_allocator();
    MockRngContext ctx(mr);
    numkit::math::detail::registerRandStreamClass(ctx);
    const BuiltinClass *cls = ctx.findClass("RandStream");
    ASSERT_NE(cls, nullptr);
    ASSERT_TRUE(cls->construct);

    numkit::CallContext cc{&ctx, nullptr};
    Value ctorArgs[3] = {
        Value::fromString("mt19937ar", mr),
        Value::fromString("Seed", mr),
        Value::scalar(123.0, mr)
    };
    Value streamObj = cls->construct(ctorArgs, cc);
    EXPECT_TRUE(streamObj.isObject());

    Value rArgs[3] = {streamObj, Value::scalar(2.0, mr), Value::scalar(2.0, mr)};
    Value r1 = numkit::math::rand(rArgs, &ctx.rng(), mr);
    EXPECT_EQ(r1.dims().rows(), 2u);
    EXPECT_EQ(r1.dims().cols(), 2u);

    Value rs = numkit::math::rands({}, &ctx.rng(), mr);
    EXPECT_GE(rs.toScalar(), -1.0);
    EXPECT_LE(rs.toScalar(), 1.0);

    Value rngOut[1];
    numkit::math::rng(Value::scalar(7.0, mr), {}, &ctx.rng(), rngOut, mr);
    EXPECT_TRUE(rngOut[0].isStruct());

    Value riArg[2] = {Value::scalar(10.0, mr), Value::fromString("int32", mr)};
    Value ri = numkit::math::randi(riArg, &ctx.rng(), mr);
    EXPECT_EQ(ri.type(), ValueType::INT32);
}

} // namespace
