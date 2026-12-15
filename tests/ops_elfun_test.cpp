// tests/ops_elfun_test.cpp
#include <gtest/gtest.h>

#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <numkit/math.hpp>

#include "../src/math_elfun_internal.hpp"
#include <numkit/value/subscripts.hpp>

namespace {

using numkit::Value;
using numkit::ValueType;

TEST(MathOpsTest, ElementwiseArithPowerCmpAndLogical)
{
    auto *mr = keel::default_allocator();
    Value a = Value::matrix(2u, 2u, ValueType::DOUBLE, mr);
    a.dataMut<keel::f64>()[0] = 2.0;
    a.dataMut<keel::f64>()[1] = 4.0;
    a.dataMut<keel::f64>()[2] = 6.0;
    a.dataMut<keel::f64>()[3] = 8.0;

    Value b = Value::scalar(2.0, mr);
    Value p = numkit::math::plus(a, b, mr);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(p, 0u, 0u), 4.0);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(p, 1u, 1u), 10.0);

    Value m = numkit::math::minus(a, b, mr);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(m, 0u, 0u), 0.0);

    Value t = numkit::math::times(a, b, mr);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(t, 1u, 0u), 8.0);

    Value rd = numkit::math::rdivide(a, b, mr);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(rd, 1u, 1u), 4.0);

    Value ld = numkit::math::ldivide(b, a, mr);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(ld, 1u, 1u), 4.0);

    Value ep = numkit::math::elementPower(a, b, mr);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(ep, 0u, 0u), 4.0);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(ep, 1u, 1u), 64.0);

    Value ep2 = numkit::math::power(a, b, mr);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(ep2, 0u, 1u), 36.0);

    Value g = numkit::math::gt(a, Value::scalar(5.0, mr), mr);
    EXPECT_EQ(g.type(), ValueType::LOGICAL);
    EXPECT_EQ(g.logicalSpan().data()[0], 0u);
    EXPECT_EQ(g.logicalSpan().data()[2], 1u);

    Value f = numkit::math::lt(a, Value::scalar(5.0, mr), mr);
    EXPECT_EQ(f.logicalSpan().data()[0], 1u);
    EXPECT_EQ(f.logicalSpan().data()[3], 0u);

    Value x = numkit::math::logical_xor(g, f, mr);
    EXPECT_EQ(x.logicalSpan().data()[0], 1u);
    EXPECT_EQ(x.logicalSpan().data()[2], 1u);
}

TEST(MathOpsTest, UnaryTransposeBitwiseAndIdivide)
{
    auto *mr = keel::default_allocator();
    Value c = Value::matrix(2u, 2u, ValueType::COMPLEX, mr);
    c.dataMut<keel::c64>()[0] = {1.0, 2.0};
    c.dataMut<keel::c64>()[1] = {3.0, -4.0};
    c.dataMut<keel::c64>()[2] = {5.0, 6.0};
    c.dataMut<keel::c64>()[3] = {7.0, 0.0};

    Value tc = numkit::math::transposeNC(c, mr);
    EXPECT_DOUBLE_EQ(tc.data<keel::c64>()[1].real(), 5.0);
    EXPECT_DOUBLE_EQ(tc.data<keel::c64>()[1].imag(), 6.0);

    Value ct = numkit::math::ctranspose(c, mr);
    EXPECT_DOUBLE_EQ(ct.data<keel::c64>()[1].real(), 5.0);
    EXPECT_DOUBLE_EQ(ct.data<keel::c64>()[1].imag(), -6.0);

    Value neg = numkit::math::uminus(Value::scalar(5.0, mr), mr);
    EXPECT_DOUBLE_EQ(neg.toScalar(), -5.0);

    Value i1 = Value::matrix(1u, 1u, ValueType::INT32, mr);
    i1.dataMut<keel::i32>()[0] = 7;
    Value i2 = Value::matrix(1u, 1u, ValueType::INT32, mr);
    i2.dataMut<keel::i32>()[0] = 2;
    Value iq = numkit::math::idivide(i1, i2, "ceil", mr);
    EXPECT_DOUBLE_EQ(iq.toScalar(), 4.0);

    Value ba = numkit::math::bitand_(Value::scalar(12.0, mr), Value::scalar(10.0, mr), mr);
    EXPECT_DOUBLE_EQ(ba.toScalar(), 8.0);
    Value bs = numkit::math::bitshift(Value::scalar(3.0, mr), Value::scalar(2.0, mr), mr);
    EXPECT_DOUBLE_EQ(bs.toScalar(), 12.0);
}

TEST(MathElfunTest, TrigHyperbolicCoordExpAndRounding)
{
    auto *mr = keel::default_allocator();
    Value zero = Value::scalar(0.0, mr);
    EXPECT_NEAR(numkit::math::sin(zero, mr).toScalar(), 0.0, 1e-12);
    EXPECT_NEAR(numkit::math::cos(zero, mr).toScalar(), 1.0, 1e-12);
    EXPECT_NEAR(numkit::math::sind(Value::scalar(30.0, mr), mr).toScalar(), 0.5, 1e-12);
    EXPECT_NEAR(numkit::math::cospi(Value::scalar(1.0, mr), mr).toScalar(), -1.0, 1e-12);
    EXPECT_NEAR(numkit::math::sech(zero, mr).toScalar(), 1.0, 1e-12);
    EXPECT_NEAR(numkit::math::deg2rad(Value::scalar(180.0, mr), mr).toScalar(), keel::kPi, 1e-12);

    auto pol = numkit::math::cart2pol(Value::scalar(3.0, mr), Value::scalar(4.0, mr), mr);
    EXPECT_NEAR(pol.rho.toScalar(), 5.0, 1e-12);
    auto cart = numkit::math::pol2cart(pol.theta, pol.rho, mr);
    EXPECT_NEAR(cart.x.toScalar(), 3.0, 1e-12);
    EXPECT_NEAR(cart.y.toScalar(), 4.0, 1e-12);

    EXPECT_NEAR(numkit::math::exp(zero, mr).toScalar(), 1.0, 1e-12);
    EXPECT_NEAR(numkit::math::hypot(Value::scalar(3.0, mr), Value::scalar(4.0, mr), mr).toScalar(), 5.0, 1e-12);
    EXPECT_NEAR(numkit::math::nthroot(Value::scalar(-8.0, mr), Value::scalar(3.0, mr), mr).toScalar(), -2.0, 1e-12);
    EXPECT_DOUBLE_EQ(numkit::math::roundN(Value::scalar(12.345, mr), 2, false, mr).toScalar(), 12.35);
    EXPECT_DOUBLE_EQ(numkit::math::mod(Value::scalar(-1.0, mr), Value::scalar(3.0, mr), mr).toScalar(), 2.0);
    EXPECT_DOUBLE_EQ(numkit::math::rem(Value::scalar(-1.0, mr), Value::scalar(3.0, mr), mr).toScalar(), -1.0);
}

TEST(MathElfunTest, ComplexCplxpairUnwrapAndHintReuse)
{
    auto *mr = keel::default_allocator();
    Value v = Value::matrix(1u, 4u, ValueType::COMPLEX, mr);
    v.dataMut<keel::c64>()[0] = {1.0, -2.0};
    v.dataMut<keel::c64>()[1] = {3.0, 0.0};
    v.dataMut<keel::c64>()[2] = {1.0, 2.0};
    v.dataMut<keel::c64>()[3] = {0.0, 0.0};

    Value cp = numkit::math::cplxpair(v, mr);
    EXPECT_EQ(cp.type(), ValueType::COMPLEX);
    EXPECT_DOUBLE_EQ(cp.data<keel::c64>()[0].real(), 1.0);
    EXPECT_DOUBLE_EQ(cp.data<keel::c64>()[0].imag(), -2.0);
    EXPECT_DOUBLE_EQ(cp.data<keel::c64>()[1].real(), 1.0);
    EXPECT_DOUBLE_EQ(cp.data<keel::c64>()[1].imag(), 2.0);
    EXPECT_DOUBLE_EQ(cp.data<keel::c64>()[2].real(), 0.0);
    EXPECT_DOUBLE_EQ(cp.data<keel::c64>()[3].real(), 3.0);

    Value x = Value::matrix(1u, 3u, ValueType::DOUBLE, mr);
    x.dataMut<keel::f64>()[0] = 0.0;
    x.dataMut<keel::f64>()[1] = 1.0;
    x.dataMut<keel::f64>()[2] = 2.0;
    Value hint = Value::matrix(1u, 3u, ValueType::DOUBLE, mr);
    const keel::f64 *hintPtr = hint.data<keel::f64>();
    Value res = numkit::math::sin(x, &hint, mr);
    EXPECT_EQ(res.data<keel::f64>(), hintPtr);
    EXPECT_NEAR(res.data<keel::f64>()[1], keel::sin(1.0), 1e-12);
}

} // namespace
