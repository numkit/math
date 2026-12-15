// src/math_help.cpp
//
// Help topic metadata and pausable VM loop planners (`splitapply`, `bsxfun`) for numkit_math.

#include "math_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>

#include <numkit/sys/plugin.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::math::detail {

namespace {

bool planSplitapply(keel::ArrayRef<Value> args, keel::usize nargout, bool isUserCodeHandle,
                    keel::Allocator *mr, sys::PausableLoopPlan &outPlan)
{
    if (!isUserCodeHandle || args.size() < 3u || nargout > 1u)
        return false;

    const Value &G = args[args.size() - 1u];
    const keel::usize nIn = args.size() - 2u;
    if (nIn == 0u)
        return false;

    const keel::usize n = G.numel();
    keel::ArrayRef<Value> dataArgs = args.slice(1u, nIn);
    if (!keel::all_of(dataArgs, [n](const Value &a) { return a.numel() == n; }))
        return false;

    keel::Allocator *alloc = mr ? mr : keel::default_allocator();
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const keel::ArrayRef<keel::f64> gVals = numkit::coerce::viewDouble(G, scratch);

    struct KeyIdx {
        keel::i32 gid = 0;
        keel::usize pos = 0u;
    };
    keel::Array<KeyIdx> pairs(n, scratch.allocator());
    keel::usize pos = 0u;
    keel::for_each(gVals, [&](keel::f64 gv) {
        pairs[pos] = KeyIdx{keel::as<keel::i32>(gv), pos};
        ++pos;
    });
    keel::sort(pairs.data(), pairs.size(), [](const KeyIdx &a, const KeyIdx &b) noexcept {
        return (a.gid != b.gid) ? (a.gid < b.gid) : (a.pos < b.pos);
    });

    auto groups = keel::make_arc<keel::Array<keel::Array<keel::usize>>>();
    keel::i32 lastGid = 0;
    keel::for_each(pairs.as_ref(), [&](const KeyIdx &ki) {
        if (groups->empty() || lastGid != ki.gid) {
            groups->push_back(keel::Array<keel::usize>());
            lastGid = ki.gid;
        }
        groups->back().push_back(ki.pos);
    });

    auto inputs = keel::make_arc<keel::Array<Value>>();
    inputs->reserve(nIn);
    keel::for_each(dataArgs, [&](const Value &inArg) {
        if (inArg.type() == ValueType::DOUBLE) {
            inputs->push_back(inArg);
        } else {
            Value dv = Value::matrix(n, 1u, ValueType::DOUBLE, alloc);
            numkit::coerce::copyAsDouble(inArg, dv.dataMut<keel::f64>());
            inputs->push_back(keel::move(dv));
        }
    });

    outPlan.handle = args[0];
    outPlan.count = groups->size();
    outPlan.makeArgs = [inputs, groups, alloc](keel::usize i) -> keel::Array<Value> {
        const auto &idxs = (*groups)[i];
        keel::Array<Value> callArgs;
        callArgs.reserve(inputs->size());
        keel::for_each(inputs->as_ref(), [&](const Value &col) {
            Value sub = Value::matrix(idxs.size(), 1u, ValueType::DOUBLE, alloc);
            const keel::f64 *src = col.data<keel::f64>();
            keel::transform(idxs.as_ref(), [src](keel::usize srcIdx) { return src[srcIdx]; },
                            keel::MutArrayRef<keel::f64>(sub.dataMut<keel::f64>(), idxs.size()));
            callArgs.push_back(keel::move(sub));
        });
        return callArgs;
    };
    outPlan.pack = [alloc](keel::Array<Value> &results) -> Value {
        Value out = Value::matrix(results.size(), 1u, ValueType::DOUBLE, alloc);
        keel::transform(results.as_ref(), [](const Value &v) { return v.toScalar(); },
                        keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), results.size()));
        return out;
    };
    return true;
}

bool planBsxfun(keel::ArrayRef<Value> args, keel::usize nargout, bool isUserCodeHandle,
                keel::Allocator *, sys::PausableLoopPlan &outPlan)
{
    if (!isUserCodeHandle || args.size() < 3u || nargout > 1u)
        return false;
    Value arg1 = args[1];
    Value arg2 = args[2];
    outPlan.handle = args[0];
    outPlan.count = 1u;
    outPlan.makeArgs = [arg1, arg2](keel::usize) -> keel::Array<Value> {
        keel::Array<Value> callArgs;
        callArgs.reserve(2u);
        callArgs.push_back(arg1);
        callArgs.push_back(arg2);
        return callArgs;
    };
    outPlan.pack = [](keel::Array<Value> &results) -> Value {
        return results.empty() ? Value() : keel::move(results[0]);
    };
    return true;
}

constexpr HelpItem kElmatHelp[] = {
    {"zeros", "zeros(M, N)", "Zeros array"},
    {"ones", "ones(M, N)", "Ones array"},
    {"eye", "eye(N)", "Identity matrix"},
    {"rand", "rand(M, N)", "Uniformly distributed random numbers"},
    {"randn", "randn(M, N)", "Standard normal random numbers"},
    {"randi", "randi(IMAX, M, N)", "Uniform discrete random integers"},
    {"linspace", "linspace(X1, X2, N)", "Linearly spaced vector"},
    {"logspace", "logspace(D1, D2, N)", "Logarithmically spaced vector"},
    {"meshgrid", "[X, Y] = meshgrid(x, y)", "2-D and 3-D coordinate grids"},
    {"ndgrid", "[X1, X2] = ndgrid(x1, x2)", "N-D coordinate grids"},
    {"size", "size(X, [DIM])", "Dimensions of array"},
    {"length", "length(X)", "Length of largest array dimension"},
    {"ndims", "ndims(X)", "Number of dimensions"},
    {"numel", "numel(X)", "Number of elements"},
    {"isempty", "isempty(X)", "True for empty array"},
    {"isequal", "isequal(A, B)", "True if arrays are equal"},
    {"isequaln", "isequaln(A, B)", "True if arrays are equal treating NaNs as equal"},
    {"cat", "cat(DIM, A, B)", "Concatenate arrays along dimension"},
    {"reshape", "reshape(A, M, N)", "Reshape array"},
    {"fliplr", "fliplr(A)", "Flip matrix left-to-right"},
    {"flipud", "flipud(A)", "Flip matrix up-to-down"},
    {"flip", "flip(A, [DIM])", "Reverse elements along dimension"},
    {"rot90", "rot90(A, [K])", "Rotate matrix by 90 degrees"},
    {"repmat", "repmat(A, M, N)", "Replicate and tile array"},
    {"repelem", "repelem(A, R, C)", "Replicate array elements"},
    {"permute", "permute(A, ORDER)", "Permute array dimensions"},
    {"ipermute", "ipermute(B, ORDER)", "Inverse permute array dimensions"},
    {"shiftdim", "shiftdim(A, N)", "Shift array dimensions"},
    {"circshift", "circshift(A, K)", "Circularly shift array elements"},
    {"squeeze", "squeeze(A)", "Remove singleton dimensions"},
    {"find", "[row, col, v] = find(X)", "Find indices of non-zero elements"},
    {"sub2ind", "sub2ind(SZ, I, J)", "Linear index from subscripts"},
    {"ind2sub", "[I, J] = ind2sub(SZ, IND)", "Subscripts from linear index"},
    {"bsxfun", "bsxfun(FUN, A, B)", "Binary singleton expansion function"},
    {"eps", "eps([X])", "Floating-point relative accuracy"},
    {"inf", "inf([M, N])", "IEEE positive infinity"},
    {"nan", "nan([M, N])", "IEEE Not-a-Number"},
    {"true", "true(M, N)", "Logical true array"},
    {"false", "false(M, N)", "Logical false array"},
};

constexpr HelpItem kElfunHelp[] = {
    {"sin", "sin(X)", "Sine of argument in radians"},
    {"cos", "cos(X)", "Cosine of argument in radians"},
    {"tan", "tan(X)", "Tangent of argument in radians"},
    {"asin", "asin(X)", "Inverse sine"},
    {"acos", "acos(X)", "Inverse cosine"},
    {"atan", "atan(X)", "Inverse tangent"},
    {"atan2", "atan2(Y, X)", "Four-quadrant inverse tangent"},
    {"sinh", "sinh(X)", "Hyperbolic sine"},
    {"cosh", "cosh(X)", "Hyperbolic cosine"},
    {"tanh", "tanh(X)", "Hyperbolic tangent"},
    {"hypot", "hypot(A, B)", "Square root of sum of squares"},
    {"deg2rad", "deg2rad(D)", "Convert degrees to radians"},
    {"rad2deg", "rad2deg(R)", "Convert radians to degrees"},
    {"exp", "exp(X)", "Exponential e^x"},
    {"log", "log(X)", "Natural logarithm"},
    {"log10", "log10(X)", "Base-10 logarithm"},
    {"log2", "log2(X)", "Base-2 logarithm"},
    {"sqrt", "sqrt(X)", "Square root"},
    {"nthroot", "nthroot(X, N)", "Real nth root"},
    {"abs", "abs(X)", "Absolute value and complex magnitude"},
    {"angle", "angle(Z)", "Phase angle"},
    {"complex", "complex(A, B)", "Construct complex array"},
    {"conj", "conj(X)", "Complex conjugate"},
    {"real", "real(X)", "Real part"},
    {"imag", "imag(X)", "Imaginary part"},
    {"sign", "sign(X)", "Signum function"},
    {"unwrap", "unwrap(P)", "Unwrap phase angles"},
    {"floor", "floor(X)", "Round toward minus infinity"},
    {"ceil", "ceil(X)", "Round toward plus infinity"},
    {"round", "round(X)", "Round to nearest integer"},
    {"fix", "fix(X)", "Round toward zero"},
    {"mod", "mod(X, Y)", "Modulus after division"},
    {"rem", "rem(X, Y)", "Remainder after division"},
};

constexpr HelpItem kDatafunHelp[] = {
    {"max", "max(A, [], DIM)", "Largest elements in array"},
    {"min", "min(A, [], DIM)", "Smallest elements in array"},
    {"mean", "mean(A, [DIM])", "Average value"},
    {"median", "median(A, [DIM])", "Median value"},
    {"std", "std(A, [W, DIM])", "Standard deviation"},
    {"var", "var(A, [W, DIM])", "Variance"},
    {"sum", "sum(A, [DIM])", "Sum of elements"},
    {"prod", "prod(A, [DIM])", "Product of elements"},
    {"cumsum", "cumsum(A, [DIM])", "Cumulative sum"},
    {"cumprod", "cumprod(A, [DIM])", "Cumulative product"},
    {"cummax", "cummax(A, [DIM])", "Cumulative maximum"},
    {"cummin", "cummin(A, [DIM])", "Cumulative minimum"},
    {"diff", "diff(X, [N, DIM])", "Differences and approximate derivatives"},
    {"gradient", "gradient(F)", "Numerical gradient"},
    {"trapz", "trapz(X, Y)", "Trapezoidal numerical integration"},
    {"cumtrapz", "cumtrapz(X, Y)", "Cumulative trapezoidal integration"},
    {"corrcoef", "corrcoef(X, Y)", "Correlation coefficients"},
    {"cov", "cov(X, Y)", "Covariance matrix"},
    {"sort", "sort(A, [DIM, MODE])", "Sort array elements"},
    {"sortrows", "sortrows(A, [COL])", "Sort matrix rows"},
    {"issorted", "issorted(A, [DIM])", "Test if sorted"},
    {"accumarray", "accumarray(SUBS, VALS, ...)", "Construct array by accumulation"},
    {"splitapply", "splitapply(FUN, X, G)", "Split data into groups and apply function"},
};

constexpr HelpItem kSpecfunHelp[] = {
    {"besselj", "besselj(NU, Z)", "Bessel function of the first kind"},
    {"bessely", "bessely(NU, Z)", "Bessel function of the second kind"},
    {"besseli", "besseli(NU, Z)", "Modified Bessel function of first kind"},
    {"besselk", "besselk(NU, Z)", "Modified Bessel function of second kind"},
    {"besselh", "besselh(M, NU, Z)", "Hankel functions"},
    {"airy", "airy(K, Z)", "Airy functions"},
    {"gamma", "gamma(X)", "Gamma function"},
    {"gammainc", "gammainc(X, A)", "Incomplete gamma function"},
    {"gammaln", "gammaln(X)", "Logarithm of gamma function"},
    {"psi", "psi(K, X)", "Digamma and polygamma functions"},
    {"beta", "beta(Z, W)", "Beta function"},
    {"betainc", "betainc(X, A, B)", "Incomplete beta function"},
    {"betaln", "betaln(Z, W)", "Logarithm of beta function"},
    {"erf", "erf(X)", "Error function"},
    {"erfc", "erfc(X)", "Complementary error function"},
    {"erfinv", "erfinv(X)", "Inverse error function"},
    {"erfcinv", "erfcinv(X)", "Inverse complementary error function"},
    {"ellipke", "ellipke(M)", "Complete elliptic integrals"},
    {"ellipj", "ellipj(U, M)", "Jacobi elliptic functions"},
    {"gcd", "gcd(A, B)", "Greatest common divisor"},
    {"lcm", "lcm(A, B)", "Least common multiple"},
    {"factor", "factor(N)", "Prime factors"},
    {"isprime", "isprime(X)", "True for prime numbers"},
    {"primes", "primes(N)", "Primes <= N"},
    {"nchoosek", "nchoosek(N, K)", "Binomial coefficient / combinations"},
    {"factorial", "factorial(N)", "Factorial n!"},
};

constexpr HelpItem kPolyfunHelp[] = {
    {"poly", "poly(R)", "Polynomial with specified roots"},
    {"roots", "roots(P)", "Polynomial roots"},
    {"polyval", "polyval(P, X)", "Evaluate polynomial"},
    {"polyvalm", "polyvalm(P, A)", "Evaluate matrix polynomial"},
    {"polyfit", "polyfit(X, Y, N)", "Polynomial curve fitting"},
    {"polyder", "polyder(P)", "Differentiate polynomial"},
    {"polyint", "polyint(P, [C])", "Integrate polynomial analytically"},
    {"interp1", "interp1(X, Y, XI, [METHOD])", "1-D data interpolation"},
    {"interp2", "interp2(X, Y, Z, XI, YI)", "2-D grid interpolation"},
    {"interp3", "interp3(X, Y, Z, V, XI, YI, ZI)", "3-D volume interpolation"},
    {"interpn", "interpn(...)", "N-D gridded interpolation"},
    {"griddata", "griddata(X, Y, Z, XI, YI)", "Interpolate scattered 2-D data"},
    {"spline", "spline(X, Y, XX)", "Cubic spline interpolation"},
    {"pchip", "pchip(X, Y, XX)", "Shape-preserving cubic interpolation"},
};

} // namespace

void registerMathHelpAndLoops(PluginContext &ctx)
{
    ctx.registerPausableLoop("splitapply", sys::PausableLoopPlanner(&planSplitapply));
    ctx.registerPausableLoop("bsxfun",     sys::PausableLoopPlanner(&planBsxfun));

    ctx.registerHelpTopic("elmat", "Elementary matrices and matrix manipulation.",
                          false, keel::ArrayRef<HelpItem>(kElmatHelp));
    ctx.registerHelpTopic("elfun", "Elementary math functions.",
                          false, keel::ArrayRef<HelpItem>(kElfunHelp));
    ctx.registerHelpTopic("datafun", "Data analysis and summary statistics.",
                          false, keel::ArrayRef<HelpItem>(kDatafunHelp));
    ctx.registerHelpTopic("specfun", "Special mathematical functions.",
                          false, keel::ArrayRef<HelpItem>(kSpecfunHelp));
    ctx.registerHelpTopic("polyfun", "Polynomials and interpolation.",
                          false, keel::ArrayRef<HelpItem>(kPolyfunHelp));
}

} // namespace numkit::math::detail
