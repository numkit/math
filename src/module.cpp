// Global registration of all math, elfun, ops, datafun, datatypes, and elmat builtins via compile-time sys::entry.

#include "math_elfun_internal.hpp"
#include "math_internal.hpp"

#include <keel/algo.h>
#include <keel/ref.h>
#include <numkit/math.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/tensor_ops.hpp>

namespace numkit::math {
namespace {

using sys::entry;
using sys::entryHint;
using sys::entryMulti;
using sys::entryMultiOpts;
using sys::entryMultiOptsCtx;
using sys::entryMultiOptsRng;
using sys::entryN;
using sys::entryNCtx;
using sys::entryOpts;
using sys::entryOptsRng;

using IsSortedOptsFn = Value (*)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using IsSortedRowsOptsFn = Value (*)(const Value &, keel::ArrayRef<Value>, keel::Allocator *);
using LimitLikeFn = Value (*)(const Value &, const Value &, keel::Allocator *);
constexpr keel::usize kMaxRank = keel::usize{Dims::kMaxRank};

Value epsEntry(const Value &x, const Value &proto, keel::Allocator *mr)
{
    return numkit::epsEntry(x, proto, mr);
}

void rngEntry(keel::ArrayRef<Value> opts, RngContext *rngCtx,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const Value seedOrMode = opts.empty() ? Value() : opts[0];
    const auto rest = opts.size() > 1u ? opts.slice(1) : keel::ArrayRef<Value>{};
    rng(seedOrMode, rest, rngCtx, outs, mr);
}

const BuiltinEntry kMathBuiltins[] = {
// Polynomials (14)
    entry<"poly", &poly>(),
    entry<"roots", &roots>(),
    entryMulti<"polyder", 1u, 2u, 2u, &polyder>(),
    entry<"polyint", &polyint, 1u>(),
    entryMulti<"polyval", 2u, 4u, 2u, &polyval>(),
    entry<"polyvalm", &polyvalm>(),
    entryMulti<"polyfit", 3u, 3u, 3u, &polyfit>(),
    entryMulti<"polydiv", 2u, 2u, 2u, &polydiv>(),
    entryMulti<"residue", 2u, 4u, 3u, &residue>(),
    entryMulti<"residuez", 2u, 3u, 3u, &residuez>(),
    entryMulti<"tf2zp", 2u, 2u, 3u, &tf2zp>(),
    entryMulti<"zp2tf", 3u, 3u, 2u, &zp2tf>(),
    entryMulti<"padecoef", 1u, 2u, 2u, &padecoef>(),
    entryMulti<"latc2tf", 1u, 2u, 2u, &latc2tf>(),

    // Interpolation & Piecewise Polynomials (12)
    entry<"interp1", &interp1, 2u>(),
    entry<"interp2", &interp2, 3u>(),
    entry<"interp3", &interp3, 1u>(),
    entry<"interpn", &interpn, 1u>(),
    entry<"pchip", &pchip, 2u>(),
    entry<"makima", &makima, 2u>(),
    entry<"spline", &spline, 2u>(),
    entry<"mkpp", &mkpp, 2u>(),
    entryMulti<"unmkpp", 1u, 1u, 5u, &unmkpp>(),
    entry<"ppval", &ppval>(),
    entryMultiOpts<"griddata", 5u, 3u, &griddata>(),
    entry<"griddatan", &griddatan, 3u>(),

// Quad / finite-diff (9)
    sys::entry<"trapz", &trapz, 1u>(),
    sys::entry<"cumtrapz", &cumtrapz, 1u>(),
    sys::entryMulti<"__gk15_nodes", 0u, 1u, 3u, &gk15Nodes>(),
    sys::entryMultiOptsCtx<"quadgk", 3u, 3u, 2u, &quadgk>(),
    sys::entryOptsCtx<"integral", 3u, 3u, static_cast<Value (*)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::Allocator *)>(&integral)>(),
    sys::entryMultiOptsCtx<"quad", 3u, 3u, 2u, static_cast<void (*)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&quad)>(),
    sys::entryMultiOptsCtx<"quad2d", 5u, 5u, 2u, &quad2d>(),
    sys::entry<"integral2", static_cast<Value (*)(const Value &, const Value &, const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::Allocator *)>(&integral2), 5u, 1u>(),
    sys::entry<"integral3", static_cast<Value (*)(const Value &, const Value &, const Value &, const Value &, const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::Allocator *)>(&integral3), 7u, 1u>(),
    sys::entryMultiOpts<"gradient", 1u, 1u, 32u, &gradient>(),
    sys::entry<"del2", &del2, 1u>(),

    // Geom / matching (8)
    sys::entryMulti<"inpolygon", 4u, 4u, 2u, &inpolygon>(),
    sys::entryMultiOpts<"convhull", 1u, 2u, 2u, &convhull>(),
    sys::entry<"polyarea", &polyarea, 2u>(),
    sys::entryMulti<"boundary", 1u, 4u, 2u, &boundary>(),
    sys::entry<"delaunay", &delaunay, 1u>(),
    sys::entry<"rectint", &rectint>(),
    sys::entryMulti<"dsearchn", 2u, 4u, 2u, &dsearchn>(),
    sys::entryMulti<"matchpairs", 2u, 3u, 3u, &matchpairs>(),
    sys::entryMulti<"assignmentoptimal", 1u, 1u, 2u, &assignmentoptimal>(),

// Special functions (28)
    entry<"airy", &airy, 1u>(),
    entry<"besselh", &besselh, 2u>(),
    entry<"besseli", &besseli, 2u>(),
    entry<"besselj", &besselj, 2u>(),
    entry<"besselk", &besselk, 2u>(),
    entry<"bessely", &bessely, 2u>(),
    entry<"beta", &beta>(),
    entry<"betainc", &betainc, 3u>(),
    entry<"betaincinv", &betaincinv, 3u>(),
    entry<"betaln", &betaln>(),
    entryMulti<"ellipj", 2u, 3u, 3u, &ellipj>(),
    entryMulti<"ellipke", 1u, 2u, 2u, &ellipke>(),
    entry<"erf", &erf>(),
    entry<"erfc", &erfc>(),
    entry<"erfcinv", &erfcinv>(),
    entry<"erfcx", &erfcx>(),
    entry<"erfinv", &erfinv>(),
    entry<"expint", &expint>(),
    entry<"gamma", &gamma>(),
    entry<"gammainc", &gammainc, 2u>(),
    entry<"gammaincinv", &gammaincinv, 2u>(),
    entry<"gammaln", &gammaln>(),
    entry<"legendre", &legendre, 2u>(),
    entry<"psi", &psi, 1u>(),
    entry<"heaviside", &heaviside>(),
    entry<"sinint", &sinint>(),
    entry<"cosint", &cosint>(),
    entry<"lambertw", &lambertw, 1u>(),

    // Combinatorics, number theory & graph ordering (12)
    entry<"factor", &factor>(),
    entry<"factorial", &factorial>(),
    entryMulti<"gcd", 2u, 2u, 3u, &gcd>(),
    entry<"isprime", &isprime>(),
    entry<"lcm", &lcm>(),
    entry<"nchoosek", &nchoosek>(),
    entry<"perms", &perms>(),
    entry<"primes", &primes>(),
    entry<"colperm", &colperm>(),
    entry<"symrcm", &symrcm>(),
    entryMultiOpts<"rat", 1u, 1u, 2u, &rat>(),
    entryOpts<"rats", 1u, 1u, &rats>(),

// Sets (10)
    sys::entryMultiOpts<"unique", 1u, 1u, 3u, &unique>(),
    sys::entryMultiOpts<"ismember", 2u, 2u, 2u, &ismember>(),
    sys::entryMultiOpts<"union", 2u, 2u, 3u, &setUnion>(),
    sys::entryMultiOpts<"intersect", 2u, 2u, 3u, &intersect>(),
    sys::entryMultiOpts<"setdiff", 2u, 2u, 2u, &setdiff>(),
    sys::entryMultiOpts<"setxor", 2u, 2u, 3u, &setxor>(),
    sys::entry<"allunique", &allunique, 1u>(),
    sys::entry<"numunique", &numunique, 1u>(),
    sys::entryMultiOpts<"ismembertol", 2u, 2u, 2u, &ismembertol>(),
    sys::entryMultiOpts<"uniquetol", 1u, 1u, 3u, &uniquetol>(),

    // Hist / Discretize / Accum (5)
    sys::entryMultiOpts<"histcounts", 1u, 1u, 3u, &histcounts>(),
    sys::entryMultiOpts<"histcounts2", 2u, 2u, 5u, &histcounts2>(),
    sys::entryMulti<"histc", 2u, 3u, 2u, &histc>(),
    sys::entryMultiOpts<"discretize", 2u, 2u, 2u, &discretize>(),
    sys::entry<"accumarray", &accumarray, 2u>(),

    // Group + Neural/Distance (8)
    sys::entryMultiOpts<"findgroups", 1u, 1u, 8u, &findgroups>(),
    sys::entryMultiOptsCtx<"splitapply", 3u, 1u, 8u, &splitapply>(),
    sys::entryMultiOpts<"groupcounts", 1u, 1u, 3u, &groupcounts>(),
    sys::entryMultiOptsCtx<"groupsummary", 3u, 3u, 3u, &groupsummary>(),
    sys::entryMultiOptsCtx<"grouptransform", 3u, 3u, 2u, &grouptransform>(),
    sys::entryMultiOptsCtx<"groupfilter", 3u, 3u, 2u, &groupfilter>(),
    sys::entry<"vec2ind", &vec2ind>(),
    sys::entry<"dist", &dist, 1u>(),

    // Elementary math (elfun)
    entryHint<"sin",       &sin>(),
    entryHint<"cos",       &cos>(),
    entryHint<"tan",       &tan>(),
    entryHint<"asin",      &asin>(),
    entryHint<"acos",      &acos>(),
    entryHint<"atan",      &atan>(),
    entry<"atan2",         &atan2>(),
    entryHint<"sind",      &sind>(),
    entryHint<"cosd",      &cosd>(),
    entryHint<"tand",      &tand>(),
    entryHint<"asind",     &asind>(),
    entryHint<"acosd",     &acosd>(),
    entryHint<"atand",     &atand>(),
    entry<"atan2d",        &atan2d>(),
    entryHint<"sinpi",     &sinpi>(),
    entryHint<"cospi",     &cospi>(),
    entryHint<"sinh",      &sinh>(),
    entryHint<"cosh",      &cosh>(),
    entryHint<"tanh",      &tanh>(),
    entryHint<"asinh",     &asinh>(),
    entryHint<"acosh",     &acosh>(),
    entryHint<"atanh",     &atanh>(),
    entryHint<"sec",       &sec>(),
    entryHint<"csc",       &csc>(),
    entryHint<"cot",       &cot>(),
    entryHint<"sech",      &sech>(),
    entryHint<"csch",      &csch>(),
    entryHint<"coth",      &coth>(),
    entryHint<"secd",      &secd>(),
    entryHint<"cscd",      &cscd>(),
    entryHint<"cotd",      &cotd>(),
    entryHint<"asec",      &asec>(),
    entryHint<"acsc",      &acsc>(),
    entryHint<"acot",      &acot>(),
    entryHint<"asech",     &asech>(),
    entryHint<"acsch",     &acsch>(),
    entryHint<"acoth",     &acoth>(),
    entryHint<"asecd",     &asecd>(),
    entryHint<"acscd",     &acscd>(),
    entryHint<"acotd",     &acotd>(),
    entryHint<"deg2rad",   &deg2rad>(),
    entryHint<"degtorad",  &deg2rad>(),
    entryHint<"rad2deg",   &rad2deg>(),
    entryHint<"radtodeg",  &rad2deg>(),
    entryHint<"wrapToPi",  &wrapToPi>(),
    entryHint<"wrapTo2Pi", &wrapTo2Pi>(),
    entryHint<"wrapTo180", &wrapTo180>(),
    entryHint<"wrapTo360", &wrapTo360>(),
    entryMulti<"cart2pol", 2u, 3u, 3u, &cart2pol>(),
    entryMulti<"pol2cart", 2u, 3u, 3u, &pol2cart>(),
    entryMulti<"cart2sph", 3u, 3u, 3u, &cart2sph>(),
    entryMulti<"sph2cart", 3u, 3u, 3u, &sph2cart>(),
    entryHint<"exp",       &exp>(),
    entryHint<"expm1",     &expm1>(),
    entryHint<"log",       &log>(),
    entryMulti<"log2",     1u, 1u, 2u, &log2>(),
    entryHint<"log10",     &log10>(),
    entryHint<"log1p",     &log1p>(),
    entryN<"pow2",         1u, 2u, &pow2>(),
    entry<"realpow",       &realpow>(),
    entryHint<"reallog",   &reallog>(),
    entryHint<"sqrt",      &sqrt>(),
    entryHint<"realsqrt",  &realsqrt>(),
    entry<"nthroot",       &nthroot>(),
    entry<"hypot",         &hypot>(),
    entryHint<"abs",       &abs>(),
    entryHint<"floor",     &floor>(),
    entryHint<"ceil",      &ceil>(),
    entryOpts<"round",     1u, static_cast<Value (*)(const Value &, keel::ArrayRef<Value>, keel::Allocator *)>(&round)>(),
    entryHint<"fix",       &fix>(),
    entry<"mod",           &mod>(),
    entry<"rem",           &rem>(),
    entryHint<"sign",      &sign>(),
    entryHint<"subplus",   &subplus>(),
    entryHint<"real",      &real>(),
    entryHint<"imag",      &imag>(),
    entryHint<"conj",      &conj>(),
    entryHint<"angle",     &angle>(),
    entryN<"complex",      1u, 2u, &complex>(),
    entryN<"cplxpair",     1u, 3u, static_cast<Value (*)(const Value &, const Value &, const Value &, keel::Allocator *)>(&cplxpair)>(),
    entryN<"unwrap",       1u, 3u, static_cast<Value (*)(const Value &, const Value &, const Value &, keel::Allocator *)>(&unwrap)>(),

    // Elementwise operators & bitwise math (ops + idivide)
    entry<"plus",       &plus>(),
    entry<"minus",      &minus>(),
    entry<"times",      &times>(),
    entry<"rdivide",    &rdivide>(),
    entry<"ldivide",    &ldivide>(),
    entry<"power",      &elementPower>(),
    entry<"eq",         &eq>(),
    entry<"ne",         &ne>(),
    entry<"lt",         &lt>(),
    entry<"le",         &le>(),
    entry<"gt",         &gt>(),
    entry<"ge",         &ge>(),
    entry<"and",        &logical_and>(),
    entry<"or",         &logical_or>(),
    entry<"xor",        &logical_xor>(),
    entry<"uminus",     &uminus>(),
    entry<"uplus",      &uplus>(),
    entry<"not",        &logical_not>(),
    entry<"ctranspose", &ctranspose>(),
    entryN<"bitand",    2u, 3u, &bitand_>(),
    entryN<"bitor",     2u, 3u, &bitor_>(),
    entryN<"bitxor",    2u, 3u, &bitxor_>(),
    entryN<"bitshift",  2u, 3u, &bitshift>(),
    entryN<"bitcmp",    1u, 2u, &bitcmp>(),
    entryN<"bitset",    2u, 4u, &bitset>(),
    entryN<"bitget",    2u, 3u, &bitget>(),
    entryN<"idivide",   2u, 3u, &idivide>(),

    // Reductions, scans & random generators (datafun)
    entryN<"linspace", 2u, 3u, &linspace>(),
    entryN<"logspace", 2u, 3u, &logspace>(),
    entryOptsRng<"rand",     0u, &rand>(),
    entryOptsRng<"randn",    0u, &randn>(),
    entryOptsRng<"randi",    1u, 0u, &randi>(),
    entryOptsRng<"randperm", 1u, 0u, &randperm>(),
    entryMultiOptsRng<"rng", 0u, 0u, 1u, &rngEntry, true>(),
    entryMultiOpts<"max",    1u, 1u, 2u, &max>(),
    entryMultiOpts<"min",    1u, 1u, 2u, &min>(),
    entryOpts<"sum",         1u, &sum>(),
    entryOpts<"prod",        1u, &prod>(),
    entryOpts<"mean",        1u, &mean>(),
    entryOpts<"any",         1u, &any>(),
    entryOpts<"all",         1u, &all>(),
    entryOpts<"cumsum",      1u, &cumsum>(),
    entryOpts<"cumprod",     1u, &cumprod>(),
    entryMultiOpts<"cummax", 1u, 1u, 1u, &cummax>(),
    entryMultiOpts<"cummin", 1u, 1u, 1u, &cummin>(),
    entryOpts<"diff",        1u, &diff>(),
    entry<"full",            &numkit::full>(),

    // Datatypes, predicates & limits (datatypes)
    entry<"double",   &numkit::toDouble>(),
    entry<"single",   &numkit::single>(),
    entry<"int8",     &numkit::int8>(),
    entry<"int16",    &numkit::int16>(),
    entry<"int32",    &numkit::int32>(),
    entry<"int64",    &numkit::int64>(),
    entry<"uint8",    &numkit::uint8>(),
    entry<"uint16",   &numkit::uint16>(),
    entry<"uint32",   &numkit::uint32>(),
    entry<"uint64",   &numkit::uint64>(),
    entry<"logical",           &numkit::logical>(),
    entryN<"cast",     2u, 3u, &numkit::cast>(),
    entry<"swapbytes",         &numkit::swapbytes>(),
    entryN<"typecast", 2u, 2u, &numkit::typecast>(),
    entry<"isnumeric",         &numkit::isnumeric>(),
    entry<"islogical",         &numkit::islogical>(),
    entry<"ischar",            &numkit::ischar>(),
    entry<"isstr",             &numkit::ischar>(),
    entry<"isstring",          &numkit::isstring>(),
    entry<"iscell",            &numkit::iscell>(),
    entry<"isstruct",          &numkit::isstruct>(),
    entry<"isempty",           &numkit::isempty>(),
    entry<"isscalar",          &numkit::isscalar>(),
    entry<"isreal",            &isreal>(),
    entry<"isinteger",         &numkit::isinteger>(),
    entry<"isfloat",           &numkit::isfloat>(),
    entry<"issingle",          &numkit::issingle>(),
    entry<"issparse",          &numkit::issparse>(),
    entry<"isnan",             &numkit::isnan>(),
    entry<"isinf",             &numkit::isinf>(),
    entry<"isfinite",          &numkit::isfinite>(),
    entryN<"ismissing", 1u, 2u, &numkit::ismissing>(),
    entry<"anymissing",        &numkit::anymissing>(),
    entry<"standardizeMissing",&numkit::standardizeMissing>(),
    entry<"isvector",          &numkit::isvector>(),
    entry<"isrow",             &numkit::isrow>(),
    entry<"iscolumn",          &numkit::iscolumn>(),
    entry<"ismatrix",          &numkit::ismatrix>(),
    entryOpts<"issorted", 1u, static_cast<IsSortedOptsFn>(&numkit::issorted)>(),
    entryOpts<"issortedrows", 1u, static_cast<IsSortedRowsOptsFn>(&numkit::issortedrows)>(),
    entryMulti<"isuniform", 1u, 1u, 2u, static_cast<void (*)(const Value &, keel::MutArrayRef<Value>, keel::Allocator *)>(&numkit::isuniform)>(),
    entryN<"flintmax", 0u, 2u, static_cast<LimitLikeFn>(&numkit::flintmax)>(),
    entryN<"intmax",   0u, 2u, static_cast<LimitLikeFn>(&numkit::intmax)>(),
    entryN<"intmin",   0u, 2u, static_cast<LimitLikeFn>(&numkit::intmin)>(),
    entryN<"realmax",  0u, 2u, static_cast<LimitLikeFn>(&numkit::realmax)>(),
    entryN<"realmin",  0u, 2u, static_cast<LimitLikeFn>(&numkit::realmin)>(),
    entry<"allfinite",         &numkit::allfinite>(),
    entry<"anynan",            &numkit::anynan>(),
    entryOpts<"isequal",  2u, 0u, &numkit::isequal>(),
    entryOpts<"isequaln", 2u, 0u, &numkit::isequaln>(),
    entry<"validateattributes", &numkit::validateattributes, 3u>(),

    // Elementary matrices, shapes, sorting, find, surfaces & freqspace (elmat + freqspace)
    entryN<"circshift",  2u, 3u, &circshift>(),
    entryMulti<"cylinder", 0u, 2u, 3u, &cylinder>(),
    entryMulti<"ellipsoid", 6u, 7u, 3u, &ellipsoid>(),
    entryOpts<"eye",     0u, 0u, &numkit::eye>(),
    entryOpts<"false",   0u, &numkit::falseArray>(),
    entryMulti<"find",   1u, 3u, 3u, &numkit::find>(),
    entryN<"flip",       1u, 2u, &numkit::flip>(),
    entryN<"flipdim",    1u, 2u, &numkit::flip>(),
    entry<"fliplr",      &numkit::fliplr>(),
    entry<"flipud",      &numkit::flipud>(),
    entryMulti<"freqspace", 1u, 2u, 2u, &freqspace>(),
    entryN<"ichol",      1u, 2u, &numkit::ichol>(),
    entryMulti<"ind2sub", 2u, 2u, kMaxRank, &numkit::ind2sub>(),
    entryOpts<"inf",     0u, &numkit::infArray>(),
    entryOpts<"Inf",     0u, &numkit::infArray>(),
    entryN<"ipermute",   2u, 2u, &numkit::ipermute>(),
    entry<"length",      &numkit::length>(),
    entryMulti<"meshgrid", 1u, 3u, 3u, &meshgrid>(),
    entryOpts<"missing", 0u, &numkit::nanArray>(),
    entryOpts<"nan",     0u, &numkit::nanArray>(),
    entryOpts<"NaN",     0u, &numkit::nanArray>(),
    entryMultiOpts<"ndgrid", 1u, kMaxRank, &ndgrid>(),
    entry<"ndims",       &numkit::ndims>(),
    entry<"nnz",         &numkit::nnz>(),
    entry<"nonzeros",    &numkit::nonzeros>(),
    entry<"numel",       &numkit::numel>(),
    entryOpts<"ones",    0u, &numkit::ones>(),
    entryMulti<"peaks",  0u, 1u, 3u, &peaks>(),
    entryN<"permute",    2u, 2u, &numkit::permute>(),
    entryN<"repelem",    2u, 3u, &numkit::repelem>(),
    entryOpts<"repmat",  2u, &numkit::repmat>(),
    entryOpts<"reshape", 2u, &numkit::reshape>(),
    entryOpts<"resize",  2u, &numkit::resize>(),
    entryN<"rot90",      1u, 2u, &numkit::rot90>(),
    entryMulti<"shiftdim", 1u, 2u, 2u, &numkit::shiftdim>(),
    entryMultiOpts<"size", 1u, 1u, kMaxRank,
        static_cast<void (*)(const Value &, keel::ArrayRef<Value>, keel::MutArrayRef<Value>, keel::Allocator *)>(&numkit::size)>(),
    entryMultiOpts<"sort", 1u, 2u, &numkit::sort>(),
    entryMultiOpts<"sortrows", 1u, 2u, &numkit::sortrows>(),
    entryOpts<"sparse",  1u, 0u, &numkit::sparse>(),
    entryN<"spalloc",    3u, 3u, static_cast<Value (*)(const Value &, const Value &, const Value &, keel::Allocator *)>(&spalloc)>(),
    entry<"spconvert",   &spconvert>(),
    entryMultiOpts<"spdiags", 0u, 2u, &numkit::spdiags>(),
    entryOpts<"speye",   1u, 0u, &speye>(),
    entryNCtx<"spfun",   2u, 2u, &spfun>(),
    entry<"spones",      &spones>(),
    entry<"nzmax",       &nzmax>(),
    entryMulti<"sphere", 0u, 1u, 3u, &sphere>(),
    entry<"squeeze",     &numkit::squeeze>(),
    entryOpts<"sub2ind", 2u, 1u, &numkit::sub2ind>(),
    entryMultiOpts<"topkrows", 2u, 2u, &numkit::topkrows>(),
    entry<"transpose",   &transposeNC>(),
    entryOpts<"true",    0u, &numkit::trueArray>(),
    entryOptsRng<"rands", 0u, &rands>(),
    entryOpts<"zeros",   0u, &numkit::zeros>(),
    entryOpts<"paddata", 2u, &numkit::paddata>(),
    entryOpts<"trimdata", 2u, &numkit::trimdata>(),
    entryN<"head",       1u, 2u, &numkit::head>(),
    entryN<"tail",       1u, 2u, &numkit::tail>(),
    entryNCtx<"bsxfun",  3u, 3u, &bsxfun>(),
    entryN<"eps",        0u, 2u, &epsEntry>(),
};

template <ValueType T>
Value emptyOfType(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    return makeEmptyOfType(T, args, mr);
}

void registerEmptyNamespaces(PluginContext &ctx)
{
    static constexpr ValueType kTypes[] = {
        ValueType::DOUBLE, ValueType::SINGLE, ValueType::INT8, ValueType::UINT8,
        ValueType::INT16,  ValueType::UINT16, ValueType::INT32, ValueType::UINT32,
        ValueType::INT64,  ValueType::UINT64, ValueType::LOGICAL, ValueType::CELL,
    };
    static constexpr BuiltinEntry kDoubleEmpty[]  = { entryOpts<"empty", 0u, 0u, &emptyOfType<ValueType::DOUBLE>>() };
    static constexpr BuiltinEntry kSingleEmpty[]  = { entryOpts<"empty", 0u, 0u, &emptyOfType<ValueType::SINGLE>>() };
    static constexpr BuiltinEntry kInt8Empty[]    = { entryOpts<"empty", 0u, 0u, &emptyOfType<ValueType::INT8>>() };
    static constexpr BuiltinEntry kUint8Empty[]   = { entryOpts<"empty", 0u, 0u, &emptyOfType<ValueType::UINT8>>() };
    static constexpr BuiltinEntry kInt16Empty[]   = { entryOpts<"empty", 0u, 0u, &emptyOfType<ValueType::INT16>>() };
    static constexpr BuiltinEntry kUint16Empty[]  = { entryOpts<"empty", 0u, 0u, &emptyOfType<ValueType::UINT16>>() };
    static constexpr BuiltinEntry kInt32Empty[]   = { entryOpts<"empty", 0u, 0u, &emptyOfType<ValueType::INT32>>() };
    static constexpr BuiltinEntry kUint32Empty[]  = { entryOpts<"empty", 0u, 0u, &emptyOfType<ValueType::UINT32>>() };
    static constexpr BuiltinEntry kInt64Empty[]   = { entryOpts<"empty", 0u, 0u, &emptyOfType<ValueType::INT64>>() };
    static constexpr BuiltinEntry kUint64Empty[]  = { entryOpts<"empty", 0u, 0u, &emptyOfType<ValueType::UINT64>>() };
    static constexpr BuiltinEntry kLogicalEmpty[] = { entryOpts<"empty", 0u, 0u, &emptyOfType<ValueType::LOGICAL>>() };
    static constexpr BuiltinEntry kCellEmpty[]    = { entryOpts<"empty", 0u, 0u, &emptyOfType<ValueType::CELL>>() };
    struct EmptyNsReg { keel::StringRef ns; keel::ArrayRef<BuiltinEntry> entries; };
    const EmptyNsReg kRegs[] = {
        {"double", kDoubleEmpty},   {"single", kSingleEmpty}, {"int8", kInt8Empty},
        {"uint8", kUint8Empty},     {"int16", kInt16Empty},   {"uint16", kUint16Empty},
        {"int32", kInt32Empty},     {"uint32", kUint32Empty}, {"int64", kInt64Empty},
        {"uint64", kUint64Empty},   {"logical", kLogicalEmpty},{"cell", kCellEmpty},
    };
    keel::for_each(keel::ArrayRef<const EmptyNsReg>(kRegs, sizeof(kRegs) / sizeof(kRegs[0])),
                   [&](const EmptyNsReg &r) { ctx.registerFunctions(r.ns, r.entries); });
}

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions("", keel::ArrayRef<BuiltinEntry>(kMathBuiltins));
    registerEmptyNamespaces(ctx);
    detail::registerMathHelpers(ctx);
    detail::registerMathHelpAndLoops(ctx);
    detail::registerRandStreamClass(ctx);
}

} // namespace numkit::math
