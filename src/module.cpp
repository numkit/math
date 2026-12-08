// Global registration of all applied-math builtins via compile-time sys::entry.

#include <numkit/math.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

namespace numkit::math {
namespace {

using sys::entry;
using sys::entryMulti;
using sys::entryMultiOpts;
using sys::entryMultiOptsCtx;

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
    entryMulti<"residue", 2u, 3u, 3u, &residue>(),
    entryMulti<"residuez", 2u, 3u, 3u, &residuez>(),
    entryMulti<"tf2zp", 2u, 2u, 3u, &tf2zp>(),
    entryMulti<"zp2tf", 3u, 3u, 2u, &zp2tf>(),
    entryMulti<"padecoef", 2u, 2u, 2u, &padecoef>(),
    entryMulti<"latc2tf", 1u, 2u, 2u, &latc2tf>(),

    // Interpolation & Piecewise Polynomials (12)
    entry<"interp1", &interp1, 2u>(),
    entry<"interp2", &interp2, 3u>(),
    entry<"interp3", &interp3, 4u>(),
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
    sys::entryMultiOptsCtx<"quad2d", 5u, 5u, 2u, &quad2d>(),
    sys::entry<"integral2", static_cast<Value (*)(const Value &, const Value &, const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::Allocator *)>(&integral2), 5u, 1u>(),
    sys::entry<"integral3", static_cast<Value (*)(const Value &, const Value &, const Value &, const Value &, const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::Allocator *)>(&integral3), 7u, 1u>(),
    sys::entryMultiOpts<"gradient", 1u, 1u, 32u, &gradient>(),
    sys::entry<"del2", &del2, 1u>(),

    // Geom / matching (8)
    sys::entryMulti<"inpolygon", 4u, 4u, 2u, &inpolygon>(),
    sys::entryMultiOpts<"convhull", 1u, 2u, 2u, &convhull>(),
    sys::entry<"polyarea", &polyarea, 2u>(),
    sys::entryMulti<"boundary", 1u, 3u, 2u, &boundary>(),
    sys::entry<"delaunay", &delaunay, 1u>(),
    sys::entryMulti<"dsearchn", 2u, 4u, 2u, &dsearchn>(),
    sys::entryMulti<"matchpairs", 2u, 3u, 3u, &matchpairs>(),
    sys::entryMulti<"assignmentoptimal", 1u, 1u, 2u, &assignmentoptimal>(),

// Special functions (28)
    entryMulti<"airy", 1u, 3u, 2u, &airy>(),
    entryMulti<"besselh", 2u, 4u, 2u, &besselh>(),
    entryMulti<"besseli", 2u, 3u, 2u, &besseli>(),
    entryMulti<"besselj", 2u, 3u, 2u, &besselj>(),
    entryMulti<"besselk", 2u, 3u, 2u, &besselk>(),
    entryMulti<"bessely", 2u, 3u, 2u, &bessely>(),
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

    // Combinatorics, number theory & graph ordering (10)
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
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions("", keel::ArrayRef<BuiltinEntry>(kMathBuiltins));
}

} // namespace numkit::math
