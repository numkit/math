#include <numkit/math.hpp>

#include <numkit/sys/elfun.hpp>

namespace numkit::math {

Value sin(const Value &x, keel::Allocator *mr) { return sys::sin(x, mr); }
Value cos(const Value &x, keel::Allocator *mr) { return sys::cos(x, mr); }
Value tan(const Value &x, keel::Allocator *mr) { return sys::tan(x, mr); }
Value asin(const Value &x, keel::Allocator *mr) { return sys::asin(x, mr); }
Value acos(const Value &x, keel::Allocator *mr) { return sys::acos(x, mr); }
Value atan(const Value &x, keel::Allocator *mr) { return sys::atan(x, mr); }
Value atan2(const Value &y, const Value &x, keel::Allocator *mr) { return sys::atan2(y, x, mr); }
Value sec(const Value &x, keel::Allocator *mr) { return sys::sec(x, mr); }
Value csc(const Value &x, keel::Allocator *mr) { return sys::csc(x, mr); }
Value cot(const Value &x, keel::Allocator *mr) { return sys::cot(x, mr); }
Value asec(const Value &x, keel::Allocator *mr) { return sys::asec(x, mr); }
Value acsc(const Value &x, keel::Allocator *mr) { return sys::acsc(x, mr); }
Value acot(const Value &x, keel::Allocator *mr) { return sys::acot(x, mr); }

Value sind(const Value &x, keel::Allocator *mr) { return sys::sind(x, mr); }
Value cosd(const Value &x, keel::Allocator *mr) { return sys::cosd(x, mr); }
Value tand(const Value &x, keel::Allocator *mr) { return sys::tand(x, mr); }
Value asind(const Value &x, keel::Allocator *mr) { return sys::asind(x, mr); }
Value acosd(const Value &x, keel::Allocator *mr) { return sys::acosd(x, mr); }
Value atand(const Value &x, keel::Allocator *mr) { return sys::atand(x, mr); }
Value atan2d(const Value &y, const Value &x, keel::Allocator *mr) { return sys::atan2d(y, x, mr); }
Value secd(const Value &x, keel::Allocator *mr) { return sys::secd(x, mr); }
Value cscd(const Value &x, keel::Allocator *mr) { return sys::cscd(x, mr); }
Value cotd(const Value &x, keel::Allocator *mr) { return sys::cotd(x, mr); }
Value asecd(const Value &x, keel::Allocator *mr) { return sys::asecd(x, mr); }
Value acscd(const Value &x, keel::Allocator *mr) { return sys::acscd(x, mr); }
Value acotd(const Value &x, keel::Allocator *mr) { return sys::acotd(x, mr); }
Value sinpi(const Value &x, keel::Allocator *mr) { return sys::sinpi(x, mr); }
Value cospi(const Value &x, keel::Allocator *mr) { return sys::cospi(x, mr); }

Value deg2rad(const Value &x, keel::Allocator *mr) { return sys::deg2rad(x, mr); }
Value rad2deg(const Value &x, keel::Allocator *mr) { return sys::rad2deg(x, mr); }
Value wrapToPi(const Value &x, keel::Allocator *mr) { return sys::wrapToPi(x, mr); }
Value wrapTo2Pi(const Value &x, keel::Allocator *mr) { return sys::wrapTo2Pi(x, mr); }
Value wrapTo180(const Value &x, keel::Allocator *mr) { return sys::wrapTo180(x, mr); }
Value wrapTo360(const Value &x, keel::Allocator *mr) { return sys::wrapTo360(x, mr); }

Value sinh(const Value &x, keel::Allocator *mr) { return sys::sinh(x, mr); }
Value cosh(const Value &x, keel::Allocator *mr) { return sys::cosh(x, mr); }
Value tanh(const Value &x, keel::Allocator *mr) { return sys::tanh(x, mr); }
Value asinh(const Value &x, keel::Allocator *mr) { return sys::asinh(x, mr); }
Value acosh(const Value &x, keel::Allocator *mr) { return sys::acosh(x, mr); }
Value atanh(const Value &x, keel::Allocator *mr) { return sys::atanh(x, mr); }
Value sech(const Value &x, keel::Allocator *mr) { return sys::sech(x, mr); }
Value csch(const Value &x, keel::Allocator *mr) { return sys::csch(x, mr); }
Value coth(const Value &x, keel::Allocator *mr) { return sys::coth(x, mr); }
Value asech(const Value &x, keel::Allocator *mr) { return sys::asech(x, mr); }
Value acsch(const Value &x, keel::Allocator *mr) { return sys::acsch(x, mr); }
Value acoth(const Value &x, keel::Allocator *mr) { return sys::acoth(x, mr); }

PolarPair cart2pol(const Value &x, const Value &y, keel::Allocator *mr) { return sys::cart2pol(x, y, mr); }
CylTriple cart2pol(const Value &x, const Value &y, const Value &z, keel::Allocator *mr) { return sys::cart2pol(x, y, z, mr); }
Value cart2pol(keel::ArrayRef<Value> args, keel::Allocator *mr) { return sys::cart2pol(args, mr); }
void cart2pol(const Value &x, const Value &y, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { sys::cart2pol(x, y, z, outs, mr); }

CartPair pol2cart(const Value &theta, const Value &rho, keel::Allocator *mr) { return sys::pol2cart(theta, rho, mr); }
CartTriple pol2cart(const Value &theta, const Value &rho, const Value &z, keel::Allocator *mr) { return sys::pol2cart(theta, rho, z, mr); }
Value pol2cart(keel::ArrayRef<Value> args, keel::Allocator *mr) { return sys::pol2cart(args, mr); }
void pol2cart(const Value &theta, const Value &rho, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { sys::pol2cart(theta, rho, z, outs, mr); }

SphTriple cart2sph(const Value &x, const Value &y, const Value &z, keel::Allocator *mr) { return sys::cart2sph(x, y, z, mr); }
Value cart2sph(keel::ArrayRef<Value> args, keel::Allocator *mr) { return sys::cart2sph(args, mr); }
void cart2sph(const Value &x, const Value &y, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { sys::cart2sph(x, y, z, outs, mr); }

CartTriple sph2cart(const Value &az, const Value &el, const Value &r, keel::Allocator *mr) { return sys::sph2cart(az, el, r, mr); }
Value sph2cart(keel::ArrayRef<Value> args, keel::Allocator *mr) { return sys::sph2cart(args, mr); }
void sph2cart(const Value &az, const Value &el, const Value &r, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { sys::sph2cart(az, el, r, outs, mr); }

Value exp(const Value &x, keel::Allocator *mr) { return sys::exp(x, mr); }
Value expm1(const Value &x, keel::Allocator *mr) { return sys::expm1(x, mr); }
Value log(const Value &x, keel::Allocator *mr) { return sys::log(x, mr); }
Value log10(const Value &x, keel::Allocator *mr) { return sys::log10(x, mr); }
Value log2(const Value &x, keel::Allocator *mr) { return sys::log2(x, mr); }
void log2(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { sys::log2(x, outs, mr); }
Value log1p(const Value &x, keel::Allocator *mr) { return sys::log1p(x, mr); }
Value pow2(const Value &x, keel::Allocator *mr) { return sys::pow2(x, mr); }
Value pow2(const Value &f, const Value &e, keel::Allocator *mr) { return sys::pow2(f, e, mr); }
Value sqrt(const Value &x, keel::Allocator *mr) { return sys::sqrt(x, mr); }
Value realsqrt(const Value &x, keel::Allocator *mr) { return sys::realsqrt(x, mr); }
Value reallog(const Value &x, keel::Allocator *mr) { return sys::reallog(x, mr); }
Value cbrt(const Value &x, keel::Allocator *mr) { return sys::cbrt(x, mr); }
Value nthroot(const Value &x, const Value &n, keel::Allocator *mr) { return sys::nthroot(x, n, mr); }
Value hypot(const Value &x, const Value &y, keel::Allocator *mr) { return sys::hypot(x, y, mr); }
Value pow(const Value &x, const Value &y, keel::Allocator *mr) { return sys::pow(x, y, mr); }
Value realpow(const Value &x, const Value &y, keel::Allocator *mr) { return sys::realpow(x, y, mr); }

Value real(const Value &x, keel::Allocator *mr) { return sys::real(x, mr); }
Value imag(const Value &x, keel::Allocator *mr) { return sys::imag(x, mr); }
Value conj(const Value &x, keel::Allocator *mr) { return sys::conj(x, mr); }
Value angle(const Value &x, keel::Allocator *mr) { return sys::angle(x, mr); }
Value abs(const Value &x, keel::Allocator *mr) { return sys::abs(x, mr); }
Value complex(const Value &re, keel::Allocator *mr) { return sys::complex(re, mr); }
Value complex(const Value &re, const Value &im, keel::Allocator *mr) { return sys::complex(re, im, mr); }
Value cplxpair(const Value &x, keel::Allocator *mr) { return sys::cplxpair(x, mr); }
Value cplxpair(const Value &x, keel::f64 tol, keel::i32 dim, keel::Allocator *mr) { return sys::cplxpair(x, tol, dim, mr); }
Value cplxpair(const Value &x, const Value &tol, const Value &dim, keel::Allocator *mr) { return sys::cplxpair(x, tol, dim, mr); }
Value sign(const Value &x, keel::Allocator *mr) { return sys::sign(x, mr); }
Value unwrap(const Value &p, keel::f64 tol, keel::i32 dim, keel::Allocator *mr) { return sys::unwrap(p, tol, dim, mr); }
Value isreal(const Value &x, keel::Allocator *mr) { return sys::isreal(x, mr); }

Value round(const Value &x, keel::Allocator *mr) { return sys::round(x, mr); }
Value round(const Value &x, const Value &n, const Value &type, keel::Allocator *mr) { return sys::round(x, n, type, mr); }
Value roundN(const Value &x, keel::i32 n, bool significant, keel::Allocator *mr) { return sys::roundN(x, n, significant, mr); }
Value floor(const Value &x, keel::Allocator *mr) { return sys::floor(x, mr); }
Value ceil(const Value &x, keel::Allocator *mr) { return sys::ceil(x, mr); }
Value fix(const Value &x, keel::Allocator *mr) { return sys::fix(x, mr); }
Value subplus(const Value &x, keel::Allocator *mr) { return sys::subplus(x, mr); }
Value mod(const Value &x, const Value &y, keel::Allocator *mr) { return sys::mod(x, y, mr); }
Value rem(const Value &x, const Value &y, keel::Allocator *mr) { return sys::rem(x, y, mr); }

} // namespace numkit::math
