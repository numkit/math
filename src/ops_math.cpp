#include <numkit/math.hpp>

#include <numkit/sys/ops.hpp>

namespace numkit::math {

Value plus(const Value &a, const Value &b, keel::Allocator *mr) { return sys::plus(a, b, mr); }
Value minus(const Value &a, const Value &b, keel::Allocator *mr) { return sys::minus(a, b, mr); }
Value times(const Value &a, const Value &b, keel::Allocator *mr) { return sys::times(a, b, mr); }
Value rdivide(const Value &a, const Value &b, keel::Allocator *mr) { return sys::rdivide(a, b, mr); }
Value ldivide(const Value &a, const Value &b, keel::Allocator *mr) { return sys::ldivide(a, b, mr); }
Value elementPower(const Value &a, const Value &b, keel::Allocator *mr) { return sys::elementPower(a, b, mr); }
Value power(const Value &a, const Value &b, keel::Allocator *mr) { return sys::power(a, b, mr); }
Value idivide(const Value &a, const Value &b, keel::StringRef mode, keel::Allocator *mr) { return sys::idivide(a, b, mode, mr); }
Value idivide(const Value &a, const Value &b, const Value &opt, keel::Allocator *mr) { return sys::idivide(a, b, opt, mr); }

Value uplus(const Value &a, keel::Allocator *mr) { return sys::uplus(a, mr); }
Value uminus(const Value &a, keel::Allocator *mr) { return sys::uminus(a, mr); }
Value transposeNC(const Value &a, keel::Allocator *mr) { return sys::transposeNC(a, mr); }
Value ctranspose(const Value &a, keel::Allocator *mr) { return sys::ctranspose(a, mr); }

Value eq(const Value &a, const Value &b, keel::Allocator *mr) { return sys::eq(a, b, mr); }
Value ne(const Value &a, const Value &b, keel::Allocator *mr) { return sys::ne(a, b, mr); }
Value lt(const Value &a, const Value &b, keel::Allocator *mr) { return sys::lt(a, b, mr); }
Value le(const Value &a, const Value &b, keel::Allocator *mr) { return sys::le(a, b, mr); }
Value gt(const Value &a, const Value &b, keel::Allocator *mr) { return sys::gt(a, b, mr); }
Value ge(const Value &a, const Value &b, keel::Allocator *mr) { return sys::ge(a, b, mr); }

Value logical_and(const Value &a, const Value &b, keel::Allocator *mr) { return sys::logical_and(a, b, mr); }
Value logical_or(const Value &a, const Value &b, keel::Allocator *mr) { return sys::logical_or(a, b, mr); }
Value logical_not(const Value &a, keel::Allocator *mr) { return sys::logical_not(a, mr); }
Value logical_xor(const Value &a, const Value &b, keel::Allocator *mr) { return sys::logical_xor(a, b, mr); }

Value bitand_(const Value &a, const Value &b, keel::Allocator *mr) { return sys::bitand_(a, b, mr); }
Value bitand_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr) { return sys::bitand_(a, b, assumedType, mr); }
Value bitor_(const Value &a, const Value &b, keel::Allocator *mr) { return sys::bitor_(a, b, mr); }
Value bitor_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr) { return sys::bitor_(a, b, assumedType, mr); }
Value bitxor_(const Value &a, const Value &b, keel::Allocator *mr) { return sys::bitxor_(a, b, mr); }
Value bitxor_(const Value &a, const Value &b, const Value &assumedType, keel::Allocator *mr) { return sys::bitxor_(a, b, assumedType, mr); }
Value bitshift(const Value &a, const Value &k, keel::Allocator *mr) { return sys::bitshift(a, k, mr); }
Value bitshift(const Value &a, const Value &k, const Value &assumedType, keel::Allocator *mr) { return sys::bitshift(a, k, assumedType, mr); }
Value bitcmp(const Value &a, keel::i32 width, keel::Allocator *mr) { return sys::bitcmp(a, width, mr); }
Value bitcmp(const Value &a, const Value &assumedTypeOrWidth, keel::Allocator *mr) { return sys::bitcmp(a, assumedTypeOrWidth, mr); }
Value bitset(const Value &a, const Value &n, const Value &val, keel::Allocator *mr) { return sys::bitset(a, n, val, mr); }
Value bitset(const Value &a, const Value &n, const Value &val, const Value &assumedType, keel::Allocator *mr) { return sys::bitset(a, n, val, assumedType, mr); }
Value bitget(const Value &a, const Value &n, keel::Allocator *mr) { return sys::bitget(a, n, mr); }
Value bitget(const Value &a, const Value &n, const Value &assumedType, keel::Allocator *mr) { return sys::bitget(a, n, assumedType, mr); }

} // namespace numkit::math
