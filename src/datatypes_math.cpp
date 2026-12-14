#include <numkit/math.hpp>

#include <numkit/value/datatypes.hpp>
#include <numkit/value/tensor_ops.hpp>

namespace numkit::math {

Value toDouble(const Value &x, keel::Allocator *mr) { return numkit::toDouble(x, mr); }
Value single(const Value &x, keel::Allocator *mr) { return numkit::single(x, mr); }
Value int8(const Value &x, keel::Allocator *mr) { return numkit::int8(x, mr); }
Value int16(const Value &x, keel::Allocator *mr) { return numkit::int16(x, mr); }
Value int32(const Value &x, keel::Allocator *mr) { return numkit::int32(x, mr); }
Value int64(const Value &x, keel::Allocator *mr) { return numkit::int64(x, mr); }
Value uint8(const Value &x, keel::Allocator *mr) { return numkit::uint8(x, mr); }
Value uint16(const Value &x, keel::Allocator *mr) { return numkit::uint16(x, mr); }
Value uint32(const Value &x, keel::Allocator *mr) { return numkit::uint32(x, mr); }
Value uint64(const Value &x, keel::Allocator *mr) { return numkit::uint64(x, mr); }
Value logical(const Value &x, keel::Allocator *mr) { return numkit::logical(x, mr); }
Value toChar(const Value &x, keel::Allocator *mr) { return numkit::toChar(x, mr); }
Value toString(const Value &x, keel::Allocator *mr) { return numkit::toString(x, mr); }
Value toStringValue(const Value &x, keel::Allocator *mr) { return numkit::toStringValue(x, mr); }
Value string(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::string(args, mr); }
Value charArray(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return numkit::charArray(x, opts, mr); }
Value strvcat(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::strvcat(args, mr); }
Value cast(const Value &v, keel::StringRef targetType, keel::Allocator *mr) { return numkit::cast(v, targetType, mr); }
Value cast(const Value &v, const Value &targetOrLike, const Value &proto, keel::Allocator *mr) { return numkit::cast(v, targetOrLike, proto, mr); }
Value swapbytes(const Value &x, keel::Allocator *mr) { return numkit::swapbytes(x, mr); }
Value typecast(const Value &x, keel::StringRef datatype, keel::Allocator *mr) { return numkit::typecast(x, datatype, mr); }
Value typecast(const Value &x, const Value &datatype, keel::Allocator *mr) { return numkit::typecast(x, datatype, mr); }

Value iscell(const Value &v, keel::Allocator *mr) { return numkit::iscell(v, mr); }
Value isstruct(const Value &v, keel::Allocator *mr) { return numkit::isstruct(v, mr); }
Value isnumeric(const Value &v, keel::Allocator *mr) { return numkit::isnumeric(v, mr); }
Value isfloat(const Value &v, keel::Allocator *mr) { return numkit::isfloat(v, mr); }
Value isinteger(const Value &v, keel::Allocator *mr) { return numkit::isinteger(v, mr); }
Value islogical(const Value &v, keel::Allocator *mr) { return numkit::islogical(v, mr); }
Value ischar(const Value &v, keel::Allocator *mr) { return numkit::ischar(v, mr); }
Value isstring(const Value &v, keel::Allocator *mr) { return numkit::isstring(v, mr); }
Value issingle(const Value &x, keel::Allocator *mr) { return numkit::issingle(x, mr); }
Value issparse(const Value &x, keel::Allocator *mr) { return numkit::issparse(x, mr); }
Value isempty(const Value &v, keel::Allocator *mr) { return numkit::isempty(v, mr); }
Value isscalar(const Value &v, keel::Allocator *mr) { return numkit::isscalar(v, mr); }
Value isvector(const Value &v, keel::Allocator *mr) { return numkit::isvector(v, mr); }
Value isrow(const Value &v, keel::Allocator *mr) { return numkit::isrow(v, mr); }
Value iscolumn(const Value &v, keel::Allocator *mr) { return numkit::iscolumn(v, mr); }
Value ismatrix(const Value &v, keel::Allocator *mr) { return numkit::ismatrix(v, mr); }
Value isnan(const Value &v, keel::Allocator *mr) { return numkit::isnan(v, mr); }
Value isinf(const Value &v, keel::Allocator *mr) { return numkit::isinf(v, mr); }
Value isfinite(const Value &v, keel::Allocator *mr) { return numkit::isfinite(v, mr); }
Value allfinite(const Value &x, keel::Allocator *mr) { return numkit::allfinite(x, mr); }
Value anynan(const Value &x, keel::Allocator *mr) { return numkit::anynan(x, mr); }
Value ismissing(const Value &x, keel::Allocator *mr) { return numkit::ismissing(x, mr); }
Value ismissing(const Value &x, const Value &indicator, keel::Allocator *mr) { return numkit::ismissing(x, indicator, mr); }
Value standardizeMissing(const Value &x, const Value &indicator, keel::Allocator *mr) { return numkit::standardizeMissing(x, indicator, mr); }
Value anymissing(const Value &x, keel::Allocator *mr) { return numkit::anymissing(x, mr); }
Value issorted(const Value &x, const Value &mode, keel::Allocator *mr) { return numkit::issorted(x, mode, mr); }
Value issortedrows(const Value &x, keel::Allocator *mr) { return numkit::issortedrows(x, mr); }
void isuniform(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { numkit::isuniform(x, outs, mr); }
Value classOf(const Value &x, keel::Allocator *mr) { return numkit::classOf(x, mr); }

bool valuesEqual(const Value &a, const Value &b, bool nanEqual, keel::Allocator *mr) { return numkit::valuesEqual(a, b, nanEqual, mr); }
Value isequal(const Value &a, const Value &b, keel::Allocator *mr) { return numkit::isequal(a, b, mr); }
Value isequal(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::isequal(args, mr); }
Value isequaln(const Value &a, const Value &b, keel::Allocator *mr) { return numkit::isequaln(a, b, mr); }
Value isequaln(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::isequaln(args, mr); }

Value eps(keel::Allocator *mr) { return numkit::eps(mr); }
Value eps(keel::StringRef className, keel::Allocator *mr) { return numkit::eps(className, mr); }
Value eps(const Value &x, keel::Allocator *mr) { return numkit::eps(x, mr); }
Value eps(const Value &x, const Value &proto, keel::Allocator *mr) { return numkit::eps(x, proto, mr); }
Value realmin(keel::StringRef className, keel::Allocator *mr) { return numkit::realmin(className, mr); }
Value realmin(const Value &t, keel::Allocator *mr) { return numkit::realmin(t, mr); }
Value realmin(const Value &t, const Value &proto, keel::Allocator *mr) { return numkit::realmin(t, proto, mr); }
Value realmax(keel::StringRef className, keel::Allocator *mr) { return numkit::realmax(className, mr); }
Value realmax(const Value &t, keel::Allocator *mr) { return numkit::realmax(t, mr); }
Value realmax(const Value &t, const Value &proto, keel::Allocator *mr) { return numkit::realmax(t, proto, mr); }
Value intmin(keel::StringRef className, keel::Allocator *mr) { return numkit::intmin(className, mr); }
Value intmin(const Value &t, keel::Allocator *mr) { return numkit::intmin(t, mr); }
Value intmin(const Value &t, const Value &proto, keel::Allocator *mr) { return numkit::intmin(t, proto, mr); }
Value intmax(keel::StringRef className, keel::Allocator *mr) { return numkit::intmax(className, mr); }
Value intmax(const Value &t, keel::Allocator *mr) { return numkit::intmax(t, mr); }
Value intmax(const Value &t, const Value &proto, keel::Allocator *mr) { return numkit::intmax(t, proto, mr); }
Value flintmax(keel::StringRef className, keel::Allocator *mr) { return numkit::flintmax(className, mr); }
Value flintmax(const Value &t, keel::Allocator *mr) { return numkit::flintmax(t, mr); }
Value flintmax(const Value &t, const Value &proto, keel::Allocator *mr) { return numkit::flintmax(t, proto, mr); }

Value isfield(const Value &s, keel::StringRef field, keel::Allocator *mr) { return numkit::isfield(s, field, mr); }
Value isfield(const Value &s, const Value &field, keel::Allocator *mr) { return numkit::isfield(s, field, mr); }
Value getfield(const Value &s, keel::StringRef field, keel::Allocator *mr) { return numkit::getfield(s, field, mr); }
Value getfield(const Value &s, const Value &field, keel::Allocator *mr) { return numkit::getfield(s, field, mr); }
Value setfield(const Value &s, keel::StringRef field, const Value &val, keel::Allocator *mr) { return numkit::setfield(s, field, val, mr); }
Value setfield(const Value &s, const Value &field, const Value &val, keel::Allocator *mr) { return numkit::setfield(s, field, val, mr); }
Value rmfield(const Value &s, keel::StringRef field, keel::Allocator *mr) { return numkit::rmfield(s, field, mr); }
Value rmfield(const Value &s, const Value &field, keel::Allocator *mr) { return numkit::rmfield(s, field, mr); }
void validateattributes(const Value &val, const Value &classes, const Value &attrs,
                        const Value &arg4, const Value &arg5, const Value &arg6,
                        keel::Allocator *mr)
{
    numkit::validateattributes(val, classes, attrs, arg4, arg5, arg6, mr);
}

} // namespace numkit::math
