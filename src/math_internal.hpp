#pragma once

#include <keel/memory.h>
#include <keel/tuple.h>
#include <keel/vmath/tensor_ops.h>

namespace numkit {
class PluginContext;
class Value;
} // namespace numkit

namespace numkit::math::detail {

void registerInterpolantClasses(PluginContext &ctx);
void registerArrayDispatch(PluginContext &ctx);
void registerBaseOperators(PluginContext &ctx);
void registerMathHelpers(PluginContext &ctx);
void registerMathHelpAndLoops(PluginContext &ctx);
void registerRandStreamClass(PluginContext &ctx);

keel::Tuple<Value, Value> maxWithOpts(const Value &x, keel::i32 dim, bool omitNan,
                                      keel::vmath::MinMaxCompareMode cmpMode,
                                      keel::Allocator *mr);
keel::Tuple<Value, Value> minWithOpts(const Value &x, keel::i32 dim, bool omitNan,
                                      keel::vmath::MinMaxCompareMode cmpMode,
                                      keel::Allocator *mr);
keel::Tuple<Value, Value> maxOmitNan(const Value &x, keel::i32 dim, keel::Allocator *mr);
keel::Tuple<Value, Value> minOmitNan(const Value &x, keel::i32 dim, keel::Allocator *mr);
Value maxOmitNanBinary(const Value &a, const Value &b, keel::Allocator *mr);
Value minOmitNanBinary(const Value &a, const Value &b, keel::Allocator *mr);

} // namespace numkit::math::detail
