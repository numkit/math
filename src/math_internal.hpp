#pragma once

namespace numkit {
class PluginContext;
} // namespace numkit

namespace numkit::math::detail {

void registerEmbeddedMath(PluginContext &ctx);
void registerArrayDispatch(PluginContext &ctx);
void registerBaseOperators(PluginContext &ctx);
void registerMathHelpers(PluginContext &ctx);

} // namespace numkit::math::detail
