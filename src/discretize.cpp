// modules/math/src/discretize.cpp
//
// Discrete binning over real numeric/logical arrays with optional text/numeric labels.

#include "math_data_internal.hpp"
#include <numkit/math.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/stats.h>

namespace numkit::math {

void discretize(const Value &x, const Value &edgesOrN, keel::ArrayRef<Value> opts,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    argcheck::requireNumericOrLogical(x, "discretize", "X", 1, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(edgesOrN, "discretize", "edges", 2, argcheck::Attr::Real);

    static constexpr argcheck::EnumChoice<bool> kIncChoices[] = {{"left", false}, {"right", true}};
    bool incRight = false;
    argcheck::ArgParser parser(opts, "discretize", 3u);
    const Value *valsArg = parser.consumePositionalNonText();
    parser.parse(argcheck::optEnum(incRight, "IncludedEdge", kIncChoices));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto *sa = scratch.allocator();
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    keel::Array<keel::f64> autoEdges(sa);
    keel::ArrayRef<keel::f64> ev{};
    if (edgesOrN.isScalar()) {
        const keel::f64 nb = detail::mdValidatePositiveIntCount(edgesOrN, 2, "discretize", "badNumBins");
        autoEdges = stem::stats::discretize_auto_edges(xv, keel::as<keel::usize>(nb), sa);
        ev = autoEdges.as_ref();
    } else {
        ev = detail::mdValidateEdges(edgesOrN, scratch, "discretize");
    }

    const keel::usize nBins = ev.size() - 1u;
    Value bins = x.isEmpty() ? Value::like(x, ValueType::DOUBLE, mr) : Value::likeUninit(x, ValueType::DOUBLE, mr);
    if (!x.isEmpty()) {
        keel::MutArrayRef<keel::f64> bRef(bins.dataMut<keel::f64>(), x.numel());
        keel::discard(stem::stats::discretize_1d_ex(xv, ev, incRight, bRef));
        if (valsArg) {
            if (valsArg->type() == ValueType::STRING || valsArg->type() == ValueType::CELL) {
                keel::Array<keel::String> labels(sa);
                detail::mdExtractTextElements(*valsArg, "discretize", labels, sa);
                if (labels.size() != nBins)
                    throw Error("discretize: values length must match number of bins",
                                0, 0, "discretize", "", "numkit:discretize:badValues");
                const bool isStrOut = (valsArg->type() == ValueType::STRING);
                const auto &xd = x.dims();
                Value mapped;
                if (xd.ndim() <= 2) {
                    mapped = isStrOut ? strings::array(xd.rows(), xd.cols(), mr)
                                      : cells::create(xd.rows(), xd.cols(), mr);
                } else {
                    keel::usize ndBuf[Dims::kMaxRank]{};
                    xd.toPaddedArray(keel::MutArrayRef<keel::usize>(ndBuf, keel::as<keel::usize>(xd.ndim())), 1u);
                    mapped = isStrOut ? strings::arrayND(ndBuf, xd.ndim(), mr)
                                      : cells::createND(ndBuf, xd.ndim(), mr);
                }
                const keel::f64 *bp = bins.data<keel::f64>();
                keel::Array<keel::usize> elemIds(x.numel(), sa);
                keel::iota(elemIds.begin(), elemIds.end(), keel::usize{0u});
                keel::for_each(elemIds.as_ref(), [&](keel::usize i) {
                    const keel::f64 bi = bp[i];
                    if (keel::is_nan(bi) || bi < 1.0 || keel::as<keel::usize>(bi) > nBins) {
                        if (isStrOut) strings::setMissing(mapped, i);
                        else cells::atMut(mapped, i) = Value::matrix(0u, 0u, ValueType::CHAR, mr);
                    } else {
                        const keel::usize idx = keel::as<keel::usize>(bi) - 1u;
                        if (isStrOut) strings::elemSet(mapped, i, labels[idx]);
                        else cells::atMut(mapped, i) = Value::fromString(labels[idx], mr);
                    }
                });
                outs[0] = keel::move(mapped);
                if (outs.size() >= 2u) outs[1] = fromRow(ev, mr);
                return;
            }
            argcheck::requireNumericOrLogical(*valsArg, "discretize", "values", 3, argcheck::Attr::Real);
            if (valsArg->numel() != nBins)
                throw Error("discretize: values length must match number of bins",
                            0, 0, "discretize", "", "numkit:discretize:badValues");
            keel::discard(stem::stats::discretize_values_f64(
                keel::ArrayRef<keel::f64>(bins.data<keel::f64>(), bins.numel()),
                coerce::viewDouble(*valsArg, scratch), bRef));
        }
    } else if (valsArg && (valsArg->type() == ValueType::STRING || valsArg->type() == ValueType::CELL)) {
        const keel::usize nr = x.dims().rows(), nc = x.dims().cols();
        outs[0] = (valsArg->type() == ValueType::STRING) ? strings::array(nr, nc, mr) : cells::create(nr, nc, mr);
        if (outs.size() >= 2u) outs[1] = fromRow(ev, mr);
        return;
    }
    outs[0] = keel::move(bins);
    if (outs.size() >= 2u) outs[1] = fromRow(ev, mr);
}

Value discretize(const Value &x, const Value &edges, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    discretize(x, edges, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::math
