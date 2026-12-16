#include <numkit/math.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/linalg/tensor_manip.h>
#include <keel/ref.h>

#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::math {

namespace {

keel::usize wrapShift(keel::i64 k, keel::usize n) noexcept
{
    if (n == 0u) return 0u;
    const keel::i64 sn = keel::as<keel::i64>(n);
    const keel::i64 m = ((k % sn) + sn) % sn;
    return keel::as<keel::usize>(m);
}

} // namespace

Value zeros(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr) { return numkit::zeros(rows, cols, pages, mr); }
Value zerosND(const keel::usize *dims, keel::usize nDims, keel::Allocator *mr) { return numkit::zerosND(dims, nDims, mr); }
Value zeros(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::zeros(args, mr); }

Value ones(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr) { return numkit::ones(rows, cols, pages, mr); }
Value onesND(const keel::usize *dims, keel::usize nDims, keel::Allocator *mr) { return numkit::onesND(dims, nDims, mr); }
Value ones(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::ones(args, mr); }

Value eye(keel::usize rows, keel::usize cols, keel::Allocator *mr) { return numkit::eye(rows, cols, mr); }
Value eye(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::eye(args, mr); }
Value trueArray(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::trueArray(args, mr); }
Value falseArray(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::falseArray(args, mr); }
Value nanArray(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::nanArray(args, mr); }
Value infArray(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::infArray(args, mr); }
Value colon(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::colon(args, mr); }

Value size(const Value &x, keel::Allocator *mr) { return numkit::size(x, mr); }
Value size(const Value &x, keel::i32 dim, keel::Allocator *mr) { return numkit::size(x, dim, mr); }
void size(const Value &x, const Value &dim, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { numkit::size(x, dim, outs, mr); }
keel::Tuple<Value, Value> sizePair(const Value &x, keel::Allocator *mr) { return numkit::sizePair(x, mr); }
Value length(const Value &x, keel::Allocator *mr) { return numkit::length(x, mr); }
Value numel(const Value &x, keel::Allocator *mr) { return numkit::numel(x, mr); }
Value ndims(const Value &x, keel::Allocator *mr) { return numkit::ndims(x, mr); }

Value reshape(const Value &x, keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr) { return numkit::reshape(x, rows, cols, pages, mr); }
Value reshapeND(const Value &x, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr) { return numkit::reshapeND(x, dims, mr); }
Value reshape(const Value &x, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr) { return numkit::reshape(x, dims, mr); }
Value reshape(const Value &x, const Value &dim1, keel::ArrayRef<Value> moreDims, keel::Allocator *mr) { return numkit::reshape(x, dim1, moreDims, mr); }
Value squeeze(const Value &x, keel::Allocator *mr) { return numkit::squeeze(x, mr); }
Value shiftdim(const Value &x, keel::i32 n, keel::Allocator *mr) { return numkit::shiftdim(x, n, mr); }
ShiftDimAuto shiftdimAuto(const Value &x, keel::Allocator *mr) { return numkit::shiftdimAuto(x, mr); }
void shiftdim(const Value &x, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { numkit::shiftdim(x, n, outs, mr); }
Value permute(const Value &x, keel::ArrayRef<keel::i32> order, keel::Allocator *mr) { return numkit::permute(x, order, mr); }
Value permute(const Value &x, const Value &order, keel::Allocator *mr) { return numkit::permute(x, order, mr); }
Value ipermute(const Value &x, keel::ArrayRef<keel::i32> order, keel::Allocator *mr) { return numkit::ipermute(x, order, mr); }
Value ipermute(const Value &x, const Value &order, keel::Allocator *mr) { return numkit::ipermute(x, order, mr); }

Value horzcat(keel::ArrayRef<Value> values, keel::Allocator *mr) { return numkit::horzcat(values, mr); }
Value vertcat(keel::ArrayRef<Value> values, keel::Allocator *mr) { return numkit::vertcat(values, mr); }
Value cat(keel::i32 dim, keel::ArrayRef<Value> values, keel::Allocator *mr) { return numkit::cat(dim, values, mr); }
Value cat(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::cat(args, mr); }
Value sub2ind(const Value &siz, keel::ArrayRef<Value> subs, keel::Allocator *mr) { return numkit::sub2ind(siz, subs, mr); }
keel::Array<Value> ind2subArray(const Value &siz, const Value &ind, keel::usize nout, keel::Allocator *mr) { return numkit::ind2sub(siz, ind, nout, mr); }
void ind2sub(const Value &siz, const Value &ind, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { numkit::ind2sub(siz, ind, outs, mr); }

Value find(const Value &x, keel::Allocator *mr) { return numkit::find(x, mr); }
Value find(const Value &x, keel::usize k, bool fromLast, keel::Allocator *mr) { return numkit::find(x, k, fromLast, mr); }
void find(const Value &x, keel::usize k, bool fromLast, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { numkit::find(x, k, fromLast, outs, mr); }
void find(const Value &x, const Value &k, const Value &dir, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { numkit::find(x, k, dir, outs, mr); }
Value nnz(const Value &x, keel::Allocator *mr) { return numkit::nnz(x, mr); }
Value nonzeros(const Value &x, keel::Allocator *mr) { return numkit::nonzeros(x, mr); }

Value head(const Value &x, keel::usize k, keel::Allocator *mr) { return numkit::head(x, k, mr); }
Value head(const Value &x, const Value &k, keel::Allocator *mr) { return numkit::head(x, k, mr); }
Value tail(const Value &x, keel::usize k, keel::Allocator *mr) { return numkit::tail(x, k, mr); }
Value tail(const Value &x, const Value &k, keel::Allocator *mr) { return numkit::tail(x, k, mr); }
Value paddata(const Value &v, keel::usize n, keel::Allocator *mr) { return numkit::paddata(v, n, mr); }
Value paddata(const Value &x, keel::usize len, keel::i32 dim, keel::StringRef side, keel::Allocator *mr) { return numkit::paddata(x, len, dim, side, mr); }
Value paddata(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::f64 fillValue, keel::Allocator *mr) { return numkit::paddata(v, n, dim, side, fillValue, mr); }
Value paddata(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return numkit::paddata(x, len, opts, mr); }
Value trimdata(const Value &v, keel::usize n, keel::Allocator *mr) { return numkit::trimdata(v, n, mr); }
Value trimdata(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::Allocator *mr) { return numkit::trimdata(v, n, dim, side, mr); }
Value trimdata(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return numkit::trimdata(x, len, opts, mr); }
Value resize(const Value &v, keel::usize n, keel::Allocator *mr) { return numkit::resize(v, n, mr); }
Value resize(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::f64 fillValue, keel::Allocator *mr) { return numkit::resize(v, n, dim, side, fillValue, mr); }
Value resize(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr) { return numkit::resize(x, len, opts, mr); }

Value sortValues(const Value &x, keel::i32 dim, bool descend, NanPlace nanPlace, keel::Allocator *mr) { return numkit::sortValues(x, dim, descend, nanPlace, mr); }
keel::Tuple<Value, Value> sort(const Value &x, keel::i32 dim, bool descend, NanPlace nanPlace, keel::Allocator *mr) { return numkit::sort(x, dim, descend, nanPlace, mr); }
void sort(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { numkit::sort(x, opts, outs, mr); }
keel::Tuple<Value, Value> sortrows(const Value &x, keel::Allocator *mr) { return numkit::sortrows(x, mr); }
keel::Tuple<Value, Value> sortrows(const Value &x, keel::ArrayRef<keel::i32> cols, keel::Allocator *mr) { return numkit::sortrows(x, cols, mr); }
void sortrows(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { numkit::sortrows(x, opts, outs, mr); }
keel::Tuple<Value, Value> topkrows(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols, keel::ArrayRef<bool> desc, keel::Allocator *mr) { return numkit::topkrows(x, k, cols, desc, mr); }
keel::Tuple<Value, Value> topkrows(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols, keel::ArrayRef<bool> desc, keel::StringRef comparisonMethod, keel::Allocator *mr) { return numkit::topkrows(x, k, cols, desc, comparisonMethod, mr); }
Value topkrowsValues(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols, keel::ArrayRef<bool> desc, keel::StringRef comparisonMethod, keel::Allocator *mr) { return numkit::topkrowsValues(x, k, cols, desc, comparisonMethod, mr); }
void topkrows(const Value &x, const Value &k, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr) { numkit::topkrows(x, k, opts, outs, mr); }

Value flip(const Value &x, keel::i32 dim1Based, keel::Allocator *mr) { return numkit::flip(x, dim1Based, mr); }
Value flip(const Value &x, const Value &dim, keel::Allocator *mr) { return numkit::flip(x, dim, mr); }
Value fliplr(const Value &x, keel::Allocator *mr) { return numkit::fliplr(x, mr); }
Value flipud(const Value &x, keel::Allocator *mr) { return numkit::flipud(x, mr); }
Value rot90(const Value &x, keel::i32 k, keel::Allocator *mr) { return numkit::rot90(x, k, mr); }
Value rot90(const Value &x, const Value &k, keel::Allocator *mr) { return numkit::rot90(x, k, mr); }
Value repmat(const Value &x, keel::usize m, keel::usize n, keel::usize p, keel::Allocator *mr) { return numkit::repmat(x, m, n, p, mr); }
Value repmatND(const Value &x, keel::ArrayRef<keel::usize> tiles, keel::Allocator *mr) { return numkit::repmatND(x, tiles, mr); }
Value repmat(const Value &x, const Value &reps, keel::ArrayRef<Value> extraReps, keel::Allocator *mr) { return numkit::repmat(x, reps, extraReps, mr); }
Value repelem(const Value &x, keel::usize n, keel::Allocator *mr) { return numkit::repelem(x, n, mr); }
Value repelem(const Value &x, keel::usize m, keel::usize n, keel::Allocator *mr) { return numkit::repelem(x, m, n, mr); }
Value repelem(const Value &x, const Value &counts, keel::Allocator *mr) { return numkit::repelem(x, counts, mr); }
Value repelem(const Value &x, const Value &rCounts, const Value &cCounts, keel::Allocator *mr) { return numkit::repelem(x, rCounts, cCounts, mr); }

Value circshiftND(const Value &x, keel::ArrayRef<keel::i64> shifts, keel::Allocator *mr)
{
    if (x.isSparse()) {
        if (shifts.size() > 2u && !keel::all_of(shifts.slice(2u), [](keel::i64 s) { return s == 0; }))
            throw Error("circshift: N-D shift not supported for sparse",
                        0, 0, "circshift", "", "numkit:circshift:sparseND");
        const keel::i64 s0 = shifts.empty() ? 0 : shifts[0];
        const keel::i64 s1 = shifts.size() >= 2u ? shifts[1] : 0;
        return sparseCircshift(x, s0, s1, mr);
    }
    const ValueType t = x.type();
    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE || t == ValueType::STRING) {
        throw Error(keel::format("circshift: does not support type '{}'", mtypeName(t)),
                    0, 0, "circshift", "", "numkit:circshift:typeND");
    }
    const auto &d = x.dims();
    const keel::i32 nd = d.ndim();
    if (nd > Dims::kMaxRank) {
        throw Error("circshift: rank exceeds 32",
                    0, 0, "circshift", "", "numkit:circshift:tooManyDims");
    }
    if (t == ValueType::CELL && nd > 2) {
        throw Error("circshift: cell array rank > 2 not supported",
                    0, 0, "circshift", "", "numkit:circshift:cellND");
    }
    if (x.numel() == 0u) return x;
    if (x.isScalar()) return (t == ValueType::DOUBLE) ? Value::scalar(x.toScalar(), mr) : x;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::Array<keel::usize>> idxStorage(sa);
    idxStorage.reserve(keel::as<keel::usize>(nd));
    keel::SmallArray<const keel::usize *, Dims::kMaxRank> perDimPtr(keel::as<keel::usize>(nd), sa);
    keel::SmallArray<keel::usize, Dims::kMaxRank> perDimCount(keel::as<keel::usize>(nd), sa);
    keel::SmallArray<keel::i32, Dims::kMaxRank> axes(keel::as<keel::usize>(nd), sa);
    keel::iota(axes, 0);
    keel::for_each(axes, [&](keel::i32 ax) {
        const keel::usize len = d.dim(ax);
        keel::Array<keel::usize> vec(len, sa);
        keel::iota(vec, keel::usize{0});
        const keel::i64 s = (keel::as<keel::usize>(ax) < shifts.size()) ? shifts[keel::as<keel::usize>(ax)] : 0;
        const keel::usize sh = wrapShift(s, len);
        if (sh != 0u) keel::rotate_right(vec, sh);
        idxStorage.push_back(keel::move(vec));
        perDimPtr[ax] = idxStorage.back().data();
        perDimCount[ax] = len;
    });
    return indexGetND(x, perDimPtr.data(), perDimCount.data(), nd, mr);
}

Value circshift(const Value &x, keel::i64 kRow, keel::i64 kCol, keel::Allocator *mr)
{
    if (x.isSparse())
        return sparseCircshift(x, kRow, kCol, mr);
    const auto &dd = x.dims();
    if (x.type() != ValueType::DOUBLE) {
        if (x.isScalar() || x.numel() == 0u) return x;
        const keel::i64 shifts[2] = {kRow, kCol};
        return circshiftND(x, keel::ArrayRef<keel::i64>(shifts, 2u), mr);
    }
    if (x.isScalar()) return Value::scalar(x.toScalar(), mr);
    if (dd.is3D()) {
        const keel::usize r = dd.rows(), c = dd.cols(), p = dd.pages();
        Value out = Value::matrix3d(r, c, p, ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> pages(p, scratch.allocator());
        keel::iota(pages, keel::usize{0});
        keel::for_each(pages, [&](keel::usize pp) {
            keel::linalg::circshift_2d_f64(x.data<keel::f64>() + pp * r * c,
                                           out.dataMut<keel::f64>() + pp * r * c,
                                           r, c, kRow, kCol);
        });
        return out;
    }
    if (dd.ndim() >= 4) {
        const keel::i64 shifts[2] = {kRow, kCol};
        return circshiftND(x, keel::ArrayRef<keel::i64>(shifts, 2u), mr);
    }
    const keel::usize r = dd.rows(), c = dd.cols();
    Value out = Value::matrix(r, c, ValueType::DOUBLE, mr);
    keel::linalg::circshift_2d_f64(x.data<keel::f64>(), out.dataMut<keel::f64>(), r, c, kRow, kCol);
    return out;
}

Value circshift(const Value &x, keel::i64 k, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    if (x.isSparse()) {
        if (x.numel() == 0u) return x;
        const keel::i64 sr = (dd.rows() > 1u || dd.cols() <= 1u) ? k : 0;
        const keel::i64 sc = (dd.rows() <= 1u && dd.cols() > 1u) ? k : 0;
        return sparseCircshift(x, sr, sc, mr);
    }
    if (x.type() != ValueType::DOUBLE) {
        if (x.isScalar() || x.numel() == 0u) return x;
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Allocator *sa = scratch.allocator();
        keel::SmallArray<keel::i32, Dims::kMaxRank> axes(keel::as<keel::usize>(dd.ndim()), sa);
        keel::iota(axes, 0);
        const keel::usize found = keel::find_if(axes, [&](keel::i32 i) { return dd.dim(i) > 1u; });
        const keel::i32 fnsd = (found < axes.size()) ? axes[found] : 0;
        keel::i64 sh[Dims::kMaxRank] = {};
        sh[fnsd] = k;
        return circshiftND(x, keel::ArrayRef<keel::i64>(sh, keel::as<keel::usize>(fnsd + 1)), mr);
    }
    if (x.isScalar()) return Value::scalar(x.toScalar(), mr);
    if (dd.isVector()) {
        const keel::usize n = x.numel();
        Value out = Value::matrix(dd.rows(), dd.cols(), ValueType::DOUBLE, mr);
        const keel::usize sh = wrapShift(k, n);
        keel::mem_copy(out.dataMut<keel::f64>(), x.data<keel::f64>(), n * sizeof(keel::f64));
        if (sh != 0u) keel::rotate_right(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n), sh);
        return out;
    }
    return circshift(x, k, 0, mr);
}

Value circshift(const Value &x, const Value &k, const Value &dim, keel::Allocator *mr)
{
    const keel::usize nk = k.numel();
    if (nk == 0u) {
        throw Error("circshift: shift vector must not be empty",
                    0, 0, "circshift", "", "numkit:circshift:badShift");
    }
    if (nk == 1u) {
        const keel::i64 kk = keel::as<keel::i64>(k.toScalar());
        if (!dim.isUnset() && !dim.isEmpty()) {
            const keel::i32 d = argcheck::dimArg(dim, "circshift");
            if (d < 1) {
                throw Error("circshift: dim must be a positive integer",
                            0, 0, "circshift", "", "numkit:circshift:badDim");
            }
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            keel::Array<keel::i64> shifts(keel::as<keel::usize>(d), scratch.allocator());
            keel::fill(shifts, keel::i64{0});
            shifts[keel::as<keel::usize>(d - 1)] = kk;
            return numkit::coerce::narrowComplex(
                circshiftND(x, keel::ArrayRef<keel::i64>(shifts.data(), keel::as<keel::usize>(d)), mr), mr);
        }
        return numkit::coerce::narrowComplex(circshift(x, kk, mr), mr);
    }
    if (!dim.isUnset() && !dim.isEmpty()) {
        throw Error("circshift: shift must be a scalar when dimension is specified",
                    0, 0, "circshift", "", "numkit:circshift:vecWithDim");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> kv = coerce::viewDouble(k, scratch);
    if (nk == 2u && x.dims().ndim() <= 3) {
        return numkit::coerce::narrowComplex(
            circshift(x, keel::as<keel::i64>(kv[0]), keel::as<keel::i64>(kv[1]), mr), mr);
    }
    keel::Array<keel::i64> shifts(nk, scratch.allocator());
    keel::transform(kv, [](keel::f64 v) { return keel::as<keel::i64>(v); },
                    keel::MutArrayRef<keel::i64>(shifts.data(), nk));
    return numkit::coerce::narrowComplex(
        circshiftND(x, keel::ArrayRef<keel::i64>(shifts.data(), nk), mr), mr);
}

Value sparse(keel::ArrayRef<Value> args, keel::Allocator *mr) { return numkit::sparse(args, mr); }
Value full(const Value &x, keel::Allocator *mr) { return numkit::full(x, mr); }
Value ichol(const Value &A, const Value &opts, keel::Allocator *mr) { return numkit::ichol(A, opts, mr); }

Value speye(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 1u, 2u, "speye");
    keel::usize m = 0u, n = 0u;
    if (args.size() == 1u) {
        if (args[0].numel() == 2u) {
            m = argcheck::arrayDim(elemAt(args[0], 0u, mr), "speye");
            n = argcheck::arrayDim(elemAt(args[0], 1u, mr), "speye");
        } else {
            m = n = argcheck::arrayDim(args[0], "speye");
        }
    } else {
        m = argcheck::arrayDim(args[0], "speye");
        n = argcheck::arrayDim(args[1], "speye");
    }
    return numkit::sparseEye(m, n, mr);
}

Value spones(const Value &x, keel::Allocator *mr)
{
    return numkit::sparseOnesPattern(x, mr);
}

Value spconvert(const Value &d, keel::Allocator *mr)
{
    return numkit::sparseConvertFromDense(d, mr);
}

Value spalloc(keel::usize m, keel::usize n, keel::usize nzmax, keel::Allocator *mr)
{
    return numkit::sparseAlloc(m, n, nzmax, mr);
}

Value spalloc(const Value &m, const Value &n, const Value &nzmax, keel::Allocator *mr)
{
    auto checkNonnegInt = [](const Value &v, keel::i32 pos, keel::StringRef name) -> keel::usize {
        const keel::i64 iv = argcheck::expectedInteger(
            argcheck::expectedReal(v, pos, name, "spalloc"), pos, name, "spalloc");
        argcheck::expectedNonNegative(keel::as<keel::f64>(iv), pos, name, "spalloc");
        return keel::as<keel::usize>(iv);
    };
    return numkit::sparseAlloc(checkNonnegInt(m, 1, "m"),
                               checkNonnegInt(n, 2, "n"),
                               checkNonnegInt(nzmax, 3, "nzmax"), mr);
}

Value nzmax(const Value &x, keel::Allocator *mr)
{
    const keel::usize cap = x.isSparse() ? sparseNzmax(x) : keel::max<keel::usize>(x.numel(), 1u);
    return Value::scalar(keel::as<keel::f64>(cap), mr);
}

Value spfun(const Value &fn, const Value &S, PluginContext *pctx, keel::Allocator *mr)
{
    PluginContext::requireContext(pctx, "spfun", mr);
    Value sp = S.isSparse() ? S : numkit::sparseBuildFromArgs(&S, 1u, mr);
    Value nz = numkit::sparseNonzeros(sp, mr);
    if (nz.numel() == 0u)
        return sp;
    Value fv = pctx->callFunctionHandle(fn, keel::ArrayRef<Value>(&nz, 1u));
    return numkit::sparseFromPatternAndValues(sp, fv, mr);
}

void spdiags(const Value &b, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (b.isUnset()) {
        numkit::spdiags(opts, outs, mr);
        return;
    }
    keel::SmallArray<Value, 8> packed(mr);
    packed.reserve(1u + opts.size());
    packed.push_back(b);
    keel::for_each(opts, [&](const Value &opt) { packed.push_back(opt); });
    numkit::spdiags(packed.as_ref(), outs, mr);
}

} // namespace numkit::math
