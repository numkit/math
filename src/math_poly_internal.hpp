// PRIVATE (src-level) internal declarations and helpers for modules/math poly & interp.
// Never part of the public <numkit/math.hpp> API.
#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/math.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <stem/poly.h>

namespace numkit::math::detail {

inline keel::ArrayRef<keel::f64> mp_readRealPoly(const Value &p, keel::StringRef fn,
                                                 keel::StringRef argName, keel::i32 argNum,
                                                 keel::ArenaTemp &scratch)
{
    argcheck::ArgVoice voice;
    voice.notReal = "complex";
    argcheck::require(p, fn, argName, argNum,
                      argcheck::kRealNumeric | argcheck::ClsLog | argcheck::ClsChr,
                      argcheck::Attr::Real, voice);
    if (!p.dims().isVector() && !p.isScalar() && !p.isEmpty()) {
        throw Error(keel::format("{}: argument must be a vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    }
    return numkit::coerce::viewDouble(p, scratch);
}

inline keel::ArrayRef<keel::c64> mp_readVecComplex(const Value &v, keel::StringRef fn,
                                                   keel::StringRef argName, keel::i32 argNum,
                                                   keel::ArenaTemp &scratch)
{
    argcheck::require(v, fn, argName, argNum, argcheck::kNumericLogicalChar,
                      argcheck::Attr::None, {});
    if (!v.dims().isVector() && !v.isScalar() && !v.isEmpty()) {
        throw Error(keel::format("{}: argument must be a vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
    }
    return numkit::coerce::viewComplex(v, scratch);
}

inline Value mp_packComplexOrRealCol(keel::ArrayRef<keel::c64> v, keel::f64 relTol,
                                     bool forceComplex, bool wantSingle, keel::Allocator *mr)
{
    const keel::usize n = v.size();
    if (!forceComplex && !stem::poly::has_significant_imag(v, relTol)) {
        Value out = Value::matrixUninit(n, 1u, ValueType::DOUBLE, mr);
        if (n > 0u) keel::vmath::real(v.data(), out.dataMut<keel::f64>(), n);
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }
    return numkit::coerce::narrowDoubleToSingleIf(fromCol(v, mr), wantSingle, mr);
}

inline Value mp_packDirectTerm(keel::ArrayRef<keel::f64> k, keel::Allocator *mr)
{
    if (k.empty() || (k.size() == 1u && k[0] == 0.0))
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    return fromRow(k, mr);
}

inline Value mp_makeComplexOrRealRow(keel::ArrayRef<keel::c64> vec, bool isCx, keel::Allocator *mr)
{
    if (isCx) return fromRow(vec, mr);
    Value out = Value::matrixUninit(1u, vec.size(), ValueType::DOUBLE, mr);
    if (!vec.empty()) keel::vmath::real(vec.data(), out.dataMut<keel::f64>(), vec.size());
    return out;
}

inline Value mp_polyOfMatrix(const Value &a, keel::Allocator *mr)
{
    argcheck::requireFloat(a, "poly", "A", 1);
    if (a.dims().ndim() != 2) {
        throw Error("poly: input must be a 2D matrix",
                    0, 0, "poly", "", "numkit:poly:notMatrix");
    }
    const keel::usize m = keel::as<keel::usize>(a.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(a.dims().dim(1));
    if (m != n) {
        throw Error("poly: matrix must be square (use poly(roots) for vector input)",
                    0, 0, "poly", "", "numkit:poly:notSquare");
    }
    const bool wantSingle = (a.type() == ValueType::SINGLE || a.type() == ValueType::COMPLEX_SINGLE);
    if (n == 0u) {
        Value out = Value::matrix(1u, 1u, ValueType::DOUBLE, mr);
        out.dataMut<keel::f64>()[0] = 1.0;
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::c64> evals(n, sa);

    if (!a.isComplex()) {
        const keel::ArrayRef<keel::f64> src = numkit::coerce::viewDouble(a, scratch);
        keel::Array<keel::f64> t(n * n, sa);
        keel::copy_n(src.data(), n * n, t.data());
        if (!keel::linalg::lapack::schur_real(
                keel::linalg::EigJob::NoVec, n, t.data(), n,
                static_cast<keel::f64 *>(nullptr), n, evals.data(), sa)) {
            throw Error("poly: eigenvalue computation failed to converge",
                        0, 0, "poly", "", "numkit:poly:notConverged");
        }
        Value out = Value::matrixUninit(1u, n + 1u, ValueType::DOUBLE, mr);
        keel::discard(stem::poly::from_roots_into(evals.as_ref(), {out.dataMut<keel::f64>(), n + 1u}, sa));
        return numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr);
    }

    const keel::ArrayRef<keel::c64> src = numkit::coerce::viewComplex(a, scratch);
    keel::Array<keel::c64> t(n * n, sa);
    keel::copy_n(src.data(), n * n, t.data());
    if (!keel::linalg::lapack::schur_complex(
            keel::linalg::EigJob::NoVec, n, t.data(), n,
            static_cast<keel::c64 *>(nullptr), n, evals.data(), sa)) {
        throw Error("poly: eigenvalue computation failed to converge",
                    0, 0, "poly", "", "numkit:poly:notConverged");
    }
    Value out = Value::matrixUninit(1u, n + 1u, ValueType::COMPLEX, mr);
    keel::discard(stem::poly::from_roots_into(evals.as_ref(), {out.dataMut<keel::c64>(), n + 1u}));
    return numkit::coerce::narrowComplex(numkit::coerce::narrowDoubleToSingleIf(out, wantSingle, mr), mr);
}

inline stem::poly::LatticeMode mp_parseLatticeMode(const Value &arg)
{
    keel::String mode = arg.toString();
    mode.to_ascii_lower_in_place();
    if (mode == "fir") return stem::poly::LatticeMode::Fir;
    if (mode == "iir") return stem::poly::LatticeMode::Iir;
    if (mode == "allpole") return stem::poly::LatticeMode::Allpole;
    if (mode == "allpass") return stem::poly::LatticeMode::Allpass;
    if (mode == "min") return stem::poly::LatticeMode::Min;
    if (mode == "max") return stem::poly::LatticeMode::Max;
    throw Error(keel::format("latc2tf: unknown option '{}'", arg.toString()),
                0, 0, "latc2tf", "", "numkit:latc2tf:badOption");
}

} // namespace numkit::math::detail
