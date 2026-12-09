# numkit/math

[![License: 0BSD](https://img.shields.io/badge/License-0BSD-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)

Core applied mathematics, interpolation, quadrature, geometry, special functions, combinatorics, and array manipulation module for **[NumKit](https://github.com/numkit/numkit)**, powered by `keel::linalg`, `keel::vmath`, and `stemcpp` (`poly`, `interp`, `quad`, `geom`, `specfun`, `stats`).

---

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

---

## Features

- **Polynomials & Rational Functions (`include/numkit/math.hpp`)**: `poly`, `roots`, `polyder`, `polyint`, `polyval`, `polyvalm`, `polyfit`, `polydiv`, `residue`, `residuez`, `tf2zp`, `zp2tf`, `padecoef`, `latc2tf`.
- **Interpolation & Piecewise Polynomials**: `interp1`, `interp2`, `interp3`, `interpn`, `pchip`, `makima`, `spline`, `mkpp`, `unmkpp`, `ppval`, `griddata`, `griddatan`.
- **Quadrature & Computational Geometry**: `trapz`, `cumtrapz`, `quadgk`, `quad2d`, `gk15Nodes`, and `stem::geom` geometry routines.
- **Special Functions, Combinatorics & Data Analysis**: Special functions (`stem::specfun`), combinatorics and number theory, set operations, histogram binning, split-apply-combine grouping, elementary math, reductions, sorting, sparse builders, and frequency grids.

---

## Building & Testing

CMake target: `numkit_math` (alias `numkit::math`), test binary: `numkit_math_test` (`tests/cpp_api_test.cpp`).

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

---

## License

This software is released under the **[BSD Zero Clause License (0BSD)](LICENSE)**.
