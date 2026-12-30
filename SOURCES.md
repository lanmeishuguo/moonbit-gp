# Sources & Legal Provenance Ledger (`moonbit-gp`)

Every source file, mathematical formula, test fixture, and offline verification script in this repository is classified under a strict three-tier provenance policy. Zero third-party copyrighted source code or proprietary datasets are included in the published MoonBit package.

## Tier 1 — Original Clean-Room Code & Synthetic Fixtures (Apache-2.0)

All MoonBit source files (`*.mbt`, `cmd/*`, `js/*`), Node.js CLI wrapper (`tools/gp.cjs`), packaging/CI tooling (`tools/*.py`), documentation, and the following synthetic datasets are original works authored under Apache-2.0:

| Artifact | Description | License / Provenance |
|---|---|---|
| `errors.mbt`, `math_util.mbt`, `encoding.mbt`, `kernel.mbt`, `optimize.mbt`, `gpr.mbt`, `bo.mbt`, `parser.mbt`, `audit.mbt`, `svg.mbt`, `report.mbt`, `gp.mbt` | Pure MoonBit GPR, composable analytical-gradient kernels, projected L-BFGS-B, LOOCV, Bayesian Optimization, strict UTF-8/UTF-16 decoder, audit certificates, SVG/HTML renderers | Original clean-room implementation (Apache-2.0) |
| `examples/mauna_loa_periodic.csv` | Synthetic trend + annual seasonality series ($y(t) = 315 + 1.4 t + 0.018 t^2 + 2.8 \sin(2\pi t) + 0.7 \cos(4\pi t)$) designed to exercise composite `RBF + Periodic + White` kernels | Original synthetic fixture (Apache-2.0) |
| `examples/sensor_calibration_ard.json` | Synthetic 3D sensor response where dimension 2 has short lengthscale, dimension 1 moderate lengthscale, and dimension 3 is an irrelevant dummy coordinate to validate ARD lengthscale discovery | Original synthetic fixture (Apache-2.0) |

## Tier 2 — Public Domain Scientific Measurements & Uncopyrightable Mathematical Formulas

### 2A. U.S. Federal Government Public Domain Observational Data (17 U.S.C. § 105)

| Artifact | Authoritative Source & Legal Basis | Scope in Repository |
|---|---|---|
| `examples/noaa_mauna_loa_co2.csv` | **NOAA Global Monitoring Laboratory (GML)**, Mauna Loa Observatory Monthly Mean Atmospheric CO₂ (`https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv`; citation: Lan, X., Tans, P., and Thoning, K. W., NOAA Global Monitoring Laboratory; contact: Xin Lan `xin.lan@noaa.gov`). All 66 rows (`2016–2026`) come **exclusively from the post-May 1974 NOAA GML federal record** (zero `1958–1974` Scripps Institution of Oceanography / SIO records included). Dual legal basis: U.S. Federal Government work in the **Public Domain** under **17 U.S.C. § 105** + uncopyrightable raw scientific measurement facts (*Feist Publications v. Rural Telephone Service Co.*, 499 U.S. 340), explicitly released freely for public and scientific use by NOAA GML. Upstream site note: `Dec 2022 – Jul 4, 2023` measurements were taken at Maunakea Observatories during the Mauna Loa volcanic eruption. | Real bi-monthly observations from `2016.0417`–`2025.8750` (60 training points with authentic per-sample measurement variances `unc^2`) plus 6 held-out real `2026` observations (`2026.0417`–`2026.8750`) and `# TEST_Y:` ground truths used to validate composite GP forecasting (`Constant*RBF + Constant*Periodic + Constant*RationalQuadratic + White`) and `scikit-learn` parity. |

### 2B. Mathematical Literature Benchmark Functions (Uncopyrightable Mathematical Formulas, Independently Evaluated)

The following classic open-literature optimization test functions are mathematical equations published in academic literature; all coordinate samples in `examples/` and analytical implementations in `bo.mbt` are independently computed from the published equations:

| Artifact | Mathematical Formula & Citation | Legal Status |
|---|---|---|
| `examples/forrester_1d.csv` | Forrester et al. (2008), *Engineering Design via Surrogate Modelling*, $f(x) = (6x - 2)^2 \sin(12x - 4)$ on $[0, 1]$ | Uncopyrightable mathematical formula; samples generated cleanly from equation |
| `examples/forrester_1d_mm_mv.csv` | Unit-scaling invariance twin of `forrester_1d.csv` expressed in `mm` ($1000\times$) and `mv` ($1000\times$) | Original unit-scaled re-encoding of Forrester equation (Apache-2.0) |
| `examples/forrester_1d_utf16le.csv` | UTF-16 LE BOM byte-encoded twin of `forrester_1d.csv` for strict multi-encoding invariance testing | Original encoding-invariance fixture (Apache-2.0) |
| `examples/branin_2d.csv` | Branin (1972) / Dixon & Szegő (1978), Branin-Hoo function on $[-5, 10] \times [0, 15]$ with three global minima $f^* \approx 0.3978873577$ | Uncopyrightable mathematical formula; samples generated cleanly from equation |
| `examples/hartmann_3d_bo.json` | Dixon & Szegő (1978) / Picheny et al. (2013), 3D Hartmann function on $[0, 1]^3$ with global minimum $f^* \approx -3.8627821478$ | Uncopyrightable mathematical formula; samples generated cleanly from equation |
| `bo.mbt::himmelblau_2d` | Himmelblau (1972), $f(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2$ with four global minima $f^* = 0$ | Uncopyrightable mathematical formula |

## Tier 3 — Offline Independent Verification Engines (Never Packaged or Linked)

External scientific Python libraries are used **exclusively offline** in `verification/` and GitHub Actions CI as independent numerical oracles. None of their code or data is bundled into `lanmeishuguo/gp`:

| Tool | License | Role in `verification/` |
|---|---|---|
| Python 3 + NumPy + SciPy (`verification/verify_oracle.py`) | PSF / BSD-3-Clause | Independent reference Cholesky LML, finite-difference & analytical kernel gradients, posterior covariance, exact LOOCV, SciPy `norm.cdf`/`norm.pdf` EI/LogEI/UCB/PI checks, 3-backend drift, and Apache-2.0 SHA-256 verification |
| `scikit-learn` (`verification/verify_sklearn.py`) | BSD-3-Clause | Independent upstream cross-verification against `sklearn.gaussian_process.GaussianProcessRegressor` and `sklearn.gaussian_process.kernels` in CI |
