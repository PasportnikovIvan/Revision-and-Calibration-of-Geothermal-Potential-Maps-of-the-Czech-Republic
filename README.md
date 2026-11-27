# Revision and Calibration of Geothermal Potential Maps of the Czech Republic

**Czech Title:** *Revize a kalibrace map geotermálního potenciálu ČR*  
**Institution:** Czech Technical University in Prague (FEL ČVUT), Open Informatics — Data Science  

---

## Scientific Objective

Accurate knowledge of subsurface temperature $T(x, y, z)$ and surface heat flow $q_0(x, y)$ is essential for assessing geothermal energy potential. Existing geothermal maps of the Czech Republic rely on irregularly distributed borehole temperature logs, sparse laboratory thermal conductivity measurements, and regional geological models, leading to substantial spatial uncertainty and extrapolation artifacts at depth.

This project implements a reproducible hybrid **Physics + Machine Learning + Uncertainty Quantification (UQ)** pipeline to predict subsurface temperatures down to **5 km depth** and surface heat flow across the Czech Republic (`EPSG:5514`), with rigorous spatial validation and calibrated probabilistic outputs.

---

## Hybrid Pipeline Architecture

1. **Data Ingestion, Normalization & Quality Control (`etl/`, `qc/`):**
   - Multi-source borehole temperature logs, lithological profiles, and laboratory thermal conductivity records normalized to unified SI units and `EPSG:5514` (S-JTSK).
   - Quality-control stratification: detection of non-equilibrated post-drilling logs, shallow seasonal/paleoclimate disturbances, and localized convective/hydrothermal regimes.
2. **Geological & Petrophysical Parameterization (`geology/`):**
   - Standardization of lithological profiles into thermal conductivity ($\lambda$) and radiogenic heat production ($A$) priors.
   - Integration of open regional layers (`data/external/`: topography, geological units, sediment/crustal thickness) onto the target 3D grid (`1 km × 1 km × Δz` down to `5,000 m`).
3. **Open Physical Heat-Conduction Baseline (`physics/`):**
   - Pure open-source Python solvers: 1D layered steady-state conduction and 3D numerical PDE solver ($-\nabla \cdot (\lambda \nabla T) = A$) ensuring physically consistent depth extrapolation.
4. **Two-Stage Hybrid ML & Uncertainty Quantification (`models/`):**
   - **Stage A:** ML-driven calibration of effective thermal parameters ($q_0, \lambda_{\text{eff}}, A$) coupled with the physical forward operator.
   - **Stage B:** Spatial residual learning (Regression Kriging / Gaussian Process) on $r = T_{\text{obs}} - T_{\text{phys}}$ yielding mean/variance estimates ($\mu \pm \sigma$), quantile maps (**P10 / P50 / P90**), and borehole **back-calibration** diagnostics.
5. **Three-Axis Validation (`validation/`):**
   - Spatial Block Cross-Validation with exclusion buffers (zero spatial/borehole leakage).
   - Leave-Deep-Bottom-Out extrapolation evaluation on deep borehole tails.
   - Regime stratification (conductive vs. convective anomalies) and probabilistic UQ evaluation (`PICP`, `CRPS`, `NLL`, `Pinball loss`).

---

## Repository Structure

```text
├── data/
│   ├── external/        # Public open geophysical/geological layers (DEM, ČGS WMS/WFS, Moho)
│   └── public/          # Anonymized final output grids and public thesis artifacts
├── src/
│   └── geotherm/        # Core Python package (etl, qc, geology, physics, models, validation, visualization)
├── experiments/         # Config-driven experiment definitions and aggregated benchmark results
├── notebooks/           # Exploratory data analysis and diagnostic notebooks
├── tests/               # Pytest unit and integration tests using synthetic fixtures
├── thesis/              # Master's thesis LaTeX sources (FEL ČVUT template) and generated figures
├── pyproject.toml       # Project dependencies and tooling configuration (uv, pytest, ruff)
└── README.md
```

---

## Data Governance & Security

Raw borehole temperature logs, coordinates, and proprietary geological records provided by ČGS / Geofond and GFÚ AV ČR are restricted to non-commercial academic research under non-redistribution terms.
- Restricted raw datasets and derived borehole-level working tables are stored exclusively in gitignored local directories outside version control.
- Only aggregated, anonymized public grids (`data/public/`), open external layers (`data/external/`), summary benchmark metrics, and synthetic test fixtures (`tests/`) are committed to this repository.

---

## Setup & Reproduction (`uv`)

```bash
# Install Python dependencies via uv
uv sync

# Run unit and physical-invariant tests (synthetic fixtures)
uv run pytest

# Run lint checks
uv run ruff check src tests
```

*(Experiment execution commands and LaTeX build instructions will be documented as modules are completed.)*
