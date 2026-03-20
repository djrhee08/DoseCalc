# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install in editable mode (development)
pip install -e .
pip install -e ".[test]"

# Run all tests
pytest

# Run a single test file
pytest tests/unittests/test_dose_engine.py

# Run a single test by name
pytest tests/unittests/test_dose_engine.py::test_function_name

# Run benchmarks only
pytest tests/benchmarks/ --benchmark-only

# Run with coverage
pytest --cov=pydosert

# Smoketests require DICOM data via env vars or CLI flags
pytest tests/smoketests/ --rtp-data-dir=<path> --rtp-plan-path=<path> --rtp-dose-path=<path> --rtp-struct-path=<path>
# Or set env vars: RTP_DATA_DIR, RTP_PLAN_PATH, RTP_DOSE_PATH, RTP_STRUCT_PATH
```

Linting uses `ruff` with `line-length = 120` (configured in `pyproject.toml`).

## Architecture

PyDoseRT is a **differentiable radiotherapy dose calculation engine** built as a PyTorch `nn.Module`. The package is installed from `src/pydosert/` via `pip install -e .`.

### Top-level public API (`pydosert`)
- `DoseEngine` — the main calculation class
- `MachineConfig`, `OptimizationConfig` — configuration data classes
- `Patient`, `Phantom` — patient/phantom data holders
- `Beam`, `BeamSequence` — treatment beam representations (both are differentiable PyTorch objects)

### Dose Calculation Pipeline

`DoseEngine` (a `nn.Module`) chains these layers in order:

1. **`BeamValidationLayer`** — validates/adjusts MLC leaf and jaw positions (only when `adjust_values=True`)
2. **`FluenceMapLayer`** — converts leaf/jaw positions → 2D fluence maps (accounts for leaf transmission, penumbra, head scatter)
3. **`FluenceVolumeLayer`** — projects 2D fluence maps into 3D volumes using divergent beam geometry
4. **`RadiologicalDepthLayer`** — ray-traces CT density through the beam to compute radiological depth (no_grad)
5. **`PencilBeamKernelLayer`** — generates depth-dependent dose kernels (Nyholm et al. 2006 model) (no_grad)
6. **`BeamWiseConvolutionalLayer`** — 3D FFT convolution of fluence volumes with kernels
7. **`BeamRotationLayer`** — rotates dose from beam's-eye-view to patient coordinates via trilinear interpolation

Steps 4 and 5 run under `torch.no_grad()` since radiological depths and kernels are not differentiated. The fluence pipeline (steps 1–3, 6–7) is fully differentiable.

**Key methods on `DoseEngine`:**
- `compute_dose(beam_input, density_image)` — parallel processing, memory intensive
- `compute_dose_sequential(beam_sequence, density_image)` — processes beams one-by-one for large plans
- `calibrate(calibration_mu, original_beam_template)` — must be called after initialization to get absolute dose

**Important**: `DoseEngine` lazily re-initializes layers when geometry changes (gantry angles, iso center, field size). Layers are cached and only rebuilt when needed.

### Data Layer (`src/pydosert/data/`)
- `Beam` — single control point: `gantry_angle`, `mu`, `leaf_positions [N,2]`, `jaw_positions [2]`
- `BeamSequence` — sequence of beams with batched tensors; supports `requires_grad=True` for optimization
- `MachineConfig` — linac parameters loaded from JSON presets in `src/pydosert/data/machine_presets/` (available: `umea_6MV`, `umea_10MV`, `umea_15MV`, `vienna_10MV`, `lund-probe`, `test`)
- `Patient` / `Phantom` — hold `density_image`, `dose`, `structures` (dict of boolean masks), and `resolution`
- `loaders.load_dicom(...)` — loads CT folder + RTDOSE/RTPLAN/RTSTRUCT files into `Patient` + `BeamSequence`
- `OptimizationConfig` — DVH constraint objectives loaded from JSON presets in `src/pydosert/data/optimization_presets/`

### Physics (`src/pydosert/physics/`)
- `kernels/pencil_beam_model.py` — implements Nyholm et al. 2006 parameterization
- `attenuation/hu_density_conversion.py` — HU-to-density lookup tables
- `fluence/fluence_modeling.py` — source penumbra, MLC transmission, head scatter

### Objectives (`src/pydosert/objectives/`)
- `losses.py` — `compute_dvh_loss`, `scale_loss` for optimization
- `metrics.py` — `result_validation` (gamma index, clinical criteria DVH checks)

### Tests
- `tests/unittests/` — per-layer and per-module unit tests using fixtures from `conftest.py`
- `tests/benchmarks/` — performance tests per layer (requires `pytest-benchmark`)
- `tests/smoketests/` — end-to-end tests with real DICOM data (skipped unless paths provided)

The `conftest.py` fixtures use `src/pydosert/data/machine_presets/test.json` as the default machine config with a 64×64×64 grid at 3mm spacing.
