# PyDoseRT: GEMINI Context

PyDoseRT is a **differentiable radiation therapy dose calculation engine** built on PyTorch. It implements a physics-based pencil beam convolution model with full gradient support, enabling gradient-based optimization of treatment plans (MLC leaf positions and monitor units).

## Project Overview

- **Core Technology:** Python 3.11+, PyTorch (>=2.6.0), NumPy, SciPy, pydicom, SimpleITK.
- **Main Goal:** Provide a research-oriented, GPU-accelerated engine for automated treatment planning and clinical validation.
- **Architecture:** The `DoseEngine` is a `nn.Module` composed of multiple differentiable layers:
  - `BeamValidationLayer`: Ensures beam geometry and MLC constraints.
  - `FluenceMapLayer`: Models 2D fluence maps from MLC/jaw positions.
  - `FluenceVolumeLayer`: Projects 2D maps into 3D volumes.
  - `RadiologicalDepthLayer`: Computes water-equivalent depth from CT HU.
  - `PencilBeamKernelLayer`: Generates depth-dependent dose kernels.
  - `BeamWiseConvolutionalLayer`: Performs 3D FFT convolution.
  - `BeamRotationLayer`: Maps dose from beam's-eye-view to patient coordinates.

## Building and Running

### Installation
- **Standard:** `pip install -e .`
- **With Tests:** `pip install -e ".[test]"`

### Testing
- **Run all tests:** `pytest`
- **Coverage:** `pytest --cov=pydosert`
- **Benchmarks:** `pytest tests/benchmarks/ --benchmark-only`
- **Smoke Tests:** `pytest tests/smoketests/`

### Key Commands
- **Calibration:** `dose_engine.calibrate()` (Crucial for absolute dose accuracy).
- **Dose Calculation:** `dose_engine.compute_dose(beam_sequence, density_image)` or `compute_dose_sequential` for memory efficiency.

## Development Conventions

- **Differentiability:** All core logic in `src/pydosert/layers/` must be differentiable to support gradient-based optimization.
- **Type Hinting:** Extensive use of Python type hints and Pydantic for configuration (`MachineConfig`, `OptimizationConfig`).
- **Device Support:** Tensors should be explicitly moved to the target device (`cuda` preferred).
- **Physics Models:** Based on the Nyholm et al. (2006) pencil beam parameterization.
- **Data Loading:** `pydosert.data.loaders` handles DICOM (CT, RTPLAN, RTDOSE, RTSTRUCT) and `.asc` measurement files.

## Repository Structure

- `src/pydosert/`: Core engine, layers, physics models, and data structures.
  - `engine/`: `DoseEngine` orchestration.
  - `layers/`: PyTorch layers for the dose pipeline.
  - `data/`: Loaders and configuration (presets in `machine_presets/` and `optimization_presets/`).
  - `physics/`: Kernel modeling and attenuation logic.
- `tests/`: Comprehensive test suite (unittests, benchmarks, smoketests).
- `examples/`: Jupyter notebooks demonstrating kernels, phantoms, and VMAT optimization.
- `commissioning/`: Tools for configuring and validating the engine against measured data.

## Documentation Reference
- `README.md`: High-level overview and quick start.
- `examples/*.ipynb`: Detailed tutorials for different components.
- `src/pydosert/engine/dose_engine.py`: Primary API for dose calculation.
