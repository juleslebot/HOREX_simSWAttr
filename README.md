# HOREX simSWAttr

HOREX simSWAttr is a research workflow for comparing surface-wave attributes predicted from local 1-D velocity
columns with attributes measured on 2-D SPECFEM2D synthetic seismograms.

The current checkout is still close to the exploratory/notebook workflow. The reusable code lives mainly in
`src/SWanalyz`, `src/SWAttriSynth`, `src/aftan`, and `src/disba_modified`, with shell wrappers in `core/`.

## What The Workflow Does

The project has three main processing stages.

1. Run or archive a SPECFEM2D simulation.
   `core/0_run_specfem.sh` stages a `Par_file`, `SOURCE`, and optional mesh/model files into a SPECFEM2D checkout,
   builds SPECFEM2D, runs meshing and propagation, and copies `DATA/` plus `OUTPUT_FILES/` into a saved run directory.

2. Predict local surface-wave attributes from the SPECFEM model.
   `core/1_build_1d_simulation.py` reads SPECFEM `proc*_rho_vp_vs.dat` files, samples the model at receiver x
   positions, turns each vertical column into a layered 1-D model, and computes Rayleigh/Love quantities with
   `disba_modified`: phase velocity, group velocity, eigenfunction amplitudes, ellipticity, site terms, and relative
   amplification.

3. Measure attributes on SPECFEM synthetic traces and compare.
   `core/2_attrs_from_specfem.py` reads SPECFEM `.semd` traces with ObsPy, runs AFTAN on horizontal/vertical trace
   pairs, extracts phase velocity, group velocity, amplitudes, and ellipticity, then merges those measured values with
   the 1-D predictions in xarray/netCDF files.

## Repository Layout

```text
core/
  0_run_specfem.sh              Run SPECFEM2D and archive the result.
  1_build_1d_simulation.py      Build 1-D predictions from SPECFEM material files.
  1_build_1d_simulation.sh      Environment/argument wrapper for the Python script.
  2_attrs_from_specfem.py       Extract AFTAN attributes from SPECFEM traces and compare.
  2_attrs_from_specfem.sh       Environment/argument wrapper for the Python script.

src/SWanalyz/
  SW1dAnalyzer.py               SPECFEM section loader, 1-D column extraction, DISBA analysis, comparison plots.

src/SWAttriSynth/
  synthetic_stream.py           ObsPy stream wrapper for SPECFEM `.semd` outputs and AFTAN measurements.
  synthetic_trace.py            Small Gaussian-filter/FTAN helper for individual traces.
  synthetic_pyprop8.py          Optional pyprop8 reference synthetic generator.

src/aftan/                      Bundled AFTAN Python/Fortran implementation.
src/disba_modified/             Modified DISBA-style surface-wave forward operators and sensitivity kernels.
src/specfem2d/                  Utility scripts for SPECFEM2D model/tomography-file generation.
notebooks/                      Exploratory notebooks used to test and compare runs.
```

## Inputs And Outputs

Expected SPECFEM run layout:

```text
~/run_specfem2d/<RUN_NAME>/
  DATA/
    Par_file
    SOURCE
    proc*_rho_vp_vs.dat
  OUTPUT_FILES/
    *.semd
    output_list_stations.txt
    plot_source_time_function.txt
    xmeshfem2D.log
    xspecfem2D.log
```

Important generated outputs:

```text
~/run_specfem2d/<RUN_NAME>/SWAMP/
  tf_ix*_iy*.npz
  output_matrix.png
  SWAmp_profiles.png
  SWAmp_profiles.pdf

~/run_specfem2d/<RUN_NAME>/
  dispertion_pred_refx<REFX>.netcdf
  dispertion_refx<REFX>.netcdf
  amplification_vs_period.png
  site_terms_vs_period.png
```

The filename stem `dispertion` is kept for compatibility with the current scripts.

## Environment

The workflow expects a Python environment with scientific Python, ObsPy, xarray/netCDF support, and the bundled AFTAN
extension available. The shell wrappers default to a mamba environment named `ftan`.

Typical requirements:

```text
numpy
scipy
matplotlib
pandas
xarray
netcdf4
obspy
pillow
numba
pyprop8        # optional, only for pyprop8 validation/reference synthetics
```

When running Python modules directly from this checkout, put `src/` on `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
```

Current note: several Python paths still assume runs live under `/Users/mantle8/run_specfem2d` or
`~/run_specfem2d`. Keep runs there for now, or update the hard-coded paths before moving the workflow.

## Usage

Run SPECFEM2D and archive a run:

```bash
./core/0_run_specfem.sh \
  -n my_run \
  -c /path/to/Par_file \
  -s /path/to/SOURCE \
  -m /path/to/mesh_or_model \
  -p 1
```

Build 1-D surface-wave predictions using receiver index `0` as the reference site:

```bash
./core/1_build_1d_simulation.sh my_run 0 \
  --nbt 50 \
  --tmin 0.05 \
  --tmax 5.0
```

Measure attributes on SPECFEM traces and compare them with predictions:

```bash
./core/2_attrs_from_specfem.sh my_run 0 \
  --nbgauss 50 \
  --channel '*'
```

The most useful classes for interactive work are:

```python
import numpy as np
import SWanalyz.SW1dAnalyzer as swamp
from SWAttriSynth.synthetic_stream import stream_synth

run_name = "my_run"

sect = swamp.Specfem2DSection.from_specfem_proc_files(run_name, resampleX=True)
analyzer = swamp.SurfaceWave1DAnalyzer(
    periods=np.logspace(np.log10(0.05), np.log10(5.0), 50),
    resample_dz_km=0.1,
)

pred = sect.apply_analyser(analyzer, ref_ix=0, ref_iy=0, run_name=run_name)
pred.to_netcdf(f"/Users/mantle8/run_specfem2d/{run_name}/dispertion_pred_refx0.netcdf")

st = stream_synth(run_name=run_name, component="*")
obs = sect.attach_observation(st, refX=0, nfin=50)
merged = sect.compare_obs_pred()
```

## Main Concepts

- `Specfem2DSection` represents a 2-D SPECFEM model as station-aligned vertical columns.
- `LayeredModel` is the cleaned 1-D column passed to DISBA-style operators.
- `SurfaceWave1DAnalyzer` computes Rayleigh and Love dispersion, eigenfunction amplitudes, site terms, and transfer
  functions.
- `stream_synth` loads SPECFEM `.semd` traces, station metadata, source time function, and run diagnostics.
- AFTAN is used to measure frequency-dependent phase/group velocity and amplitude on synthetic traces.
- Observed and predicted attributes are stored as xarray datasets for plotting and comparison.

## Current Limitations

- The code is partly exploratory and still contains local absolute paths.
- `pyproject.toml` describes a future package layout, but this checkout currently uses the legacy module names directly
  from `src/`.
- The comparison scripts assume paired horizontal/vertical traces ordered as `X, Z` or `CXX, CXZ`.
- The project has no formal test suite yet; the notebooks are currently the main integration checks.
