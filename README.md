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

Expected SPECFEM run layout under the configured `paths.run_root`:

```text
<RUN_ROOT>/<RUN_NAME>/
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
<OUTPUT_ROOT>/<RUN_NAME>/SWAMP/
  tf_ix*_iy*.npz
  output_matrix.png
  SWAmp_profiles.png
  SWAmp_profiles.pdf

<OUTPUT_ROOT>/<RUN_NAME>/
  dispertion_pred_refx<REFX>.netcdf
  dispertion_refx<REFX>.netcdf
  amplification_vs_period.png
  site_terms_vs_period.png
```

The filename stem `dispertion` is kept for compatibility with the current scripts.

## Environment

The recommended handoff environment is defined in `environment.yml` and installed in editable mode. From the repository
root:

```bash
git checkout dev-sharing
mamba env create -f environment.yml
mamba activate ftan
python -m ipykernel install --user --name ftan --display-name "Python (ftan)"
python -c "import SWanalyz.SW1dAnalyzer, SWAttriSynth.synthetic_stream"
```

If editable installation is not available, the legacy fallback is to put `src/` on `PYTHONPATH` before running scripts
or notebooks:

```bash
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
```

## Configuration

Edit `config/horex_config.toml` before running the workflow on a new machine. It contains the paths and default
parameters that used to be scattered through scripts and notebooks:

```toml
[paths]
run_root = "~/run_specfem2d"
output_root = "~/run_specfem2d"
specfem2d_root = "~/specfem2D"

[environment]
mamba_env = "ftan"

[prediction]
nbt = 50
tmin = 0.05
tmax = 5.0
resample_dz_km = 0.1

[aftan]
nbgauss = 50
vmin = 2.0
vmax = 3.0
tmin = 0.05
tmax = 1.5

[inversion]
lambda_l = 1.0
ignore_receiv = 0
```

The default config path is `config/horex_config.toml`. To use another one:

```bash
export HOREX_CONFIG=<horex_config.toml>
```

## Usage

Run SPECFEM2D and archive a run:

```bash
./core/0_run_specfem.sh \
  -n my_run \
  -c <Par_file> \
  -s <SOURCE_FILE> \
  -m <MESH_FILE_OR_DIR> \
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
./core/2_attrs_from_specfem.sh -n my_run -x 0 \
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

## Theory Notes

The prediction step is local and column-based. Each receiver x-position is converted to a 1-D layered model, then
`disba_modified` computes the fundamental-mode Rayleigh/Love phase velocity `c(T)`, group velocity `U(T)`,
eigenfunctions, ellipticity, and sensitivity kernels. This assumes the medium near the receiver can be approximated by a
laterally homogeneous column, so it is most reliable for half-spaces and smooth lateral variations.

The modal site term used for predicted amplification is

```text
S_j(T) = u_j(0,T) / sqrt(I_j(T) U_j(T))
```

where `u_j(0,T)` is the surface eigenfunction component, `I_j(T)` is the depth integral of modal energy, and `U_j(T)` is
group velocity. Relative amplification is `S_site(T) / S_reference(T)`.

The observation step measures apparent attributes along source-receiver paths. AFTAN estimates a branch of the
time-frequency maximum using the predicted phase velocity as a guide curve. The apparent velocity is converted to local
velocity with a straight-ray slowness inversion:

```text
t_i(T) = d_i / V_app_i(T)
t(T) = G s(T)
(G.T G + lambda^2 I) ds = G.T (t - G s0)
v_local = 1 / (s0 + ds)
```

Here `G` contains ray length through each x-cell, `s0` is the reference slowness, and `lambda` is the damping parameter.
This inversion does not model finite-frequency sensitivity, multipathing, or scattering by sharp reservoirs; when those
effects dominate, the local velocity map can become unstable even if the forward SPECFEM simulation is fine.

## Parameter Tuning

- `--nbt`, `--tmin`, `--tmax`: prediction period grid. Use periods supported by both the mesh resolution and the source
  spectrum.
- `nfin` / `--nbgauss`: number of AFTAN filter periods. More filters give smoother plots but can expose duplicate or
  noisy picks in weak-energy bands.
- `vmin`, `vmax`: AFTAN search bounds in km/s. Keep them broad enough for the expected branch but not so broad that
  body waves or numerical noise are selected.
- `refx` / `ref_ix`: reference receiver/column for relative amplification. Use a simple, well-behaved site outside the
  anomaly when possible.
- `lambda_l`: damping for apparent-to-local velocity inversion. Increase it when local velocities become oscillatory;
  decrease it only when picks are clean and the model is underfitting.
- `ignore_receiv`: skip near-source receivers if the wave packet is not yet separated or source effects dominate.
- `resample_dz_km`: vertical resampling before DISBA modal integrals. Values around `0.05` to `0.1` km are a practical
  starting point for these synthetic tests.

## Maintenance Checklist

Before handing over or committing a new workflow change:

```bash
python -m py_compile src/SWanalyz/SW1dAnalyzer.py src/SWAttriSynth/synthetic_stream.py
./core/2_attrs_from_specfem.sh -n <small_existing_run> -x 20 --nbgauss 30
```

Keep large SPECFEM outputs in the configured `paths.run_root` rather than in git. Commit code, notebooks, small configuration files,
and documentation; avoid committing generated images, `.netcdf`, `.npz`, MiniSEED, or Office lock files.

## Current Limitations

- The code is partly exploratory and still contains local absolute paths.
- The comparison scripts assume paired horizontal/vertical traces ordered as `X, Z` or `CXX, CXZ`.
- The path-to-local inversion is a damped straight-ray approximation, not a full finite-frequency inversion.
- The project has no formal test suite yet; the notebooks and the small shell-script checks are currently the main
  integration checks.
