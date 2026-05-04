#!/usr/bin/env python
"""Build 1-D DISBA products from a completed SPECFEM2D run."""

from __future__ import annotations

import argparse
import glob
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import SWanalyz.SW1dAnalyzer as swamp
from disba_modified import AmplitudeSensitivity, EllipticitySensitivity, GroupSensitivity, PhaseSensitivity


def _parse_int_list(value: str) -> list[int]:
    try:
        return [int(item) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {value!r}") from exc


def _parse_float_list(value: str) -> list[float]:
    try:
        return [float(item) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated floats, got {value!r}") from exc


def _periods(args: argparse.Namespace) -> np.ndarray:
    if args.period_spacing == "log":
        return np.logspace(np.log10(args.period_min), np.log10(args.period_max), args.n_periods)
    return np.linspace(args.period_min, args.period_max, args.n_periods)


def _resolve_run_directory(args: argparse.Namespace) -> Path:
    if args.run_dir:
        return Path(args.run_dir).expanduser().resolve()
    return (Path(args.run_root).expanduser() / args.run_name).resolve()


def _find_proc_files(run_dir: Path) -> list[str]:
    pattern = str(run_dir / "DATA" / "proc*_rho_vp_vs.dat")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No SPECFEM2D proc files found with pattern: {pattern}")
    return files


def _output_format(output_dir: Path, filename: str) -> str:
    return str(output_dir.parent.parent / "{}" / output_dir.name / filename)


def _output_directory_format(output_dir: Path) -> str:
    return str(output_dir.parent.parent / "{}" / output_dir.name) + "/"


def _add_section_to_dataset(ds, section: swamp.Specfem2DSection):
    ds = ds.assign_coords(depth_m=("depth_m", section.depth_m))
    ds["surface_elevation_m"] = ("x", section.surface_elevation_m)
    ds["vp_mps"] = (("x", "depth_m"), section.vp_mps[:, 0, :])
    ds["vs_mps"] = (("x", "depth_m"), section.vs_mps[:, 0, :])
    ds["rho_kgm3"] = (("x", "depth_m"), section.rho_kgm3[:, 0, :])

    ds["x"].attrs.update({"long_name": "horizontal coordinate", "units": "m"})
    ds["f"].attrs.update({"long_name": "period", "units": "s"})
    ds["depth_m"].attrs.update({"long_name": "depth below local surface", "units": "m"})
    ds["surface_elevation_m"].attrs.update({"long_name": "surface elevation", "units": "m"})
    ds["vp_mps"].attrs.update({"long_name": "P-wave velocity", "units": "m/s"})
    ds["vs_mps"].attrs.update({"long_name": "S-wave velocity", "units": "m/s"})
    ds["rho_kgm3"].attrs.update({"long_name": "density", "units": "kg/m3"})
    return ds


def _kernel_values(operator, period: float, wave: str, parameter: str, expected_size: int) -> np.ndarray:
    try:
        result = operator(period, mode=0, wave=wave, parameter=parameter)
    except Exception:
        try:
            result = operator(period, mode=0, parameter=parameter)
        except Exception:
            return np.full(expected_size, np.nan, float)

    values = np.asarray(getattr(result, "kernel", np.nan), float)
    if values.size != expected_size:
        return np.full(expected_size, np.nan, float)
    return values


def _amplitude_kernel_values(
    operator,
    period: float,
    component: int,
    parameter: str,
    expected_size: int,
) -> np.ndarray:
    try:
        result = operator(period, mode=0, component=component, parameter=parameter)
    except Exception:
        return np.full(expected_size, np.nan, float)

    values = np.asarray(getattr(result, "kernel", np.nan), float)
    if values.size != expected_size:
        return np.full(expected_size, np.nan, float)
    return values


def _compute_sensitivity_kernel_data(
    section: swamp.Specfem2DSection,
    ix_values: list[int],
    periods: list[float],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    kernel_names = [
        "rayleigh_phase",
        "rayleigh_group",
        "rayleigh_ellipticity",
        "love_phase",
        "love_group",
        "rayleigh_amplitude_z",
        "rayleigh_amplitude_h",
        "love_amplitude_t",
    ]
    parameters = ["velocity_p", "velocity_s", "density"]

    first_model = section.build_layered_model(ix_values[0])
    depth_km = np.cumsum(first_model.thickness_km) - 0.5 * first_model.thickness_km
    data = np.full(
        (len(ix_values), len(periods), len(kernel_names), len(parameters), depth_km.size),
        np.nan,
        float,
    )

    for ix_i, ix in enumerate(ix_values):
        model = section.build_layered_model(ix)
        model_depth_km = np.cumsum(model.thickness_km) - 0.5 * model.thickness_km
        if model_depth_km.size != depth_km.size or not np.allclose(model_depth_km, depth_km):
            warnings.warn(f"Skipping kernel data for ix={ix}: depth grid differs from ix={ix_values[0]}.")
            continue

        thk = np.asarray(model.thickness_km, float)
        velocity_model = (
            thk,
            np.asarray(model.vp_kms, float),
            np.asarray(model.vs_kms, float),
            np.asarray(model.rho_gcc, float),
        )
        phase = PhaseSensitivity(*velocity_model)
        group = GroupSensitivity(*velocity_model)
        ellipticity = EllipticitySensitivity(*velocity_model)
        amplitude = AmplitudeSensitivity(*velocity_model)

        for period_i, period in enumerate(periods):
            for parameter_i, parameter in enumerate(parameters):
                raw = {
                    "rayleigh_phase": _kernel_values(phase, period, "rayleigh", parameter, depth_km.size),
                    "rayleigh_group": _kernel_values(group, period, "rayleigh", parameter, depth_km.size),
                    "rayleigh_ellipticity": _kernel_values(ellipticity, period, "rayleigh", parameter, depth_km.size),
                    "love_phase": _kernel_values(phase, period, "love", parameter, depth_km.size),
                    "love_group": _kernel_values(group, period, "love", parameter, depth_km.size),
                    "rayleigh_amplitude_z": _amplitude_kernel_values(
                        amplitude, period, 0, parameter, depth_km.size
                    ),
                    "rayleigh_amplitude_h": _amplitude_kernel_values(
                        amplitude, period, 1, parameter, depth_km.size
                    ),
                    "love_amplitude_t": _amplitude_kernel_values(amplitude, period, 2, parameter, depth_km.size),
                }
                for kernel_i, kernel_name in enumerate(kernel_names):
                    data[ix_i, period_i, kernel_i, parameter_i, :] = raw[kernel_name] / thk

    return depth_km, data, kernel_names, parameters


def _add_sensitivity_kernels_to_dataset(
    ds,
    section: swamp.Specfem2DSection,
    ix_values: list[int],
    periods: list[float],
):
    depth_km, kernels, kernel_names, parameters = _compute_sensitivity_kernel_data(section, ix_values, periods)

    ds = ds.assign_coords(
        kernel_ix=("kernel_ix", ix_values),
        kernel_x_m=("kernel_ix", section.x_m[ix_values]),
        kernel_period_s=("kernel_period_s", periods),
        sensitivity_type=("sensitivity_type", kernel_names),
        sensitivity_parameter=("sensitivity_parameter", parameters),
        kernel_depth_km=("kernel_depth_km", depth_km),
    )
    ds["sensitivity_kernel_per_km"] = (
        (
            "kernel_ix",
            "kernel_period_s",
            "sensitivity_type",
            "sensitivity_parameter",
            "kernel_depth_km",
        ),
        kernels,
    )
    ds["sensitivity_kernel_per_km"].attrs.update(
        {
            "long_name": "DISBA sensitivity kernel divided by layer thickness",
            "note": "Computed for selected --sensitivity-ix and --sensitivity-periods values.",
        }
    )
    return ds


def _plot_figures(
    section: swamp.Specfem2DSection,
    output_dir: Path,
    profile_ix: list[int],
    sensitivity_ix: list[int],
    sensitivity_periods: list[float],
    strict: bool,
) -> None:
    def run_plot(label: str, callback) -> None:
        try:
            callback()
            plt.close("all")
        except Exception as exc:
            plt.close("all")
            if strict:
                raise
            warnings.warn(f"Skipping {label}: {exc}")

    run_plot(
        "cross-section figure",
        lambda: section.plot_cross_section(outfile_format=_output_format(output_dir, "output_matrix.png")),
    )

    for ix in profile_ix:
        if len(profile_ix) == 1 and ix == 0:
            profile_name = "SWAmp_profiles"
        else:
            profile_name = f"SWAmp_profiles_ix{ix:04d}"
        run_plot(
            f"profile figure for ix={ix}",
            lambda ix=ix, profile_name=profile_name: section.plot_column(
                ix=ix,
                output_format=_output_format(output_dir, profile_name),
            ),
        )

    for ix in sensitivity_ix:
        for period in sensitivity_periods:
            run_plot(
                f"sensitivity figure for ix={ix}, T={period:g}s",
                lambda ix=ix, period=period: section.plot_sensitivity_period(
                    period=period,
                    ix=ix,
                    output_format=_output_directory_format(output_dir),
                ),
            )


def build_1d_simulation(args: argparse.Namespace) -> Path:
    run_dir = _resolve_run_directory(args)
    output_dir = run_dir / args.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    proc_files = _find_proc_files(run_dir)
    periods = _periods(args)

    print(f"Reading {len(proc_files)} SPECFEM2D proc file(s) from {run_dir / 'DATA'}")
    section = swamp.Specfem2DSection.from_specfem_proc_files(proc_files)

    analyzer = swamp.SurfaceWave1DAnalyzer(
        periods=periods,
        vs_floor_kms=args.vs_floor_kms,
        resample_dz_km=args.resample_dz_km,
        skip_love_if_no_guide=not args.force_love,
    )

    print(
        f"Computing theoretical 1D products for {section.x_m.size} x-column(s), "
        f"{periods.size} period(s), reference ix={args.ref_ix}, iy={args.ref_iy}"
    )
    ds = section.apply_analyser(
        analyzer,
        ref_ix=args.ref_ix,
        ref_iy=args.ref_iy,
        run_name=args.run_name,
        oudir_format=_output_directory_format(output_dir),
    )
    ds = _add_section_to_dataset(ds, section)

    sensitivity_ix = args.sensitivity_ix if args.sensitivity_ix is not None else args.profile_ix
    if args.save_sensitivity_kernels:
        print("Computing selected sensitivity kernels for netCDF output")
        ds = _add_sensitivity_kernels_to_dataset(ds, section, sensitivity_ix, args.sensitivity_periods)

    netcdf_path = run_dir / args.netcdf_name
    if args.save_netcdf:
        print(f"Writing netCDF: {netcdf_path}")
        ds.to_netcdf(netcdf_path)

    if args.save_figures:
        print(f"Writing figures to: {output_dir}")
        _plot_figures(
            section=section,
            output_dir=output_dir,
            profile_ix=args.profile_ix,
            sensitivity_ix=sensitivity_ix,
            sensitivity_periods=args.sensitivity_periods,
            strict=args.strict_plots,
        )

    print(f"Done. Products saved under: {run_dir}")
    return netcdf_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract a SPECFEM2D structure and compute theoretical DISBA dispersion products.",
    )
    parser.add_argument("-n", "--run-name", required=True, help="Run name under --run-root.")
    parser.add_argument(
        "--run-root",
        default="~/run_specfem2d",
        help="Root directory containing SPECFEM2D run folders. Default: ~/run_specfem2d",
    )
    parser.add_argument("--run-dir", default=None, help="Direct path to the run directory. Overrides --run-root.")
    parser.add_argument("--output-subdir", default="SWAMP", help="Subdirectory for figures and per-column .npz files.")
    parser.add_argument("--netcdf-name", default="1d_swamp.netcdf", help="NetCDF filename saved in the run directory.")

    parser.add_argument("--period-min", type=float, default=0.05, help="Minimum period in seconds.")
    parser.add_argument("--period-max", type=float, default=5.0, help="Maximum period in seconds.")
    parser.add_argument("--n-periods", type=int, default=50, help="Number of periods.")
    parser.add_argument(
        "--period-spacing",
        choices=("log", "linear"),
        default="log",
        help="Period sampling. Default matches the notebook: log.",
    )

    parser.add_argument("--ref-ix", type=int, default=0, help="Reference x-index for transfer functions.")
    parser.add_argument("--ref-iy", type=int, default=0, help="Reference y-index for transfer functions.")
    parser.add_argument(
        "--profile-ix",
        type=_parse_int_list,
        default=[0],
        help="Comma-separated x-indices for profile figures. Default: 0",
    )
    parser.add_argument(
        "--sensitivity-ix",
        type=_parse_int_list,
        default=None,
        help="Comma-separated x-indices for sensitivity figures/kernel data. Default: --profile-ix",
    )
    parser.add_argument(
        "--sensitivity-periods",
        type=_parse_float_list,
        default=[2.0],
        help="Comma-separated periods in seconds for sensitivity figures/kernel data. Default: 2",
    )

    parser.add_argument("--vs-floor-kms", type=float, default=0.0, help="Optional Vs floor passed to DISBA.")
    parser.add_argument("--resample-dz-km", type=float, default=None, help="Optional DISBA resampling dz in km.")
    parser.add_argument("--force-love", action="store_true", help="Try Love waves even without a detected waveguide.")

    parser.add_argument("--no-netcdf", dest="save_netcdf", action="store_false", help="Do not write the netCDF file.")
    parser.add_argument("--no-figures", dest="save_figures", action="store_false", help="Do not write figures.")
    parser.add_argument(
        "--no-sensitivity-kernel-data",
        dest="save_sensitivity_kernels",
        action="store_false",
        help="Do not include selected sensitivity kernels in the netCDF file.",
    )
    parser.add_argument("--strict-plots", action="store_true", help="Fail if any figure cannot be generated.")

    parser.set_defaults(save_netcdf=True, save_figures=True, save_sensitivity_kernels=True)
    args = parser.parse_args(argv)

    if args.period_min <= 0 or args.period_max <= 0:
        parser.error("--period-min and --period-max must be positive")
    if args.period_min >= args.period_max:
        parser.error("--period-min must be smaller than --period-max")
    if args.n_periods <= 0:
        parser.error("--n-periods must be positive")
    if not args.profile_ix:
        parser.error("--profile-ix must contain at least one index")
    if args.sensitivity_ix is not None and not args.sensitivity_ix:
        parser.error("--sensitivity-ix must contain at least one index")
    if not args.sensitivity_periods:
        parser.error("--sensitivity-periods must contain at least one period")

    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    build_1d_simulation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
