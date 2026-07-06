import SWanalyz.SW1dAnalyzer as swamp
import numpy as np
import argparse
from SWanalyz.config import get_value, load_config, output_directory

# Configure argument parser
parser = argparse.ArgumentParser()
parser.add_argument("n", help="Specfem run name",
                    type=str)
parser.add_argument("refx", help="X index for reference site",
                    type=int)

parser.add_argument("--config", help="Path to horex_config.toml",
                    type=str, default=None, required=False)
parser.add_argument("--refy", help="Y index for reference site",
                    type=int, default=None, required=False)
parser.add_argument("--tlog", help="Use log or linear spaced periods",
                    action="store_true", default=None, required=False)
parser.add_argument("--nbt", help="Length of period vector in dispersion analysis",
                    type=int, default=None, required=False)
parser.add_argument("--tmin", help="Minimal period for dispersion analysis",
                    type=float, default=None, required=False)
parser.add_argument("--tmax", help="Maximal period for dispersion analysis",
                    type=float, default=None, required=False)
parser.add_argument("--per_sk", help="Period sensitivity kernel are computed",
                    type=float, required=False)
parser.add_argument("--resample_dz_km", help="Vertical resampling step before DISBA integration",
                    type=float, default=None, required=False)

parser.add_argument("--source_root", help="Path to specfem save directory",
                    type=str, default=None)
parser.add_argument("--output_root", help="Path to save figures and netcdf",
                    type=str, default=None)


args = parser.parse_args()
cfg = load_config(args.config)

refy = args.refy if args.refy is not None else int(get_value(cfg, "prediction.refy"))
nbt = args.nbt if args.nbt is not None else int(get_value(cfg, "prediction.nbt"))
tmin = args.tmin if args.tmin is not None else float(get_value(cfg, "prediction.tmin"))
tmax = args.tmax if args.tmax is not None else float(get_value(cfg, "prediction.tmax"))
tlog = args.tlog if args.tlog is not None else bool(get_value(cfg, "prediction.tlog"))
resample_dz_km = (
    args.resample_dz_km
    if args.resample_dz_km is not None
    else float(get_value(cfg, "prediction.resample_dz_km"))
)
source_root = args.source_root if args.source_root is not None else get_value(cfg, "paths.run_root")
output_root = args.output_root if args.output_root is not None else get_value(cfg, "paths.output_root")
periods = np.logspace(np.log10(tmin), np.log10(tmax), nbt) if tlog else np.linspace(tmin, tmax, nbt)

# Open files and create python object
sect = swamp.Specfem2DSection.from_specfem_proc_files(
    args.n,
    resampleX=True,
    source_root=source_root,
    output_root=output_root,
)
analyzer = swamp.SurfaceWave1DAnalyzer(periods=periods,resample_dz_km=resample_dz_km)

# Create and save netcdf
ds = sect.apply_analyser(analyzer,ref_ix=args.refx,ref_iy=refy,run_name=args.n,output_root=output_root)
run_output_dir = output_directory(args.n, root=output_root)
run_output_dir.mkdir(parents=True, exist_ok=True)
ds.to_netcdf(run_output_dir / f"dispertion_pred_refx{args.refx}.netcdf")

# Make some plots
sect.plot_cross_section()
sect.plot_column(ix=args.refx)
if args.per_sk:
    sect.plot_sensitivity_period(period=args.per_sk,ix=args.refx)
