import glob
import SWanalyz.SW1dAnalyzer as swamp
import numpy as np
import argparse
import os

# Configure argument parser
parser = argparse.ArgumentParser()
parser.add_argument("n", help="Specfem run name",
                    type=str)
parser.add_argument("refx", help="X index for reference site",
                    type=int)

parser.add_argument("--refy", help="Y index for reference site",
                    type=int, default=0, required=False)
parser.add_argument("--tlog", help="Use log or linear spaced periods",
                    action="store_true", default=True, required=False)
parser.add_argument("--nbt", help="Length of period vector in dispersion analysis",
                    type=int, default=50, required=False)
parser.add_argument("--tmin", help="Minimal period for dispersion analysis",
                    type=float, default=.05, required=False)
parser.add_argument("--tmax", help="Maximal period for dispersion analysis",
                    type=float, default=5, required=False)
parser.add_argument("--per_sk", help="Period sensitivity kernel are computed",
                    type=float, required=False)

parser.add_argument("--source_root", help="Path to specfem save directory",
                    type=str, default="/Users/mantle8/run_specfem2d")
parser.add_argument("--output_root", help="Path to save figures and netcdf",
                    type=str, default="/Users/mantle8/run_specfem2d")


args = parser.parse_args()

# Open files and create python object
filepaths = glob.glob(f'{args.source_root}/{args.n}/DATA/proc*_rho_vp_vs.dat')
sect = swamp.Specfem2DSection.from_specfem_proc_files(filepaths)
analyzer = swamp.SurfaceWave1DAnalyzer(periods=np.logspace(np.log10(args.tmin),np.log10(args.tmax),args.nbt))

# Create and save netcdf
ds = sect.apply_analyser(analyzer,ref_ix=args.refx,ref_iy=args.refy,run_name=args.n)
ds.to_netcdf(f'{args.output_root}/{args.n}/dispertion_refx{args.refx}.netcdf')

# Make some plots
sect.plot_cross_section()
sect.plot_column(ix=args.refx)
if args.per_sk:
    sect.plot_sensitivity_period(period=args.per_sk,ix=args.refx)