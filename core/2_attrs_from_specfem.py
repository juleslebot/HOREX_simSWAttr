import glob
import SWanalyz.SW1dAnalyzer as swamp
from SWAttriSynth.synthetic_stream import stream_synth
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
parser.add_argument("--nbgauss", help="Number of gaussian filter in the filter bank for aftan (nfin kw for tr.aftan)",
                    type=int, default=50, required=False)
parser.add_argument("--tstart", help="Strating time of the window toget the ellipticity in sec after the trace start time. Keeping only the surface waves will improve the results.",
                    type=float, required=False)
parser.add_argument("--tend", help="End time of the window toget ellipticity in sec after the trace start time. Keeping only the surface waves will improve the results.",
                    type=float, required=False)
parser.add_argument("--channel", help="One or mutliple station you want to have some plots for.",
                    type=str, default='*', required=False)
parser.add_argument("--indplot", help="One or mutliple station you want to have some plots for.",
                    type=int, required=False)

parser.add_argument("--source_root", help="Path to specfem save directory",
                    type=str, default="/Users/mantle8/run_specfem2d")
parser.add_argument("--output_root", help="Path to save figures and netcdf",
                    type=str, default="/Users/mantle8/run_specfem2d")

args = parser.parse_args()

# Open files and create python object
path_nc = f'{args.output_root}/{args.n}/dispertion_pred_refx{args.refx}.netcdf'
st = stream_synth(run_name=args.n,component=args.channel)
sect = swamp.Specfem2DSection.from_specfem_proc_files(args.n,resampleX=True)
sect.attach_predictions(path_nc) # function has to be written

# Create and save netcdf
_ = sect.attach_observation(st,args.refx,nfin=args.nbgauss)
ds = sect.compare_obs_pred()
# ds.to_netcdf(f'{args.output_root}/{args.n}/dispertion_obs_refx{args.refx}.netcdf')
dsss = sect.compare_obs_pred()
dsss.to_netcdf(f'{args.output_root}/{args.n}/dispertion_refx{args.refx}.netcdf')

# Make some plots
st.plot_section_raw(scale=1E+6,show_plot=False)
st.plot_section_propagation(normalise='trace',scale=1,show_plot=False)
if args.indplot:
    for ind in args.indplot:
        # st.plot_c_branches(ind,-2000,2000,500)
        st[ind].plotftan(plotflag=0)
        st.plot_ellipt(2*ind//2,2*ind//2+1,sect.xr_results,t_start=args.tstart,t_end=args.tend)
        st.plot_attrs(2*ind//2,2*ind//2+1,sect.xr_results)

sect.plot_site_terms()
sect.plot_amplifications()
sect.plot_amplitude_section()