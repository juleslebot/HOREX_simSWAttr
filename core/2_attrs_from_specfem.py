import SWanalyz.SW1dAnalyzer as swamp
from SWAttriSynth.synthetic_stream import stream_synth
import argparse
from SWanalyz.config import get_value, load_config, output_directory


def _float_or_text(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return value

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
parser.add_argument("--nbgauss", help="Number of gaussian filter in the filter bank for aftan (nfin kw for tr.aftan)",
                    type=int, default=None, required=False)
parser.add_argument("--vmin", help="Minimum AFTAN search velocity in km/s",
                    type=float, default=None, required=False)
parser.add_argument("--vmax", help="Maximum AFTAN search velocity in km/s",
                    type=float, default=None, required=False)
parser.add_argument("--tmin", help="Minimum AFTAN period in seconds",
                    type=float, default=None, required=False)
parser.add_argument("--tmax", help="Maximum AFTAN period in seconds",
                    type=float, default=None, required=False)
parser.add_argument("--lambda_l", help="Damping for apparent-to-local velocity inversion, or 'l_curve'",
                    type=str, default=None, required=False)
parser.add_argument("--ignore_receiv", help="Number of near-source receivers to ignore in local inversion",
                    type=int, default=None, required=False)
parser.add_argument("--tstart", help="Starting time of the ellipticity window in seconds after trace start. Keeping only the surface waves improves the result.",
                    type=float, required=False)
parser.add_argument("--tend", help="End time of the ellipticity window in seconds after trace start. Keeping only the surface waves improves the result.",
                    type=float, required=False)
parser.add_argument("--channel", help="SPECFEM channel selector, for example '*' or 'CX*'.",
                    type=str, default=None, required=False)
parser.add_argument("--indplot", help="One or more station indices for diagnostic plots.",
                    type=int, nargs="*", required=False)

parser.add_argument("--source_root", help="Path to specfem save directory",
                    type=str, default=None)
parser.add_argument("--output_root", help="Path to save figures and netcdf",
                    type=str, default=None)

args = parser.parse_args()
cfg = load_config(args.config)

refy = args.refy if args.refy is not None else int(get_value(cfg, "prediction.refy"))
nbgauss = args.nbgauss if args.nbgauss is not None else int(get_value(cfg, "aftan.nbgauss"))
vmin = args.vmin if args.vmin is not None else float(get_value(cfg, "aftan.vmin"))
vmax = args.vmax if args.vmax is not None else float(get_value(cfg, "aftan.vmax"))
tmin = args.tmin if args.tmin is not None else float(get_value(cfg, "aftan.tmin"))
tmax = args.tmax if args.tmax is not None else float(get_value(cfg, "aftan.tmax"))
lambda_l = _float_or_text(args.lambda_l) if args.lambda_l is not None else get_value(cfg, "inversion.lambda_l")
ignore_receiv = (
    args.ignore_receiv
    if args.ignore_receiv is not None
    else int(get_value(cfg, "inversion.ignore_receiv"))
)
channel = args.channel if args.channel is not None else get_value(cfg, "aftan.channel")
source_root = args.source_root if args.source_root is not None else get_value(cfg, "paths.run_root")
output_root = args.output_root if args.output_root is not None else get_value(cfg, "paths.output_root")

# Open files and create python object
run_output_dir = output_directory(args.n, root=output_root)
path_nc = run_output_dir / f"dispertion_pred_refx{args.refx}.netcdf"
st = stream_synth(run_name=args.n,component=channel,base_dir=source_root)
sect = swamp.Specfem2DSection.from_specfem_proc_files(
    args.n,
    resampleX=True,
    source_root=source_root,
    output_root=output_root,
)
sect.attach_predictions(path_nc) # function has to be written

# Create and save netcdf
_ = sect.attach_observation(
    st,
    args.refx,
    nfin=nbgauss,
    vmin=vmin,
    vmax=vmax,
    tmin=tmin,
    tmax=tmax,
    lambda_l=lambda_l,
    ignore_receiv=ignore_receiv,
)
ds = sect.compare_obs_pred()
# ds.to_netcdf(run_output_dir / f"dispertion_obs_refx{args.refx}.netcdf")
dsss = sect.compare_obs_pred()
dsss.to_netcdf(run_output_dir / f"dispertion_refx{args.refx}.netcdf")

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
