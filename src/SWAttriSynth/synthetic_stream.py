"""ObsPy helpers for SPECFEM2D synthetic seismograms.

``stream_synth`` keeps the SPECFEM traces, receiver geometry, source spectrum,
and run diagnostics together. It is the observation side of the workflow:
traces are passed through AFTAN, then the measured apparent velocities,
amplitudes, and horizontal/vertical amplitude ratios are compared with the
1-D predictions from :mod:`SWanalyz.SW1dAnalyzer`.
"""

import os
import matplotlib.pyplot as plt
import glob
import numpy as np
import pandas as pd
import re
import obspy as obs
from obspy.signal import cross_correlation as obscc
from scipy.signal import periodogram,hilbert
from PIL import Image as PImage
import fnmatch
from scipy.interpolate import CubicSpline
from scipy.integrate import cumulative_trapezoid as cumtrapz
import xarray as xr

from aftan import pyaftan as aftan
from SWanalyz.config import get_path
from SWAttriSynth.synthetic_trace import ftan_synth

class stream_synth(obs.Stream):
    """ObsPy ``Stream`` subclass with SPECFEM2D run metadata attached.

    Parameters
    ----------
    run_name
        Name of the archived run under ``base_dir``.
    traces
        Existing traces to wrap. If ``run_name`` is omitted, the object is
        initialized in observed-only mode and does not read SPECFEM files.
    station_positions
        Optional table with station ``name``, ``network``, ``x`` and ``z``.
        For observed data, ``x`` is the source-receiver coordinate in meters.
        If omitted, positions are inferred from ``trace.stats.distance`` or
        ``trace.stats.sac.dist``.
    xsource, zsource
        Source coordinates in meters for observed-only mode.
    component
        SPECFEM component glob, for example ``"*"`` or ``"CX*"``.
    base_dir
        Directory containing archived runs. If omitted, the value comes from
        ``config/horex_config.toml``.
    """

    # INTERNAL USE ROUTINES

    def __init__(
        self,
        run_name=None,
        traces=None,
        component="*",
        base_dir=None,
        station_positions=None,
        xsource=0.0,
        zsource=0.0,
        source_f0=None,
    ):
        self.component = None
        if traces is not None:
            if isinstance(traces, obs.Trace):
                traces = obs.Stream([traces])
            super().__init__()
            self.RUN_NAME = run_name or "observed"
            if run_name is not None:
                base_dir = get_path("run_root") if base_dir is None else base_dir
                self.base_dir = os.path.expanduser(os.path.join(str(base_dir), run_name))
                self.output_dir = os.path.join(self.base_dir, "OUTPUT_FILES")
                self.data_dir = os.path.join(self.base_dir, "DATA")
            else:
                self.base_dir = None
                self.output_dir = None
                self.data_dir = None
            self.component = component
            self.log = {}
            self.params = {}
            self.xsource = float(xsource)
            self.zsource = float(zsource)
            self.source_f0 = source_f0
            self.source_params = {}
            self.pos_sta = self._coerce_station_positions(station_positions, traces)
            self._init_real_data(traces)
            self._init_observed_properties()
            return

        if run_name:
            super().__init__()
            self.component = component
            pass
        else: raise TypeError(f"stream_synth.__init__() expect one of the following keyword argument 'run_name' or 'traces'.")
        self.RUN_NAME = run_name
        base_dir = get_path("run_root") if base_dir is None else base_dir
        self.base_dir = os.path.expanduser(os.path.join(str(base_dir), run_name))
        self.output_dir = os.path.join(self.base_dir, "OUTPUT_FILES")
        self.data_dir = os.path.join(self.base_dir, "DATA")
        self.sismo_paths = sorted(glob.glob(os.path.join(self.output_dir, f"*.{component}.semd")))
        self.minimum_period_path = sorted(glob.glob(os.path.join(self.output_dir, f"*_res_minimum_period.vtk")))
        self.source_time_path = os.path.join(self.output_dir, "plot_source_time_function.txt")
        self.source_path = os.path.join(self.data_dir, "SOURCE")
        self.param_path = os.path.join(self.data_dir, "Par_file")
        self.station_path = os.path.join(self.output_dir, "output_list_stations.txt")
        self.imgs_path = sorted(glob.glob(os.path.join(self.output_dir, "forward_image*.jpg")))
        self.log_mesh_path = os.path.join(self.output_dir, "xmeshfem2D.log")
        self.log_sem_path = os.path.join(self.output_dir, "xspecfem2D.log")
        self.log = self._read_log_file()
        self.params = self._read_parameter_file()
        self.pos_sta = pd.read_csv(self.station_path, sep=r"\s+", names=("name", "network", "x", "z"))
        self._init_source()
        self._init_geometry()
        self._init_interfaces()
        self._init_data()
        self._init_simulation_properties()
        # self.filter('lowpass',freq=self.simulation_frequency_validity,zerophase=True)

    @staticmethod
    def _trace_distance_m(trace):
        distance = getattr(trace.stats, "distance", np.nan)
        try:
            distance = float(distance)
        except (TypeError, ValueError):
            distance = np.nan
        if np.isfinite(distance):
            return distance

        shorthand_dist = getattr(trace.stats, "dist", np.nan)
        try:
            shorthand_dist = float(shorthand_dist)
        except (TypeError, ValueError):
            shorthand_dist = np.nan
        if np.isfinite(shorthand_dist):
            return shorthand_dist * 1000.0 if abs(shorthand_dist) < 1000.0 else shorthand_dist

        sac = getattr(trace.stats, "sac", None)
        if sac is not None:
            try:
                return float(sac.get("dist", np.nan)) * 1000.0
            except AttributeError:
                return float(getattr(sac, "dist", np.nan)) * 1000.0
        return np.nan

    def _coerce_station_positions(self, station_positions, traces):
        if station_positions is not None:
            pos = pd.DataFrame(station_positions).copy()
            if "station" in pos.columns and "name" not in pos.columns:
                pos = pos.rename(columns={"station": "name"})
            if "network" not in pos.columns:
                pos["network"] = ""
            if "z" not in pos.columns:
                pos["z"] = 0.0
            required = {"name", "x", "z"}
            missing = required.difference(pos.columns)
            if missing:
                raise ValueError(f"station_positions is missing columns: {sorted(missing)}")
            return pos[["name", "network", "x", "z"]]

        rows = []
        for trace in traces:
            distance = self._trace_distance_m(trace)
            rows.append({
                "name": getattr(trace.stats, "station", ""),
                "network": getattr(trace.stats, "network", ""),
                "x": self.xsource + distance if np.isfinite(distance) else np.nan,
                "z": 0.0,
            })
        return pd.DataFrame(rows).drop_duplicates(subset=["name", "network"], keep="first")

    def _distance_from_station_table(self, trace):
        station = getattr(trace.stats, "station", "")
        network = getattr(trace.stats, "network", "")
        rows = self.pos_sta[(self.pos_sta.name == station) & (self.pos_sta.network == network)]
        if rows.empty:
            rows = self.pos_sta[self.pos_sta.name == station]
        if rows.empty:
            return np.nan
        return float(rows.x.iloc[0]) - self.xsource

    def _init_real_data(self, traces):
        for trace in traces:
            copied = trace.copy()
            distance_m = self._trace_distance_m(copied)
            if not np.isfinite(distance_m):
                distance_m = self._distance_from_station_table(copied)
            stats = copied.stats.copy()
            stats["distance"] = distance_m
            sac = {
                'b': float(copied.times()[0]),
                'e': float(copied.times()[-1]),
                'dist': distance_m,
            }
            if np.isfinite(distance_m):
                sac["dist"] = distance_m / 1000.0
            stats["sac"] = sac
            self.append(aftan.aftantrace(data=np.asarray(copied.data, dtype=np.float32), header=stats))

    def _init_observed_properties(self):
        self.source_t = np.array([])
        self.source_h = np.array([])
        self.source_z = np.array([])
        self.fs_source = np.nan
        self.simulation_dt = np.nan
        self.simulation_nstep = 0
        self.simulation_nproc = 0
        self.simulation_maxvelocity = np.nan
        self.simulation_min_s_velocity = np.nan
        self.simulation_min_element_size = np.nan
        self.min_grid_size = np.nan
        self.max_grid_size = np.nan
        self.simulation_frequency_validity = np.nan
        self.CFL = np.nan
        self.simulation_duration = np.nan
        self.max_suggested_dt = np.nan
        self.max_suggested_source_freq = np.nan

    def _parse_scalar(self, value):
        value = value.split('#', 1)[0].strip()
        if not value:
            return None
        low = value.lower()
        if low in {'.true.', 'true'}:
            return True
        if low in {'.false.', 'false'}:
            return False
        numeric_value = value.replace('d', 'e').replace('D', 'E')
        try:
            number = float(numeric_value)
        except ValueError:
            return value
        if number.is_integer():
            return int(number)
        return number

    def _read_parameter_file(self):
        params = {}
        with open(self.param_path, 'r') as param:
            for raw_line in param:
                line = raw_line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                key, value = line.split('=', 1)
                params[key.strip()] = self._parse_scalar(value)
        return params

    def _read_log_file(self):
        sem_log = {}
        with open(self.log_sem_path, 'r') as param:
            for raw_line in param:
                line = raw_line.strip()
                if not line or not line.startswith('*** ') or (('=' not in line) and (':' not in line)):
                    continue
                if ':' in line: key, value = line.split(':', 1) 
                elif '=' in line:  key, value = line.split('=', 1) 
                sem_log[key[3:].strip()] = value
        return sem_log
    
    def _read_materials(self):
        materials = []
        nbmodels = int(self.params.get('nbmodels', 0) or 0)
        in_material_block = False
        with open(self.param_path, 'r') as param:
            for raw_line in param:
                line = raw_line.strip()
                if not line or line.startswith('#'):
                    continue
                if line.startswith('nbmodels'):
                    in_material_block = True
                    continue
                if in_material_block and line.startswith('interfacesfile'):
                    break
                if not in_material_block:
                    continue
                parts = line.split()
                if len(parts) >= 5 and parts[0].lstrip('-').isdigit():
                    try:
                        material = {
                            'id': int(parts[0]),
                            'type': int(parts[1]),
                            'rho': float(parts[2]),
                            'vp': float(parts[3]),
                            'vs': float(parts[4]),
                        }
                    except ValueError:
                        continue
                    materials.append(material)
                    if len(materials) >= nbmodels:
                        break
        return materials

    def _init_source(self):
        """Read SPECFEM SOURCE and source-time-function diagnostics.

        For Ricker sources (``time_function_type == 1``), SPECFEM writes the
        actual source pulse in ``plot_source_time_function.txt``. The analytic
        Ricker spectrum is rescaled to that file at ``f0`` so pyprop8
        validation and spectrum plots use the same amplitude convention as the
        SPECFEM run.
        """
        source_data = np.loadtxt(self.source_time_path)
        self.source_t = source_data[:, 0]
        self.source_h = source_data[:, 1]
        self.source_z = source_data[:, 2]
        self.fs_source = 1 / np.mean(np.diff(self.source_t))

        self.source_params = {}
        with open(self.source_path, 'r') as source:
            for raw_line in source:
                line = raw_line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                key, value = line.split('=', 1)
                self.source_params[key.strip()] = self._parse_scalar(value)

        self.xsource = float(self.source_params.get('xs', 0.0))
        self.zsource = float(self.source_params.get('zs', 0.0))
        self.source_f0 = self.source_params.get('f0')

        if self.source_params['time_function_type']== 1:
            self.source_func_spectrum = lambda w: w**2/2/np.pi**(2.5)/self.source_f0**3 * np.exp(-w**2/4/np.pi**2/self.source_f0**2)
            ind0 = np.argmin(np.abs(self.source_t))
            sourceZ = np.concatenate((self.source_z[ind0:],self.source_z[:ind0]))
            self.source_fftz = np.fft.fftshift(np.fft.fft(sourceZ))
            self.source_fftfrq = np.fft.fftshift(np.fft.fftfreq(len(self.source_fftz),1/self.fs_source))
            ratio = np.abs(self.source_fftz/self.source_func_spectrum(2*np.pi*self.source_fftfrq))[self.source_fftfrq==self.source_fftfrq[np.argmin(np.abs(self.source_fftfrq-self.source_f0))]][0]
            self.source_func_spectrum = lambda w: ratio * w**2/2/np.pi**(2.5)/self.source_f0**3 * np.exp(-w**2/4/np.pi**2/self.source_f0**2)

    def _init_geometry(self):
        self.interface_filename = str(self.params.get('interfacesfile', '')).replace('./', '').strip()
        self.interface_path = os.path.join(self.data_dir, self.interface_filename)
        self.xmin = float(self.params.get('xmin', 0.0))
        self.xmax = float(self.params.get('xmax', 0.0))
        self.nx = int(self.params.get('nx', 0))
        self.ngnod = int(self.params.get('NGNOD', 0) or 0)

    def _init_interfaces(self):
        numeric_rows = []
        with open(self.interface_path, 'r') as interface:
            for raw_line in interface:
                line = raw_line.strip()
                if not line or line.startswith('#'):
                    continue
                values = [float(item.replace('d', 'e').replace('D', 'E')) for item in line.split()]
                numeric_rows.append(values)

        self.n_intrfc = int(numeric_rows[0][0])
        row_index = 1
        list_intrfc = []
        for _ in range(self.n_intrfc):
            npts = int(numeric_rows[row_index][0])
            row_index += 1
            coords = np.array(numeric_rows[row_index:row_index + npts], dtype=float)
            row_index += npts
            list_intrfc.append(coords)

        self.layer_element_counts = [int(row[0]) for row in numeric_rows[row_index:]]
        self.list_interface = list_intrfc
        self.height = max(float(interface[:, 1].max()) for interface in list_intrfc)

    def _station_distance_km(self, station_name):
        sta = self.pos_sta.loc[self.pos_sta.name == station_name]
        if sta.empty:
            return np.nan
        dx = float(sta.x.iloc[0]) - self.xsource
        return dx / 1000.0

    def _init_data(self):
        for f in self.sismo_paths:
            tr = np.loadtxt(f,dtype=np.float32)
            times = tr[:, 0]
            data = tr[:, 1]
            fs = 1 / np.mean(np.diff(times))
            info = os.path.basename(f).split('.')
            dist = self._station_distance_km(info[1])
            sac = {
                'b': float(times[0]),
                'e': float(times[-1]),
                'dist': dist,
            }
            stats = {
                'sampling_rate': fs,
                'delta': 1 / fs,
                'npts': len(data),
                'network': info[0],
                'location': 'None',
                'station': info[1],
                'channel': info[2],
                'sac': sac,
                'distance': dist*1E+3
            }

            tr = aftan.aftantrace(data=data, header=stats)
            self.append(tr)

    def _compute_min_element_size(self):
        horizontal_size = (self.xmax - self.xmin) / self.nx if self.nx else np.nan
        if not self.layer_element_counts or len(self.list_interface) < 2:
            return horizontal_size

        x_samples = np.linspace(self.xmin, self.xmax, 512)
        vertical_sizes = []
        for lower, upper, nz in zip(self.list_interface[:-1], self.list_interface[1:], self.layer_element_counts):
            if not nz:
                continue
            lower_z = np.interp(x_samples, lower[:, 0], lower[:, 1])
            upper_z = np.interp(x_samples, upper[:, 0], upper[:, 1])
            thickness = np.min(upper_z - lower_z)
            vertical_sizes.append(thickness / nz)
        # candidates = [size for size in [horizontal_size, *vertical_sizes] if np.isfinite(size) and size > 0]
        return min(min(vertical_sizes),horizontal_size)
    
    def _compute_max_element_size(self):
        horizontal_size = (self.xmax - self.xmin) / self.nx if self.nx else np.nan
        if not self.layer_element_counts or len(self.list_interface) < 2:
            return horizontal_size

        x_samples = np.linspace(self.xmin, self.xmax, 512)
        vertical_sizes = []
        for lower, upper, nz in zip(self.list_interface[:-1], self.list_interface[1:], self.layer_element_counts):
            if not nz:
                continue
            lower_z = np.interp(x_samples, lower[:, 0], lower[:, 1])
            upper_z = np.interp(x_samples, upper[:, 0], upper[:, 1])
            thickness = np.min(upper_z - lower_z)
            vertical_sizes.append(thickness / nz)
        # candidates = [size for size in [horizontal_size, *vertical_sizes] if np.isfinite(size) and size > 0]
        return max(max(vertical_sizes),horizontal_size)

    def _init_simulation_properties(self):
        materials = self._read_materials()
        velocities = [velocity for material in materials for velocity in (material['vp'], material['vs']) if velocity > 0]
        shear_velocities = [material['vs'] for material in materials if material['vs'] > 0]

        self.simulation_dt = float(self.params.get('DT', np.nan))
        self.simulation_nstep = int(self.params.get('NSTEP', 0) or 0)
        self.simulation_nproc = int(self.params.get('NPROC', 0) or 0)
        self.simulation_maxvelocity = max(velocities) if velocities else np.nan
        self.simulation_min_s_velocity = min(shear_velocities) if shear_velocities else np.nan
        self.simulation_min_element_size = self._compute_min_element_size()
        self.min_grid_size = float(self.log['Max grid size'])
        self.max_grid_size = float(self.log['Min grid size'])
        self.simulation_frequency_validity = float(self.log['Maximum frequency resolved'].replace('Hz',''))
        self.CFL = float(self.log['Max CFL stability condition of the time scheme based on P wave velocity (must be below about 0.50 or so)'])
        self.simulation_duration = self.simulation_dt * self.simulation_nstep if self.simulation_nstep else np.nan
        self.max_suggested_dt = float(self.log['Maximum suggested time step'])
        if self.simulation_dt > self.max_suggested_dt: Warning('Simulation dt is bigger than suggested one seeing the simulation properties.')
        self.max_suggested_source_freq = float(self.log['Maximum suggested (Ricker) source frequency'])

    def _make_aftan(self,ind,**kwargs):
        tr = self[ind]
        tr.data = tr.data.astype(np.float32)
        channel = str(getattr(tr.stats, "channel", "")).upper()
        if (channel == 'CXZ') or channel.endswith('Z'): piover4=2
        else : piover4=0

        tr.aftan(
            pmf = True,
            piover4 = piover4,
            **kwargs)
        
        return tr.ftanparam
        

    # EXTERNAL USE ROUTINES

    def compute_ellipt_alternative(self,ind_trX,ind_trZ,t_start,t_end):
        tr_Z = self[ind_trZ]
        tr_H = self[ind_trX]
        f_lp = 20
        f_hp = .01
        raw_Z = tr_Z.copy().filter(type='bandpass',freqmin=f_hp,freqmax=f_lp,zerophase=True)
        raw_H = tr_H.copy().filter(type='bandpass',freqmin=f_hp,freqmax=f_lp,zerophase=True)
        pmf_Z = raw_Z.get_pmf_waveform().filter(type='bandpass',freqmin=f_hp,freqmax=f_lp,zerophase=True).slice(starttime=tr_Z.stats.starttime+t_start,endtime=tr_Z.stats.starttime+t_end)
        pmf_H = raw_H.get_pmf_waveform().filter(type='bandpass',freqmin=f_hp,freqmax=f_lp,zerophase=True).slice(starttime=tr_Z.stats.starttime+t_start,endtime=tr_Z.stats.starttime+t_end)
        # Keep slicing after the phase-matched waveform extraction; slicing
        # first changes the phase reference used by get_pmf_waveform().
        raw_Z = raw_Z.slice(starttime=tr_Z.stats.starttime+t_start,endtime=tr_Z.stats.starttime+t_end)
        raw_H = raw_H.slice(starttime=tr_Z.stats.starttime+t_start,endtime=tr_Z.stats.starttime+t_end)
        t_raw = raw_Z.times()
        t_pmf = pmf_Z.times()

        H_hat = hilbert(pmf_H.data)
        Z_hat = hilbert(pmf_Z.data)
        HoverV_hilb = H_hat/Z_hat
        # As in https://doi.org/10.1002/2015JB012459 (Li, G., et al. (2016))

        H_tilde = np.fft.fftshift(np.fft.fft(pmf_H.data))
        Z_tilde = np.fft.fftshift(np.fft.fft(pmf_Z.data))
        f = np.fft.fftshift(np.fft.fftfreq(len(H_tilde),1/pmf_H.stats.sampling_rate))
        HoverV_fft = H_tilde/Z_tilde
        
        return t_raw, raw_H, raw_Z, t_pmf, pmf_H, pmf_Z, H_hat, Z_hat, HoverV_hilb, f, H_tilde, Z_tilde, HoverV_fft

    def compute_SW_attrs(self,ind_trX,ind_trZ,ds=None,predV=None,vmin=2,vmax=3,tmin=.05,tmax=1.5,**kwargs):
        """Run AFTAN on one horizontal/vertical trace pair.

        ``predV`` can provide a phase-velocity guide curve, either directly or
        through ``ds.c_ray`` from a 1-D prediction. This helps AFTAN select the
        fundamental branch. For real data without a known model, leave ``ds``
        and ``predV`` unset and constrain the measurement with ``vmin``,
        ``vmax``, ``tmin`` and ``tmax`` instead. The
        ``vmin``/``vmax`` and ``tmin``/``tmax`` bounds should bracket the
        expected arrival window; too wide a window can lock onto noise, while
        too narrow a window can clip the real dispersive packet.

        The returned ``ell`` is the horizontal/vertical amplitude ratio on the
        horizontal period axis. X and Z AFTAN picks do not always land on
        exactly the same periods, so the vertical amplitude is interpolated in a
        duplicate-safe way before division.
        """
        if predV is None and ds is not None:
            predV = np.vstack((ds.c_ray.periods.values,ds.c_ray.isel(x=ind_trX//2).values)).T
            predV = predV[~np.isnan(predV[:,1]),:]
        aftan_kwargs = dict(vmin=vmin, vmax=vmax, tmin=tmin, tmax=tmax, **kwargs)
        if predV is not None:
            predV = np.asarray(predV, dtype=float)
            if predV.size:
                aftan_kwargs["predV"] = predV

        fpX = self._make_aftan(ind_trX,**aftan_kwargs)
        fpZ = self._make_aftan(ind_trZ,**aftan_kwargs)
      
        perX = fpX.arr2_2[1, :fpX.nfout2_2]
        cX = fpX.arr2_2[3, :fpX.nfout2_2]
        UX = fpX.arr2_2[2, :fpX.nfout2_2]
        AX = fpX.arr2_2[7, :fpX.nfout2_2]

        perZ = fpZ.arr2_2[1, :fpZ.nfout2_2]
        cZ = fpZ.arr2_2[3, :fpZ.nfout2_2]
        UZ = fpZ.arr2_2[2, :fpZ.nfout2_2]
        AZ = fpZ.arr2_2[7, :fpZ.nfout2_2]

        e = self._amplitude_ratio_on_periods(perX, AX, perZ, AZ)
        # _,interX,interZ = np.intersect1d(AX,AZ,return_indices=True)
        
        return {"perX":perX,"cX":cX,"UX":UX,"AX":AX,"perZ":perZ,"cZ":cZ,"UZ":UZ,"AZ":AZ,"ell":e}

    @staticmethod
    def _interp_to_periods(values, source_periods, target_periods):
        source_periods, values = stream_synth._unique_period_values(source_periods, values)
        out = np.full_like(target_periods, np.nan, dtype=float)
        if source_periods.size == 1:
            out[np.isclose(target_periods, source_periods[0], rtol=1e-8, atol=1e-12)] = values[0]
        elif source_periods.size > 1:
            out = np.interp(target_periods, source_periods, values, left=np.nan, right=np.nan)
        return out

    def _default_xz_pairs(self):
        by_station = {}
        for i, trace in enumerate(self):
            key = (getattr(trace.stats, "network", ""), getattr(trace.stats, "station", ""))
            by_station.setdefault(key, []).append((i, str(getattr(trace.stats, "channel", "")).upper()))

        pairs = []
        for traces in by_station.values():
            z_candidates = [i for i, channel in traces if channel.endswith("Z")]
            h_candidates = [i for i, channel in traces if not channel.endswith("Z")]
            if z_candidates and h_candidates:
                pairs.append((h_candidates[0], z_candidates[0]))

        if pairs:
            return pairs
        if len(self) % 2 != 0:
            raise ValueError("Could not infer X/Z pairs from channels and stream length is odd.")
        return [(i, i + 1) for i in range(0, len(self), 2)]

    def compute_observed_attrs(self, pairs=None, ref_pair=0, n_periods=50, **kwargs):
        """Measure observed attributes without requiring SPECFEM or DISBA.

        This is the real-data path. It runs AFTAN on X/Z pairs and returns an
        xarray dataset containing apparent phase/group velocities, horizontal
        and vertical amplitudes, relative amplification against ``ref_pair``,
        and ellipticity. No local velocity inversion is attempted because no
        structural reference model is available.
        """
        pairs = self._default_xz_pairs() if pairs is None else list(pairs)
        attrs_list = [self.compute_SW_attrs(ind_x, ind_z, ds=None, **kwargs) for ind_x, ind_z in pairs]
        finite_periods = [
            np.asarray(attrs["perX"], dtype=float)[np.isfinite(attrs["perX"])]
            for attrs in attrs_list
            if np.any(np.isfinite(attrs["perX"]))
        ]
        if not finite_periods:
            raise ValueError("No finite AFTAN periods were measured.")

        finite_periods = np.concatenate(finite_periods)
        periods = np.linspace(np.nanmin(finite_periods), np.nanmax(finite_periods), n_periods)
        nx = len(pairs)
        cphvel_app = np.full((nx, n_periods), np.nan)
        grpvel_app = np.full((nx, n_periods), np.nan)
        ampltX = np.full((nx, n_periods), np.nan)
        ampltZ = np.full((nx, n_periods), np.nan)
        ellipt = np.full((nx, n_periods), np.nan)
        distances = np.array([self._trace_distance_m(self[ind_x]) for ind_x, _ in pairs], dtype=float)

        for i, attrs in enumerate(attrs_list):
            cphvel_app[i, :] = self._interp_to_periods(attrs["cX"], attrs["perX"], periods)
            grpvel_app[i, :] = self._interp_to_periods(attrs["UX"], attrs["perX"], periods)
            ampltX[i, :] = self._interp_to_periods(attrs["AX"], attrs["perX"], periods)
            ampltZ[i, :] = self._interp_to_periods(attrs["AZ"], attrs["perZ"], periods)
            ellipt[i, :] = self._interp_to_periods(attrs["ell"], attrs["perX"], periods)

        refAX = ampltX[ref_pair, :]
        refAZ = ampltZ[ref_pair, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            ampliX = ampltX / refAX
            ampliZ = ampltZ / refAZ

        ds = xr.Dataset(
            {
                "c_ray_app": xr.DataArray(cphvel_app, {"x": distances, "periods": periods}, ("x", "periods")),
                "U_ray_app": xr.DataArray(grpvel_app, {"x": distances, "periods": periods}, ("x", "periods")),
                "S_ray_horz": xr.DataArray(ampltX, {"x": distances, "periods": periods}, ("x", "periods")),
                "S_ray_vert": xr.DataArray(ampltZ, {"x": distances, "periods": periods}, ("x", "periods")),
                "ampl_ray_h": xr.DataArray(ampliX, {"x": distances, "periods": periods}, ("x", "periods")),
                "ampl_ray_v": xr.DataArray(ampliZ, {"x": distances, "periods": periods}, ("x", "periods")),
                "ellip_ray": xr.DataArray(ellipt, {"x": distances, "periods": periods}, ("x", "periods")),
            },
            attrs={
                "mode": "observed_only",
                "ref_pair": ref_pair,
                "xsource": self.xsource,
                "note": "Apparent velocities only; no DISBA prediction or local velocity inversion was applied.",
            },
        )
        self.xr_observed = ds
        return ds

    @staticmethod
    def _unique_period_values(periods, values):
        """Sort period samples and collapse duplicate periods by averaging.

        AFTAN can emit repeated period picks near poorly constrained bands.
        Interpolators such as ``CubicSpline`` require a strictly increasing
        coordinate, so this helper makes the period axis safe before any
        resampling.
        """
        periods = np.asarray(periods, dtype=float)
        values = np.asarray(values, dtype=float)
        mask = np.isfinite(periods) & np.isfinite(values)
        periods = periods[mask]
        values = values[mask]

        if periods.size == 0:
            return periods, values

        order = np.argsort(periods)
        periods = periods[order]
        values = values[order]
        unique_periods, inverse = np.unique(periods, return_inverse=True)
        unique_values = np.empty_like(unique_periods, dtype=float)
        for i in range(unique_periods.size):
            unique_values[i] = np.nanmean(values[inverse == i])

        return unique_periods, unique_values

    @staticmethod
    def _amplitude_ratio_on_periods(perX, AX, perZ, AZ):
        """Compute ``AX / AZ`` after aligning vertical amplitudes to ``perX``."""
        perX = np.asarray(perX, dtype=float)
        AX = np.asarray(AX, dtype=float)
        perZ = np.asarray(perZ, dtype=float)
        AZ = np.asarray(AZ, dtype=float)

        if AX.shape == AZ.shape and perX.shape == perZ.shape and np.allclose(perX, perZ, equal_nan=True):
            with np.errstate(divide="ignore", invalid="ignore"):
                return AX / AZ

        perZ_unique, AZ_unique = stream_synth._unique_period_values(perZ, AZ)
        AZ_on_X = np.full_like(perX, np.nan, dtype=float)
        if perZ_unique.size == 1:
            AZ_on_X[:] = AZ_unique[0]
        elif perZ_unique.size > 1:
            AZ_on_X = np.interp(perX, perZ_unique, AZ_unique, left=np.nan, right=np.nan)

        with np.errstate(divide="ignore", invalid="ignore"):
            return AX / AZ_on_X
    
    @staticmethod
    def water_level(x,epsilon=.01):
        level = x < epsilon * np.max(x)
        x[level] = epsilon * np.max(x)
        return x

    def select(self, network=None, station=None, location=None, channel=None,
               sampling_rate=None, npts=None, component=None, id=None,
               inventory=None):
        """
        Copied from obspy, see obspy.core.Stream , or https://docs.obspy.org/_modules/obspy/core/stream.html#Stream.select for full doc

        Added few lines to keep relevant information about simulation in the copy.
        """
        if inventory is None:
            traces = self.traces
        else:
            trace_ids = []
            start_dates = []
            end_dates = []
            for net in inventory.networks:
                for sta in net.stations:
                    for chan in sta.channels:
                        _id = '.'.join((net.code, sta.code,
                                        chan.location_code, chan.code))
                        trace_ids.append(_id)
                        start_dates.append(chan.start_date)
                        end_dates.append(chan.end_date)
            traces = []
            for trace in self:
                idx = 0
                while True:
                    try:
                        idx = trace_ids.index(trace.id, idx)
                        start_date = start_dates[idx]
                        end_date = end_dates[idx]
                        idx += 1
                        if start_date is not None and\
                                trace.stats.starttime < start_date:
                            continue
                        if end_date is not None and\
                                trace.stats.endtime > end_date:
                            continue
                        traces.append(trace)
                    except ValueError:
                        break
        traces_after_inventory_filter = traces

        # make given component letter uppercase (if e.g. "z" is given)
        if component is not None and channel is not None:
            component = component.upper()
            channel = channel.upper()
            if (channel[-1:] not in "?*" and component not in "?*" and
                    component != channel[-1:]):
                msg = "Selection criteria for channel and component are " + \
                      "mutually exclusive!"
                raise ValueError(msg)

        # For st.select(id=) without wildcards, use a quicker comparison mode:
        quick_check = False
        quick_check_possible = (id is not None
                                and sampling_rate is None and npts is None
                                and network is None and station is None
                                and location is None and channel is None
                                and component is None)
        if quick_check_possible:
            no_wildcards = not any(['?' in id or '*' in id or '[' in id])
            if no_wildcards:
                quick_check = True
                [net, sta, loc, chan] = id.upper().split('.')

        traces = []
        for trace in traces_after_inventory_filter:
            if quick_check:
                if (trace.stats.network.upper() == net
                        and trace.stats.station.upper() == sta
                        and trace.stats.location.upper() == loc
                        and trace.stats.channel.upper() == chan):
                    traces.append(trace)
                continue
            # skip trace if any given criterion is not matched
            if id and not fnmatch.fnmatch(trace.id.upper(), id.upper()):
                continue
            if network is not None:
                if not fnmatch.fnmatch(trace.stats.network.upper(),
                                       network.upper()):
                    continue
            if station is not None:
                if not fnmatch.fnmatch(trace.stats.station.upper(),
                                       station.upper()):
                    continue
            if location is not None:
                if not fnmatch.fnmatch(trace.stats.location.upper(),
                                       location.upper()):
                    continue
            if channel is not None:
                if not fnmatch.fnmatch(trace.stats.channel.upper(),
                                       channel.upper()):
                    continue
            if sampling_rate is not None:
                if float(sampling_rate) != trace.stats.sampling_rate:
                    continue
            if npts is not None and int(npts) != trace.stats.npts:
                continue
            if component is not None:
                if not fnmatch.fnmatch(trace.stats.component.upper(),
                                       component.upper()):
                    continue
            traces.append(trace)
        return self.__class__(
            traces=traces,
            run_name=self.RUN_NAME,
            component=self.component or "*",
            base_dir=None,
            station_positions=self.pos_sta.copy(),
            xsource=self.xsource,
            zsource=self.zsource,
            source_f0=self.source_f0,
        )


    # PLOT ROUTINES

    def plot_section_raw(self, scale=1, show_plot=True, save=True, ref_ind=None,ylim=None,xlim=None):
        fig = plt.figure(figsize=(14, 6))
        axs = []
        axs.append(fig.add_subplot(1, 2, 1))
        axs[-1].plot(self.source_t, self.source_z*scale, 'C1--', lw=.5, alpha=.5)
        for i in range(len(self)):
            irev = len(self) - i - 1
            axs[-1].plot(self[i].times(), self[i].data*scale + self[i].stats.distance/1000, color='k', lw=.5)
        if ref_ind is not None:
            axs[-1].plot(self[ref_ind].times(), self[ref_ind].data*scale + self[ref_ind].stats.distance/1000, color='r')
        axs[-1].set_xlabel('Time (s)')
        axs[-1].set_ylabel('Offset (km)')
        if isinstance(ylim, tuple):
            plt.ylim(*ylim)
        if isinstance(xlim, tuple):
            plt.xlim(*xlim)
        axs.append(fig.add_subplot(1, 2, 2))
        f, pxx = periodogram(self.source_z, self.fs_source)
        axs[-1].loglog(f, pxx)
        axs[-1].set_xlabel('Frequency (Hz)')
        axs[-1].set_ylabel('PSD')

        if save:
            fig.savefig(f"{self.base_dir}/tmp_traces.jpg")
        if show_plot:
            plt.show()
        else:
            return fig, axs

    def plot_section_propagation(self, scale=1, normalise='stream', show_plot=True, save=True,ref_ind=None,indimg=0,xlim=None,ylim=None):
        fig, axs = plt.subplots(nrows=2, ncols=1, sharex=True, figsize=(12, 8))
        ax = axs[0]
        ax.scatter(self.xsource * 1E-3, 0, marker='*', c='r')
        maxAmpl = np.max([np.max(tr.data) for tr in self])
        traces = [tr.copy() for tr in self]
        if normalise=='stream':
            coef = 1/np.max(maxAmpl)
        elif normalise=='trace':
            coef = 1
            for i in range(len(traces)):  traces[i].data /= np.max(traces[i].data)
        else: raise ValueError(f"normalise should be 'stream', 'trace'. Unrecognised normalise mode: {normalise}.")
        coef *= scale
        for trace in traces:
            receiver_name = trace.stats.station
            sta = self.pos_sta.loc[self.pos_sta.name == receiver_name]
            if sta.empty:
                continue
            ax.plot(trace.data * coef + sta.x.iloc[0] * 1E-3, trace.times(), color='k', lw=.5)
        
        if ref_ind is not None:
            receiver_name = traces[ref_ind].stats.station
            sta = self.pos_sta.loc[self.pos_sta.name == receiver_name]
            ax.plot(traces[ref_ind].data * coef + sta.x.iloc[0] * 1E-3, traces[ref_ind].times(), color='r', lw=.5)
            
        ax.invert_yaxis()
        ax.set_xlabel('X [km]')
        ax.set_ylabel('Time [s]')
        valid_hz = self.simulation_frequency_validity
        title_suffix = f"{valid_hz:.2f} Hz" if np.isfinite(valid_hz) else 'unknown frequency'
        ax.set_title(f'Raw synthetic data\nSimulation valid up to: {title_suffix}')
        if ylim:
            ax.set_ylim(*ylim)

        ax = axs[1]
        if self.imgs_path:
            img = np.asarray(PImage.open(self.imgs_path[indimg]))
            ax.imshow(img, extent=(self.xmin / 1000, self.xmax / 1000, 0, self.height*1.05 / 1000), aspect='auto')
            ax.set_ylim(self.height / 1000 - 5, self.height / 1000)
        ax.set_ylabel('Z [km]')
        if xlim:
            ax.set_xlim(*xlim)
        if save:
            fig.savefig(f"{self.base_dir}/tmp_traces_vert.jpg")
        if show_plot:
            plt.show()
        else:
            return fig, axs
        
    def plot_section_multiple_frqband(self,freq_min=1,freq_max=15,delta_freq=5,channel=None,**kwargs):
        tmp = obs.Stream()
        if self.component and not channel:
            channel = self.component
        elif not channel:
            channel = 'FXZ'
        freqs = np.arange(freq_max,freq_min,-delta_freq)
        for fmax,fmin in zip(freqs[:-1],freqs[1:]):
            ttmp = self.copy().select(channel=channel).filter(type='bandpass',freqmin=fmin,freqmax=fmax)
            for t in ttmp:
                t.stats.network = f'fmin: {fmin:.3f}- fmax: {fmax:.3f}'
            tmp += ttmp
        tmp.plot(type='section',color='network',**kwargs)
        plt.show()

    def plot_comp_w_pyprop(self,st_pp,ds_pp,ds_sp,**kwargs):
        fig,axs = plt.subplots(nrows=1,ncols=2,figsize=(12,6))
        
        ax = axs[0]
        # Traces for specfem and pyprop8
        

        ax = axs[1]
        # Attributes for specfem and pyprop8
        
    def plot_comp_w_pyprop(self,st_ref,ds,sect,N_wf=10,tmin=0,tmax=20,freqmin=2,freqmax=10,indimg=5,ref_ind=10,scale=1,
                           xmin=-45,xmax=-20,zmin=25,zmax=31, z_annot=(27,30),x_annot=-34,
                           save=True, show_plot=True, **kwargs):
        
        fig,axs = plt.subplots(nrows=1,ncols=2,figsize=(12,6))
        ax = axs[0]
        
        ax.scatter(self.xsource * 1E-3, 0, marker='*', c='r')
        traces = [tr.copy().filter(type='bandpass',freqmin=freqmin,freqmax=freqmax) for tr in self]
        for i in range(len(traces)):  traces[i].data /= np.max(traces[i].data)
        for trace in traces:
            receiver_name = trace.stats.station
            sta = self.pos_sta.loc[self.pos_sta.name == receiver_name]
            if sta.empty:
                continue
            ax.plot(trace.data * scale + sta.x.iloc[0] * 1E-3, trace.times(), color='k', lw=.25)
        
        if ref_ind is not None:
            receiver_name = traces[ref_ind].stats.station
            sta = self.pos_sta.loc[self.pos_sta.name == receiver_name]
            ax.plot(traces[ref_ind].data * scale + sta.x.iloc[0] * 1E-3, traces[ref_ind].times(), color='r', lw=.5)
            
        ax.invert_yaxis()
        ax.set_xlabel('X [km]')
        ax.set_ylabel('Time [s]')
        # valid_hz = self.simulation_frequency_validity
        # title_suffix = f"{valid_hz:.2f} Hz" if np.isfinite(valid_hz) else 'unknown frequency'
        # ax.set_title(f'Raw synthetic data\nSimulation valid up to: {title_suffix}')

        for i in range(N_wf):
            tr = self[i].copy().resample(st_ref[0].stats.sampling_rate).slice(starttime=self[i].stats.starttime+tmin,endtime=self[i].stats.starttime+tmax).filter(type='bandpass',freqmin=freqmin,freqmax=freqmax)
            name = tr.stats.station
            tr_pp = st_ref.select(station=name)[0].slice(starttime=self[i].stats.starttime+tmin,endtime=self[i].stats.starttime+tmax).copy().filter(type='bandpass',freqmin=freqmin,freqmax=freqmax)
            data_ref = tr_pp.data / np.max(np.abs((tr_pp.data)))
            data = tr.data/np.max(np.abs((tr.data)))
            cc = obscc.correlate(tr,tr_pp,shift=round(2*tr.stats.sampling_rate))
            shift, value = obscc.xcorr_max(cc)
            ax.plot(data_ref+tr_pp.stats.distance+self.xsource/1000,tr_pp.times()-shift,'k--',lw=.25)
            # rms = np.sqrt(((data - data_ref) ** 2).mean())
            # cor = np.sum(data_ref*data )
            # norm = np.sqrt(np.sum(data_ref**2) + np.sum(data **2))
            # corr = np.corrcoef(data_ref,data)[0,1]
            ax.annotate(f'{value:.02f}',(tr_pp.stats.distance+self.xsource/1000,1),fontsize=7)
        ax.set_ylim(tmin,tmax)

        tr = self[ref_ind].copy()
        
        ax = axs[1]
        tr = self[ref_ind].copy()#.filter(type='bandpass',freqmin=freqmin,freqmax=freqmax)
        tr.data = tr.data.astype(np.float32)

        if 'Z' in tr.stats.channel: piover4=2
        else : piover4=0

        tr.aftan(
            pmf = True,
            piover4 = piover4,
            vmin=2,vmax=3,tmin=.05,tmax=1.5,
            predV= np.vstack((ds.c_ray.periods.values,ds.c_ray.isel(x=0).values)).T,
            **kwargs)
        
        tr_r = st_ref[ref_ind].copy()#.filter(type='bandpass',freqmin=freqmin,freqmax=freqmax)
        tr_r = aftan.aftantrace(data=tr_r.data, header=tr_r.stats)
        
        tr_r.data = tr_r.data.astype(np.float32)
        if 'Z' in tr_r.stats.channel: piover4=2
        else : piover4=0
        tr_r.aftan(
            pmf = True,
            piover4 = piover4,
            vmin=2,vmax=3,tmin=.05,tmax=1.5,
            predV= np.vstack((ds.c_ray.periods.values,ds.c_ray.isel(x=0).values)).T,
            **kwargs) #3
     
        fp = tr.ftanparam
        fp_r = tr_r.ftanparam

        ax.plot(
            fp.arr2_2[1, :fp.nfout2_2],fp.arr2_2[2, :fp.nfout2_2],
            '+b', ms=6,mew=1.5,label='U specfem',)
        ax.plot(
            fp.arr2_2[1, :fp.nfout2_2],fp.arr2_2[3, :fp.nfout2_2],
            '+r', ms=6,mew=1.5,label='c specfem',)
        ax.scatter(
            fp_r.arr2_2[1, :fp_r.nfout2_2],fp_r.arr2_2[2, :fp_r.nfout2_2],
            ec='b', s=6,label='U pyprop',marker='o',fc='none')
        ax.scatter(
            fp_r.arr2_2[1, :fp_r.nfout2_2],fp_r.arr2_2[3, :fp_r.nfout2_2],
            ec='r', s=6,label='c pyprop',marker='o',fc='none')

        ax.plot(ds.U_ray.periods,ds.U_ray.isel(x=0).values,'b-')
        ax.plot(ds.c_ray.periods,ds.c_ray.isel(x=0).values,'r-')


        ax.legend(loc=7)
        ax.set_ylim(1,3)
        ax.set_xlim(0,0.8)
        ax.set_xlabel('Period (s)')
        ax.set_ylabel('Velocity (km/s)')

        ax = ax.twinx()

        f, pxx = periodogram(self.source_z, self.fs_source)
        source_time_func = CubicSpline(2*np.pi*f, pxx)

        ax.plot(
            fp.arr2_2[1, :fp.nfout2_2],fp.arr2_2[4, :fp.nfout2_2],
            '^g', ms=6,mew=1.5,label='Amplitude',)
        ax.scatter(
            fp_r.arr2_2[1, :fp.nfout2_2],fp.arr2_2[4, :fp.nfout2_2],
            marker='^',ec='g',fc='none', s=25,label='Amplitude pyprop',)
        source_db = 10*np.log10(source_time_func(2*np.pi*ds.c_ray.periods))

        ax.set_ylabel('Amplitude (dB)',color='g')


        if save:
            fig.savefig(f"{self.base_dir}/comp_pyprop_specfem.jpg")
        if show_plot:
            plt.show()
        else:
            return fig, axs
        
    def plot_attrs(self,indX,indZ,ds):
        ind_xr = np.searchsorted(ds.x.values,self[indX].stats.distance + self.xsource)
        fig, ax = plt.subplots(figsize=(8,4))
        fig.subplots_adjust(right=0.75)

        attrs = self.compute_SW_attrs(indX,indZ,ds)
        # {"perX":perX,"cX":cX,"UX":UX,"AX":AX,"perZ":perZ,"cZ":cZ,"UZ":UZ,"AZ":AZ,"ell":e}

        ax.plot(
            attrs['perX'],attrs['UX'],
            'xb', ms=6,mew=1.5,label='U',)
        ax.plot(
            attrs['perX'],attrs['cX'],
            '+r', ms=6,mew=1.5,label='c',)
        if indX < 0: indX = len(self) - indX
        # ax.plot(ds.U_ray.periods,ds.U_ray.isel(x=ind_xr).values,'b-')
        # ax.plot(ds.c_ray.periods,ds.c_ray.isel(x=ind_xr).values,'r-')

        ax.legend()
        ax.set_ylim(1,3)
        ax.set_xlim(0,1.5)
        ax.set_xlabel('Period (s)')
        ax.set_ylabel('Velocity (km/s)')

        ax_ampl = ax.twinx()
        ax_ampl.plot(
            attrs['perX'],10*np.log10(attrs['AX']),
            '^g', ms=6,mew=1.5,label='Amplitude',)
        source_db = 10*np.log10(self.source_func_spectrum(2*np.pi*1/ds.c_ray.periods))
        site_effect = 10*np.log10(ds.S_ray_horz.isel(x=ind_xr).values)
        # ax_ampl.plot(ds.c_ray.periods,(source_db+site_effect),'g-',label='Site + Source')
        ax_ampl.plot(ds.c_ray.periods,(site_effect),'g:',label='Site effect')
        ax_ampl.set_ylabel('Amplitude (dB)',color='g')
        ax_ampl.legend()
        # ax_ampl.set_ylim(-5,140)
        ax_ampl.set_xlim(0,2)

        ax_ell = ax.twinx()
        ax_ell.spines["right"].set_position(("axes", 1.2))
        ax_ell.set_frame_on(True)
        ax_ell.patch.set_visible(False)
        for sp in ax_ell.spines.values():
            sp.set_visible(False)
        ax_ell.spines["right"].set_visible(True)

        ax_ell.plot(ds.ellip_ray.periods,ds.ellip_ray.isel(x=ind_xr).values,'C1-')
        plt.plot(attrs['perX'],attrs['ell'],
            '.C1', ms=6,mew=1.5,label='Ellipticity',)
        # ax_ell.scatter(1/f,np.abs(HoverV_fft),marker='.')
        ax_ell.set_ylim(0,2)
        ax_ell.set_ylabel('ellipticity',color='C1')
        ax_ell.yaxis.label.set_color('C1')
        ax_ell.tick_params(axis='y', colors='C1')
        return fig,(ax,ax_ampl,ax_ell)

    def plot_c_branches(self,ind,kmin,kmax,kstep):
        tr = self[ind]
        tr.ftanparam.preflag  = False # remove the flag
        tr.aftan(
            pmf = False,
            piover4 = 2, # written for Z component
            vmin = 2.15,
            vmax= 3,
            tmin = .05,
            tmax= 1.4,
            tresh= 50.0,
            ffact= 1,
            fmatch=5.0,
            nfin=50,
            npoints=10,
        )
        pha = tr.ftanparam.arr2_1[3, :tr.ftanparam.nfout2_1]
        U = tr.ftanparam.arr2_1[2, :tr.ftanparam.nfout2_1]
        omega = 2*np.pi/tr.ftanparam.arr2_1[1, :tr.ftanparam.nfout2_1]
        dist = tr.stats.distance/1000
        Tg = dist/U
        fig = plt.figure()
        for k in range(kmin,kmax,kstep):
            denom = Tg - (pha + 2.0 * np.pi * k) / omega
            c = dist/denom
            plt.scatter(2*np.pi/omega,c,marker='.')
        plt.ylim(1.5, 4)
        plt.ylabel('C (km/s)')
        plt.xlabel('Periods (s)')
        # plt.show()

    def plot_ellipt(self,indX,indZ,ds,t_start,t_end):

        t_raw, raw_H, raw_Z, t_pmf, pmf_H, pmf_Z, H_hat, Z_hat, HoverV_hilb, f, H_tilde, Z_tilde, HoverV_fft = self.compute_ellipt_alternative(indX,indZ,t_start=t_start,t_end=t_end)
        attrs = self.compute_SW_attrs(indX,indZ,ds)
        # {"perX":perX,"cX":cX,"UX":UX,"AX":AX,"perZ":perZ,"cZ":cZ,"UZ":UZ,"AZ":AZ,"ell":e}
        fig = plt.figure(figsize=(12,10))
        fig.add_subplot(4,2,1)
        plt.plot(t_raw,raw_Z.data,'b-',lw='.25',label='Z')
        plt.plot(t_pmf,pmf_Z.data,'k',lw='.25',label='Z')
        plt.xlabel("time (s)")
        plt.ylabel("Displacement (??)")

        fig.add_subplot(4,2,2)
        plt.plot(t_raw,raw_H.data,'b-',lw='.25',label='R')
        plt.plot(t_pmf,pmf_H.data,'r',lw='.25',label='R')
        plt.xlabel("time (s)")
        plt.ylabel("Displacement (??)")

        fig.add_subplot(4,1,2)
        plt.plot(t_pmf,pmf_Z.data,'k',lw='.25',label='Z')
        plt.plot(t_pmf,pmf_H.data,'r',lw='.25',label='R')
        plt.legend()
        plt.xlabel("time (s)")
        plt.ylabel("Displacement (??)")

        fig.add_subplot(4,4,9)
        plt.plot(pmf_H.data,pmf_Z.data)
        plt.xlabel("R")
        plt.ylabel("Z")
        window_lim = max(max(pmf_H.data),max(pmf_Z.data))*1.1
        plt.ylim(-window_lim,window_lim)
        plt.xlim(-window_lim,window_lim)
        plt.gca().set_aspect('equal', adjustable='box')

        fig.add_subplot(4,4,(10,12))

        source = self.source_func_spectrum(2*np.pi*1/ds.c_ray.periods)
        site_effect = ds.S_ray_horz.isel(x=indX//2).values
        geometric_diffusion = 1/2/np.pi/pmf_H.stats.distance
        plt.loglog(1/ds.c_ray.periods,(source*site_effect),'g-')
        plt.loglog(f,np.abs(Z_tilde),'C0')
        plt.loglog(f,np.abs(H_tilde),'C2')
        plt.loglog(f,np.abs(HoverV_fft),'C1')
        plt.plot(1/attrs["perZ"],attrs["AZ"],'^C0', ms=2,mew=1.5,label='Amplitude',)
        plt.plot(1/attrs["perX"],attrs["AX"],'^C2', ms=2,mew=1.5,label='Amplitude',)
        # plt.xlim(f_hp,f_lp)


        fig.add_subplot(4,1,4)
        plt.hist(np.abs(HoverV_hilb),bins=100,range=(0,1),density=True,label='Hilbert')
        plt.xlabel('H/V')
        plt.ylabel('Count')
        # Make the already existing plot to show the different methods to measure ellipticity
        pass

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Create stream from specfem2d simulation.")
    parser.add_argument("run name", type=str, help="Specfem2d run name, should be at the correct path")
    parser.add_argument("outfile", type=str, help="Path to save the stream to")
    # optional
    # parser.add_argument("--threshold",default=10.0, type=float, help="Collect detections with detection score above this threshold, e.g. 10")

    args = parser.parse_args()
    st = stream_synth(run_name=args.run_name)
    st.write(args.outfile)
