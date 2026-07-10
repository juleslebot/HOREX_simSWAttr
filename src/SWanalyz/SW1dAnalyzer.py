"""Surface-wave prediction and observation tools for SPECFEM2D sections.

The code in this module links three approximations used throughout the
notebooks:

* SPECFEM material files are sampled into vertical 1-D columns.
* each column is treated as laterally homogeneous for DISBA-style modal
  quantities;
* measured apparent velocities are converted back to local velocities with a
  damped straight-ray slowness inversion.

Those assumptions are deliberately simple. They work well for the half-space
tests and give a useful first-order diagnostic for smooth structures, but they
should be revisited when strong 2-D scattering, poor AFTAN picks, or low source
energy dominate the measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import glob
import tqdm
import os
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize

import warnings
import hashlib

import numpy as np
import pandas as pd
import xarray as xr
from scipy.sparse import lil_matrix,eye

from scipy.interpolate import CubicSpline
from disba_modified import EigenFunction, Ellipticity, GroupDispersion, PhaseDispersion, EllipticitySensitivity, GroupSensitivity, PhaseSensitivity, AmplitudeSensitivity
from SWanalyz.config import expand_path, get_path, run_directory

try:
    from disba_modified._exception import DispersionError
except Exception:  # pragma: no cover
    class DispersionError(Exception):
        pass

@dataclass(frozen=True)
class LayeredModel:
    """1-D layered model ready for DISBA."""

    thickness_km: np.ndarray
    vp_kms: np.ndarray
    vs_kms: np.ndarray
    rho_gcc: np.ndarray


@dataclass(frozen=True)
class ModalResult:
    """Modal quantities for one wave type and one 1-D model."""

    periods: np.ndarray
    phase_velocity: np.ndarray
    group_velocity: np.ndarray
    integral: np.ndarray
    surface_horizontal: Optional[np.ndarray] = None
    surface_vertical: Optional[np.ndarray] = None
    surface_transverse: Optional[np.ndarray] = None
    ellipticity: Optional[np.ndarray] = None


@dataclass(frozen=True)
class ColumnTransferResult:
    """Semi-analytical outputs for one column."""

    periods: np.ndarray
    rayleigh: ModalResult
    love: ModalResult
    transfer_rayleigh_vertical: np.ndarray
    transfer_rayleigh_horizontal: np.ndarray
    transfer_love: np.ndarray
    site_term_rayleigh_vertical: np.ndarray
    site_term_rayleigh_horizontal: np.ndarray
    site_term_love: np.ndarray


class Specfem2DSection:
    """Regularized 2-D SPECFEM section represented as depth-referenced columns."""

    def __init__(
        self,
        vp_mps: np.ndarray,
        vs_mps: np.ndarray,
        rho_kgm3: np.ndarray,
        depth_m: np.ndarray,
        surface_elevation_m: np.ndarray,
        x_m: np.ndarray,
        run_name: str,
        run_root: str | os.PathLike[str] | None = None,
        output_root: str | os.PathLike[str] | None = None,
        resampleX: bool= True,
        resampleZ: bool= False,
        dz: int=100,
    ):
        self.run_name = run_name
        self.vp_mps = np.asarray(vp_mps, float)
        self.vs_mps = np.asarray(vs_mps, float)
        self.rho_kgm3 = np.asarray(rho_kgm3, float)
        self.depth_m = np.asarray(depth_m, float)
        self.surface_elevation_m = np.asarray(surface_elevation_m, float)
        self.x_m = np.asarray(x_m, float)
        self.run_root = expand_path(run_root) if run_root is not None else get_path("run_root")
        self.output_root = expand_path(output_root) if output_root is not None else get_path("output_root")

        if self.vp_mps.shape != self.vs_mps.shape or self.vp_mps.shape != self.rho_kgm3.shape:
            raise ValueError("vp, vs and rho cubes must have the same shape")
        if self.vp_mps.ndim != 3:
            raise ValueError("section cubes must be shaped (nx, ny, nz)")
        if self.vp_mps.shape[1] != 1:
            raise ValueError("this refactor targets 2-D SPECFEM sections with ny=1")
        if self.vp_mps.shape[0] != self.x_m.size:
            raise ValueError("x grid size does not match cube shape")
        if self.vp_mps.shape[2] != self.depth_m.size:
            raise ValueError("depth grid size does not match cube shape")
        
        if resampleX:
            self._resampleX()
        if resampleZ:
                self._resample2regular(dz=dz)
        pass

    @classmethod
    def from_specfem_proc_files(
        cls,
        run_name: str,
        resampleX: bool = True,
        source_root: str | os.PathLike[str] | None = None,
        output_root: str | os.PathLike[str] | None = None,
    ) -> "Specfem2DSection":
        """
        Build a depth-referenced section from SPECFEM2D proc*_rho_vp_vs.dat files.

        Expected columns are: x, z, rho, vp, vs.
        """
        run_dir = run_directory(run_name, root=source_root)
        filepaths = glob.glob(str(run_dir / "DATA" / "proc*_rho_vp_vs.dat"))
        mesh = cls._stack_proc_files(filepaths)
        x = mesh[:, 0]
        z = mesh[:, 1]
        rho = mesh[:, 2]
        vp = mesh[:, 3]
        vs = mesh[:, 4]

        x_grid = np.unique(x)
        z_grid = np.unique(z)
        nx = x_grid.size
        nz = z_grid.size

        vp_grid = np.full((nx, nz), np.nan, float)
        vs_grid = np.full((nx, nz), np.nan, float)
        rho_grid = np.full((nx, nz), np.nan, float)
        z_grid_full = np.full((nx, nz), np.nan, float)

        x_to_i = {value: i for i, value in enumerate(x_grid)}
        z_to_k = {value: k for k, value in enumerate(z_grid)}

        for xi, zi, rhoi, vpi, vsi in zip(x, z, rho, vp, vs):
            i = x_to_i[xi]
            k = z_to_k[zi]
            vp_grid[i, k] = vpi
            vs_grid[i, k] = vsi
            rho_grid[i, k] = rhoi
            z_grid_full[i, k] = zi

        surface_elevation = np.nanmax(z_grid_full, axis=1)
        depth = surface_elevation[:, None] - z_grid[None, :]
        depth_vector = depth[0, :]

        return cls(
            vp_mps=vp_grid[:, None, :],
            vs_mps=vs_grid[:, None, :],
            rho_kgm3=rho_grid[:, None, :],
            depth_m=depth_vector,
            surface_elevation_m=surface_elevation,
            x_m=x_grid,
            run_name=run_name,
            run_root=run_dir.parent,
            output_root=output_root,
            resampleX=resampleX,
        )

    @staticmethod
    def _stack_proc_files(filepaths: Sequence[str]) -> np.ndarray:
        files = sorted(filepaths)
        if not files:
            raise ValueError("No SPECFEM2D proc files provided")
        arrays = [np.loadtxt(path) for path in files]
        return arrays[0] if len(arrays) == 1 else np.vstack(arrays)

    def build_layered_model(
        self,
        ix: int,
        iy: int = 0,
        *,
        max_depth_km: Optional[float] = None,
        vs_floor_kms: float = 0.0,
        min_layers: int = 1,
    ) -> LayeredModel:
        """Extract one column and convert it to DISBA units."""
        vp = np.asarray(self.vp_mps[ix, iy, :], float)
        vs = np.asarray(self.vs_mps[ix, iy, :], float)
        rho = np.asarray(self.rho_kgm3[ix, iy, :], float)
        depth = np.asarray(self.depth_m, float)

        mask = np.isfinite(vp) & np.isfinite(vs) & np.isfinite(rho) & np.isfinite(depth)
        if not np.any(mask):
            raise ValueError(f"Column ({ix}, {iy}) contains no finite samples")

        vp = vp[mask]
        vs = vs[mask]
        rho = rho[mask]
        depth = depth[mask]

        if max_depth_km is not None and max_depth_km > 0.0:
            keep = depth <= max_depth_km * 1000.0
            if not np.any(keep):
                raise ValueError("Column fully removed by max_depth_km truncation")
            vp = vp[keep]
            vs = vs[keep]
            rho = rho[keep]
            depth = depth[keep]

        order = np.argsort(depth)
        vp = vp[order]
        vs = vs[order]
        rho = rho[order]
        depth = depth[order]

        unique_depth = np.concatenate(([True], np.diff(depth) > 0.0))
        vp = vp[unique_depth]
        vs = vs[unique_depth]
        rho = rho[unique_depth]
        depth = depth[unique_depth]

        if depth.size < min_layers:
            raise ValueError("Column has too few layers after cleaning/truncation")

        edges = np.empty(depth.size + 1, float)
        edges[0] = 0.0
        edges[1:-1] = 0.5 * (depth[:-1] + depth[1:])
        edges[-1] = depth[-1] + (depth[-1] - depth[-2] if depth.size >= 2 else 1.0)

        thickness_km = np.maximum(np.diff(edges), 1e-6) / 1000.0
        vp_kms = np.where(vp > 100.0, vp / 1000.0, vp)
        vs_kms = np.where(vs > 100.0, vs / 1000.0, vs)
        if vs_floor_kms > 0.0:
            vs_kms = np.maximum(vs_kms, vs_floor_kms)
        rho_gcc = rho / 1000.0

        return LayeredModel(thickness_km, vp_kms, vs_kms, rho_gcc)

    def _resampleX(self,base_dir=None):
            run_dir = run_directory(self.run_name, root=base_dir or self.run_root)
            output_dir = run_dir / "OUTPUT_FILES"
            station_path = output_dir / "output_list_stations.txt"
            self.pos_sta = pd.read_csv(station_path, sep=r"\s+", names=("name", "network", "x", "z"))

            indx = list()
            for i,x in enumerate(self.pos_sta.x):
                indx.append(np.searchsorted(self.x_m,x))
            self.vp_mps = self.vp_mps[indx,:,:]
            self.vs_mps = self.vs_mps[indx,:,:]
            self.rho_kgm3 = self.rho_kgm3[indx,:,:]
            self.surface_elevation_m = self.surface_elevation_m[indx]
            self.x_m = self.pos_sta.x
            pass

    def _downsample(self,base_dir=None):
        run_dir = run_directory(self.run_name, root=base_dir or self.run_root)
        output_dir = run_dir / "OUTPUT_FILES"
        station_path = output_dir / "output_list_stations.txt"
        self.pos_sta = pd.read_csv(station_path, sep=r"\s+", names=("name", "network", "x", "z"))

        indx = list()
        indz = [0,self.vp_mps.shape[2]-1] # The bottom and the top of the model should always be kept
        for i,x in enumerate(self.pos_sta.x):
            indx.append(np.searchsorted(self.x_m,x))
            disc = np.where(np.abs(np.diff(self.rho_kgm3[i,0,:]))>1E-2)
            try:
                indz.append(*disc[0])
                indz.append(*disc[0]+1)
            except TypeError:
                pass
        indz = np.sort(np.unique(indz))
        self.vp_mps = self.vp_mps[indx,:,:][:,:,indz]
        self.vs_mps = self.vs_mps[indx,:,:][:,:,indz]
        self.rho_kgm3 = self.rho_kgm3[indx,:,:][:,:,indz]
        self.depth_m = self.depth_m[indz]
        self.surface_elevation_m = self.surface_elevation_m[indx]
        self.x_m = self.pos_sta.x # self.x_m[indx]
        pass

    def _resampleZ(self,dz=100):
        new_depth_m = np.arange(self.depth_m[0],self.depth_m[-1],-dz)
        new_vp_mps = np.full((self.vp_mps.shape[0],self.vp_mps.shape[1],len(new_depth_m)), np.nan)
        new_vs_mps = np.full_like(new_vp_mps, np.nan)
        new_rho_kgm3 = np.full_like(new_vp_mps, np.nan)
        for ix,x in enumerate(self.x_m):
            for iz,z in enumerate(new_depth_m):
                ind = np.searchsorted(np.flip(self.depth_m),z)
                ind = self.depth_m.shape[0] - ind - 1
                if ind>=new_depth_m.shape[0]-1:
                    new_vp_mps[ix,:,iz] = self.vp_mps[ix,:,ind]
                    new_vs_mps[ix,:,iz] = self.vs_mps[ix,:,ind]
                    new_rho_kgm3[ix,:,iz] = self.rho_kgm3[ix,:,ind]
                elif self.rho_kgm3[ix,:,ind]==self.rho_kgm3[ix,:,ind+1]:
                    new_vp_mps[ix,:,iz] = self.vp_mps[ix,:,ind]
                    new_vs_mps[ix,:,iz] = self.vs_mps[ix,:,ind]
                    new_rho_kgm3[ix,:,iz] = self.rho_kgm3[ix,:,ind]
                elif z-self.depth_m[ind] <= self.depth_m[ind+1]-z:
                    new_vp_mps[ix,:,iz] = self.vp_mps[ix,:,ind]
                    new_vs_mps[ix,:,iz] = self.vs_mps[ix,:,ind]
                    new_rho_kgm3[ix,:,iz] = self.rho_kgm3[ix,:,ind]
                else:
                    new_vp_mps[ix,:,iz] = self.vp_mps[ix,:,ind+1]
                    new_vs_mps[ix,:,iz] = self.vs_mps[ix,:,ind+1]
                    new_rho_kgm3[ix,:,iz] = self.rho_kgm3[ix,:,ind+1]
        self.vp_mps = new_vp_mps
        self.vs_mps = new_vs_mps
        self.rho_kgm3 = new_rho_kgm3
        self.depth_m = new_depth_m
        pass
    
    def _column_signature(self,ix, iy):
            
            # stack variables → robust signature
            col = np.vstack([
                self.vp_mps[ix, iy, :],
                self.vs_mps[ix, iy, :],
                self.rho_kgm3[ix, iy, :],
                np.full(self.depth_m.size, self.surface_elevation_m[ix] if self.surface_elevation_m.ndim == 1 else self.surface_elevation_m[ix, iy])
            ])

            # round to avoid tiny FP noise
            col = np.round(col, decimals=5)

            return hashlib.md5(col.tobytes()).hexdigest()

    def find_unique_columns(self,):
        """
        Identify unique vertical columns.

        Returns
        -------
        unique_indices : list[(ix, iy)]
            list of unique column indices
        mapping : dict[(ix, iy) -> (ix_ref, iy_ref)]
            maps each column to its representative unique column
        """
        nx, ny, nz = self.vp_mps.shape
        signatures = {}
        unique_indices = []
        mapping = {}

        for ix in range(nx):
            for iy in range(ny):
                sig = self._column_signature(ix, iy)

                if sig not in signatures:
                    signatures[sig] = (ix, iy)
                    unique_indices.append((ix, iy))

                mapping[(ix, iy)] = signatures[sig]

        return unique_indices, mapping

    def _configured_output_dir(
        self,
        run_name: str | None = None,
        subdir: str | None = None,
        output_root: str | os.PathLike[str] | None = None,
    ) -> Path:
        root = expand_path(output_root) if output_root is not None else self.output_root
        path = root / (run_name or self.run_name)
        if subdir:
            path = path / subdir
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    def apply_analyser(
        self,
        analyzer: SurfaceWave1DAnalyzer,
        run_name,
        ref_ix: int = 0,
        ref_iy: int = 0,
        oudir_format=None,
        force_recompute=True,
        output_root: str | os.PathLike[str] | None = None,
    ):
        """Compute or reload 1-D predictions for every x-column in the section.

        ``ref_ix``/``ref_iy`` define the reference column used to normalize
        transfer functions and relative amplification. Identical SPECFEM
        columns are analyzed only once, then copied back to the full grid to
        keep the expensive dispersion/eigenfunction calculations manageable.
        """
        model_ref = self.build_layered_model(ref_ix,ref_iy)
        refR, refL = analyzer.compute_reference(model_ref)
        outdir = Path(oudir_format.format(run_name)) if oudir_format is not None else self._configured_output_dir(run_name, "SWAMP", output_root)
        outdir.mkdir(parents=True, exist_ok=True)
        cached_paths = glob.glob(str(outdir / "tf_ix*_iy*.npz"))
        if (len(cached_paths) != 0) and not force_recompute:
            path = cached_paths
            return self._columns_results2xr(path,analyzer, ref_ix, ref_iy, run_name, refR, refL)
        
        unique_cols, mapping = self.find_unique_columns()
        results_unique = {}
        # Compute only unique ones
        for (ix, iy) in tqdm.tqdm(unique_cols):
            model = self.build_layered_model(ix,iy)
            results_unique[(ix, iy)] = analyzer.analyze_column(model,reference_rayleigh=refR,reference_love=refL)

        # Reconstruct full grid
        results_full = {}
        for key, ref_key in mapping.items():
            results_full[key] = results_unique[ref_key]

        # Save results

        path = []
        for i,key in enumerate(results_full.keys()):
            ix, iy = key[0], key[1]
            p = analyzer.save_column_result(result=results_full[key], path=outdir / f"tf_ix{ix:04d}_iy{iy:04d}.npz")
            path.append(p)


        ds = self._columns_results2xr(path,analyzer, ref_ix, ref_iy, run_name, refR, refL)
        # ds.to_netcdf(os.path.dirname(os.path.dirname(outdir))+'/1d_swamp.netcdf')
        return ds

    def _cube_npz_to_dataarray(self,key,columns):
        nx, ny, nz = self.vp_mps.shape
        data = np.array([columns[i][key] for i in range(nx)])
        if len(data.shape) == 1:
            coords = {'x':self.x_m}
            dims = ('x')
        elif len(data.shape) == 2:
            coords = self.x_m, columns[0]['periods']
            dims = ('x','periods')
        else: raise ValueError(f"Data should have either one (x) or two (x, f) dimension, not {len(data.shape)} dimensions.")
        return xr.DataArray(data,coords,dims)
    
    @staticmethod
    def _amplification(ds,ref_R,ref_L):
        """Return site/reference modal amplification for Love and Rayleigh waves.

        The site term follows the usual energy-flux normalization:

            S_j(T) = u_j(0,T) / sqrt(I_j(T) * U_j(T))

        where ``u_j(0,T)`` is the surface eigenfunction component, ``I_j`` the
        modal energy integral, and ``U_j`` the group velocity. Relative
        amplification is simply ``S_site / S_reference`` at each period.
        """
        ampl_lov = (ds.I0_lov * ds.U_lov)**-.5 * ds.u0_t
        ampl_ray_h = (ds.I0_ray * ds.U_ray)**-.5 * ds.u0_h
        ampl_ray_v = (ds.I0_ray * ds.U_ray)**-.5 * ds.u0_v

        ref_lov = (ref_L.integral * ref_L.group_velocity)**-.5 * ref_L.surface_transverse
        ref_ray_h = (ref_R.integral * ref_R.group_velocity)**-.5 * ref_R.surface_horizontal
        ref_ray_v = (ref_R.integral * ref_R.group_velocity)**-.5 * ref_R.surface_vertical

        rel_ampl_lov = ampl_lov / ref_lov
        ref_ampl_ray_h = ampl_ray_h / ref_ray_h
        ref_ampl_ray_v = ampl_ray_v / ref_ray_v
        return rel_ampl_lov,ref_ampl_ray_h,ref_ampl_ray_v
    
    def _columns_results2xr(self, path, analyzer, ref_ix, ref_iy, run_name, refR, refL):
        ds = dict()
        columns = dict()
        nx, ny, nz = self.vp_mps.shape
        period_axis_keys = {
            "c_ray", "U_ray", "I0_ray", "u0_h", "u0_v", "ellip_ray",
            "TR_vert", "TR_horz", "S_ray_vert", "S_ray_horz",
            "c_lov", "U_lov", "I0_lov", "u0_t", "TL", "S_love",
        }
        for f in path:
            f = Path(f)
            ix = int(f.name.split('_')[1][2:])
            with np.load(f) as a:
                columns[ix] = dict()
                n_periods = a["periods"].shape[0] if "periods" in a.files else None
                for key in a.files:
                    value = a[key]
                    if (
                        n_periods is not None
                        and key in period_axis_keys
                        and value.ndim == 1
                        and value.shape[0] != n_periods
                    ):
                        aligned = np.full(n_periods, np.nan, float)
                        n_copy = min(value.shape[0], n_periods)
                        aligned[:n_copy] = value[:n_copy]
                        value = aligned
                    columns[ix][key] = value


        for var in columns[0].keys():
            ds[var] = self._cube_npz_to_dataarray(var,columns)

        attrs = {
            "run_name":run_name,
            # "backend":backend,
            # "n_jobs":n_jobs,
            # "raw_files":outdir,
            "ref_ix":ref_ix,
            "ref_iy":ref_iy,
            "disba_vs_floor":analyzer.vs_floor_kms,
            # "disba_max_depth_km":,
            "disba_resample_dz":analyzer.resample_dz_km if analyzer.resample_dz_km else 'None',
        }

        ds = xr.Dataset(ds,attrs=attrs)

        ampl_lov, ampl_ray_h, ampl_ray_v = self._amplification(ds,refR,refL)
        ds["ampl_lov"] = xr.DataArray(ampl_lov,{'x':self.x_m,'periods':ds.periods},('x','periods'))
        ds["ampl_ray_h"] = xr.DataArray(ampl_ray_h,{'x':self.x_m,'periods':ds.periods},('x','periods'))
        ds["ampl_ray_v"] = xr.DataArray(ampl_ray_v,{'x':self.x_m,'periods':ds.periods},('x','periods'))

        # ds.to_netcdf(os.path.dirname(os.path.dirname(outdir))+'/1d_swamp.netcdf')
        self.xr_results = ds
        return ds

    @staticmethod
    def _interp_period_axis(values, source_periods, target_periods, extrapolate=True):
        values = np.asarray(values, dtype=float)
        source_periods = np.asarray(source_periods, dtype=float)
        target_periods = np.asarray(target_periods, dtype=float)

        squeeze = values.ndim == 1
        if squeeze:
            values = values[None, :]

        if values.shape[-1] != source_periods.size:
            raise ValueError(
                f"Period axis mismatch: values last dimension is {values.shape[-1]}, "
                f"but source_periods has length {source_periods.size}."
            )

        if source_periods.size == target_periods.size and np.allclose(source_periods, target_periods):
            out = values.copy()
            return out[0] if squeeze else out

        out = np.full((values.shape[0], target_periods.size), np.nan, float)
        for i, row in enumerate(values):
            valid = np.isfinite(source_periods) & np.isfinite(row)
            if np.sum(valid) == 0:
                continue

            src = source_periods[valid]
            val = row[valid]
            order = np.argsort(src)
            src = src[order]
            val = val[order]
            src_unique, inverse = np.unique(src, return_inverse=True)
            val_unique = np.empty_like(src_unique, dtype=float)
            for j in range(src_unique.size):
                val_unique[j] = np.nanmean(val[inverse == j])

            if src_unique.size == 1:
                if extrapolate:
                    out[i, :] = val_unique[0]
                else:
                    out[i, np.isclose(target_periods, src_unique[0], rtol=1e-8, atol=1e-12)] = val_unique[0]
                continue

            left = val_unique[0] if extrapolate else np.nan
            right = val_unique[-1] if extrapolate else np.nan
            out[i, :] = np.interp(target_periods, src_unique, val_unique, left=left, right=right)

        return out[0] if squeeze else out
    
    def attach_observation(self,st,refX,n_periods=50,ignore_receiv=0,lambda_l=1,**kwargs):
        """Measure AFTAN attributes and attach them as an xarray dataset.

        AFTAN returns period-dependent apparent phase/group velocities and
        amplitudes for each X/Z trace pair. The picks are interpolated to a
        common period axis, then apparent velocities are converted to local
        cell velocities by ``_path_vel2loc_vel``. ``lambda_l`` controls that
        inversion damping; larger values keep the result closer to the
        reference model, smaller values fit the apparent travel times more
        aggressively.
        """
        nx = len(st)//2
        distances = np.empty(nx, dtype=float)
        for i in range(nx):
            try:
                assert st[2*i].stats.distance == st[2*i+1].stats.distance
                assert st[2*i].stats.channel[-1] == 'X'
                assert st[2*i+1].stats.channel[-1] == 'Z'
            except AssertionError as e: 
                print(f'Not found expected channels at index {i}')
                raise(e)
            distances[i] = st[2*i].stats.distance

        local_c_ray = self.xr_results.c_ray.values
        apparent_c_ray = local_c_ray.copy()
        segment_distances = np.empty(nx, dtype=float)
        segment_distances[0] = distances[0]
        segment_distances[1:] = distances[1:] - distances[:-1]
        travel_times = np.cumsum(segment_distances[:, None] / local_c_ray[:nx], axis=0)
        np.divide(distances[:, None], travel_times, out=apparent_c_ray[:nx], where=travel_times != 0)
        ds_apparent = self.xr_results.copy(deep=False)
        ds_apparent["c_ray"] = xr.DataArray(apparent_c_ray, self.xr_results.c_ray.coords, self.xr_results.c_ray.dims)

        attrs_list = list()
        distances = distances.tolist()
        periodX_obs = list()
        periodZ_obs = list()
        
        x_receivers = st.pos_sta['x'].values
        y_receivers = np.zeros_like(x_receivers)
        receivers = np.array([x_receivers,y_receivers])
        source = [st.xsource,0]

        for i in range(nx):
            try:
                attrs_list.append(st.compute_SW_attrs(2*i,2*i+1,ds_apparent,**kwargs))
                periodX_obs.append(attrs_list[-1]['perX'])
                periodZ_obs.append(attrs_list[-1]['perZ'])
            except ZeroDivisionError:
                nanX = np.full_like(attrs_list[0]['UX'],np.nan)
                nanZ = np.full_like(attrs_list[0]['UZ'],np.nan)
                attrs_list.append({"perX":nanX,"cX":nanX,"UX":nanX,"AX":nanX,"perZ":nanZ,"cZ":nanZ,"UZ":nanZ,"AZ":nanZ,"ell":nanX})
                periodX_obs.append(nanX)
                periodZ_obs.append(nanZ)

        finite_periods = [
            np.asarray(p, dtype=float)[np.isfinite(p)]
            for p in periodX_obs
            if np.any(np.isfinite(p))
        ]
        if not finite_periods:
            raise ValueError("No finite AFTAN periods were measured.")
        finite_periods = np.concatenate(finite_periods)
        min_period = np.nanmin(finite_periods)
        max_period = np.nanmax(finite_periods)
        periods = np.linspace(min_period,max_period,n_periods)
        for i in range(nx):
            for key in attrs_list[-1].keys():
                if np.isnan(np.sum(attrs_list[i][key])):
                    attrs_list[i][key] = np.full_like(periods,np.nan)
                elif key[:-1]=='per':
                    attrs_list[i][key] = periods
                elif key[-1]=='X':
                    attrs_list[i][key] = self._interp_period_axis(attrs_list[i][key], periodX_obs[i], periods, extrapolate=False)
                elif key[-1]=='Z':
                    attrs_list[i][key] = self._interp_period_axis(attrs_list[i][key], periodZ_obs[i], periods, extrapolate=False)
                elif key=='ell':
                    attrs_list[i][key] = self._interp_period_axis(attrs_list[i][key], periodX_obs[i], periods, extrapolate=False)

        U_app = np.array([attrs_list[i]['UX'] for i in range(nx)])
        c_app = np.array([attrs_list[i]['cX'] for i in range(nx)])
        no_measure = np.isnan(U_app).all(axis=1)
        measure_mask = ~no_measure
        ref_U = self._interp_period_axis(self.xr_results.U_ray.values[:nx], self.xr_results.periods.values, periods)
        ref_c = self._interp_period_axis(self.xr_results.c_ray.values[:nx], self.xr_results.periods.values, periods)
        ref_U = ref_U[measure_mask, :]
        ref_c = ref_c[measure_mask, :]
        U_app = U_app[~no_measure,:]
        c_app = c_app[~no_measure,:]

        if lambda_l == 'l_curve':
            lambda_l = self.plot_L_curve(st,ref_u_kms=U_app[:,0],plot=False)

        U_loc = self._path_vel2loc_vel(receivers[:,measure_mask],source,U_app,ignore_receiv=ignore_receiv,lambda_reg=lambda_l,ref=ref_U)
        c_loc = self._path_vel2loc_vel(receivers[:,measure_mask],source,c_app,ignore_receiv=ignore_receiv,lambda_reg=lambda_l,ref=ref_c)

        U_loc = np.vstack((np.full((ignore_receiv,n_periods),np.nan),U_loc))
        c_loc = np.vstack((np.full((ignore_receiv,n_periods),np.nan),c_loc))

        cphvel = np.full((nx, n_periods),np.nan)
        grpvel = np.full((nx, n_periods),np.nan)
        cphvel_app = np.full((nx, n_periods),np.nan)
        grpvel_app = np.full((nx, n_periods),np.nan)
        ampltX = np.full((nx, n_periods),np.nan)
        ampltZ = np.full((nx, n_periods),np.nan)
        ampliX = np.full((nx, n_periods),np.nan)
        ampliZ = np.full((nx, n_periods),np.nan)
        ellipt = np.full((nx, n_periods),np.nan)
        try:
            refAX = attrs_list[refX]['AX']
            refAZ = attrs_list[refX]['AZ']
        except IndexError:
            raise IndexError(f'No station at index {refX}. Please choose another value for refX and try again.')
        ii = 0
        for i in range(nx):
            if np.isnan(np.sum(attrs_list[i]['perX'])):
                continue
            cphvel[i,:] = c_loc[ii]
            grpvel[i,:] = U_loc[ii]
            cphvel_app[i,:] = attrs_list[i]['cX']
            grpvel_app[i,:] = attrs_list[i]['UX']
            ampltX[i,:] = attrs_list[i]['AX']
            ampltZ[i,:] = attrs_list[i]['AZ']
            ampliX[i,:] = attrs_list[i]['AX']/refAX
            ampliZ[i,:] = attrs_list[i]['AZ']/refAZ
            ellipt[i,:] = attrs_list[i]['ell']
            ii += 1
        c_ray = xr.DataArray(cphvel,{'x':distances,"periods":periods},("x","periods"))
        U_ray = xr.DataArray(grpvel,{'x':distances,"periods":periods},("x","periods"))
        c_ray_app = xr.DataArray(cphvel_app,{'x':distances,"periods":periods},("x","periods"))
        U_ray_app = xr.DataArray(grpvel_app,{'x':distances,"periods":periods},("x","periods"))
        Amplt_ray_horz = xr.DataArray(ampltX,{'x':distances,"periods":periods},("x","periods"))
        Amplt_ray_vert = xr.DataArray(ampltZ,{'x':distances,"periods":periods},("x","periods"))
        ampl_ray_h = xr.DataArray(ampliX,{'x':distances,"periods":periods},("x","periods"))
        ampl_ray_v = xr.DataArray(ampliZ,{'x':distances,"periods":periods},("x","periods"))
        ellip_ray = xr.DataArray(ellipt,{'x':distances,"periods":periods},("x","periods"))

        attrs = {"ref_site_indexX":refX,
                 "xsource":st.xsource}
        ds = xr.Dataset({
            "c_ray":c_ray,
            "U_ray":U_ray,
            "c_ray_app":c_ray_app,
            "U_ray_app":U_ray_app,
            "S_ray_horz":Amplt_ray_horz,
            "S_ray_vert":Amplt_ray_vert,
            "ampl_ray_h":ampl_ray_h,
            "ampl_ray_v":ampl_ray_v,
            "ellip_ray":ellip_ray,
            },
            attrs=attrs)
        self.xr_observed = ds
        return ds
    
    @staticmethod
    def water_level(x,epsilon=.01):
        level = x < epsilon * np.max(x)
        x[level] = epsilon * np.max(x)
        return x
    
    def attach_predictions(self,path_nc):
        ds = xr.open_dataset(path_nc,engine='netcdf4')
        self.xr_results = ds
        pass

    def compare_obs_pred(self):
        try: self.xr_observed
        except: 
            print(f'self.xr_observed not defined, which means no observation data have been given. Make sure you have follow the proper steps. Concider running self.attach_observation().')
            raise AttributeError()
        refX = self.xr_observed.attrs['ref_site_indexX']
        T = self.xr_observed.periods.values
        # T = T[~np.isnan(T)]
        a = SurfaceWave1DAnalyzer(periods=T)
        ds_pred = self.apply_analyser(a,ref_ix=refX,ref_iy=0,run_name=self.run_name)
        dict_obs = dict()
        for k in self.xr_observed.keys():
            dict_obs[k] = k+'_obs'
        dict_pred = dict()
        for k in ds_pred.keys():
            dict_pred[k] = k+'_pred'
        ds1 = self.xr_observed.rename_vars(dict_obs)
        ds2 = ds_pred.rename_vars(dict_pred)
        ds2['x'] = ds2.x - ds1.attrs['xsource']
        self.xr_merged = xr.merge([ds1,ds2])
        return self.xr_merged
    
    @staticmethod
    def _ray_trace_lengths(src, rec, x_edges, y_edges, n_samples=1000):
        """
        Approximate ray-cell intersection lengths by sampling points along a straight ray.
        """

        x0, y0 = src
        x1, y1 = rec
        xs = np.linspace(x0, x1, n_samples)
        ys = np.linspace(y0, y1, n_samples)
        total_length = np.hypot(x1 - x0, y1 - y0)
        dl = total_length / (n_samples - 1)

        nx = len(x_edges) - 1
        ny = len(y_edges) - 1
        n_cells = nx * ny
        lengths = np.zeros(n_cells)

        for x, y in zip(xs, ys):
            ix = np.searchsorted(x_edges, x) - 1
            iy = np.searchsorted(y_edges, y) - 1
            if 0 <= ix < nx and 0 <= iy < ny:
                cell_id = iy * nx + ix
                lengths[cell_id] += dl
        return lengths

    @staticmethod
    def _format_reference_velocity(ref, n_input, n_cells, n_periods, ignore_receiv):
        """
        Convert a scalar, period vector, space vector, or space-period grid to
        the local inversion-cell velocity array expected by _path_vel2loc_vel.
        """
        ref_values = getattr(ref, "values", ref)
        ref_values = np.asarray(ref_values, dtype=float)

        if ref_values.ndim == 0 or ref_values.size == 1:
            ref_grid = np.full((n_cells, n_periods), float(ref_values.reshape(-1)[0]))
        elif ref_values.ndim == 1:
            if ref_values.size == n_periods:
                ref_grid = np.broadcast_to(ref_values[None, :], (n_cells, n_periods)).copy()
            elif ref_values.size == n_input:
                ref_grid = np.broadcast_to(ref_values[ignore_receiv:, None], (n_cells, n_periods)).copy()
            elif ref_values.size == n_cells:
                ref_grid = np.broadcast_to(ref_values[:, None], (n_cells, n_periods)).copy()
            else:
                raise ValueError(
                    "ref must be a scalar, a period vector, a receiver/cell vector, "
                    f"or a 2-D velocity grid. Got 1-D shape {ref_values.shape}, "
                    f"expected length {n_periods}, {n_input}, or {n_cells}."
                )
        elif ref_values.ndim == 2:
            if ref_values.shape == (n_cells, n_periods):
                ref_grid = ref_values.copy()
            elif ref_values.shape == (n_input, n_periods):
                ref_grid = ref_values[ignore_receiv:, :].copy()
            elif ref_values.shape == (n_periods, n_cells):
                ref_grid = ref_values.T.copy()
            elif ref_values.shape == (n_periods, n_input):
                ref_grid = ref_values.T[ignore_receiv:, :].copy()
            elif ref_values.shape == (n_cells, 1):
                ref_grid = np.broadcast_to(ref_values, (n_cells, n_periods)).copy()
            elif ref_values.shape == (n_input, 1):
                ref_grid = np.broadcast_to(ref_values[ignore_receiv:, :], (n_cells, n_periods)).copy()
            elif ref_values.shape == (1, n_periods):
                ref_grid = np.broadcast_to(ref_values, (n_cells, n_periods)).copy()
            else:
                raise ValueError(
                    "ref 2-D velocity grid must have shape "
                    f"({n_cells}, {n_periods}), ({n_input}, {n_periods}), "
                    f"({n_periods}, {n_cells}), or ({n_periods}, {n_input}); "
                    f"got {ref_values.shape}."
                )
        else:
            raise ValueError(f"ref must be scalar, 1-D, or 2-D; got {ref_values.ndim}-D.")

        if not np.all(np.isfinite(ref_grid) & (ref_grid > 0.0)):
            raise ValueError("ref velocity model must contain only finite positive values.")

        return ref_grid
    
    def _path_vel2loc_vel(self,receivers,source,Vavg,ref=2.5,ignore_receiv=0,lambda_reg = 0.2,residual=False):
        """Invert path-averaged apparent velocities into local velocities.

        For each period, the measured path average is converted to a travel
        time ``t_i = d_i / Vavg_i``. The straight-ray matrix ``G`` stores how
        much of ray ``i`` crosses each x-cell, so the forward problem is
        ``t = G s`` with slowness ``s = 1/v``. We solve only for the anomaly
        around a reference slowness ``s0``:

            (G.T G + lambda_reg**2 I) ds = G.T (t - G s0)

        This is a damped Tikhonov inversion. It assumes straight paths and
        weak lateral scattering; chaotic results usually mean that the AFTAN
        apparent velocities are unreliable, the reference model is too far
        from the data, or ``lambda_reg`` is too small for the geometry.
        """

        receivers = np.array(receivers).T
        Vavg = np.asarray(Vavg, dtype=float)
        if Vavg.ndim == 1:
            Vavg = Vavg[:, None]
        n_input = Vavg.shape[0]
        n_periods = Vavg.shape[1]

        receivers = receivers[ignore_receiv:,:]
        Vavg = Vavg[ignore_receiv:,:]
        source = np.array(source)

        # distances = np.linalg.norm(receivers - source, axis=1).reshape((receivers.shape[0],1))
        distances = np.sqrt((receivers[:,0]-source[0])**2 + (receivers[:,1]-source[1])**2).reshape((receivers.shape[0],1))
        travel_times = distances / Vavg
        
        x_edges = np.hstack((source[0],receivers[:,0]))
        y_edges = [-1,1]

        nx = len(x_edges) - 1
        ny = len(y_edges) - 1
        n_cells = nx * ny
        n_rays = len(receivers)

        G = lil_matrix((n_rays, n_cells))

        for i, rec in enumerate(receivers):
            G[i, :] = self._ray_trace_lengths(source, rec, x_edges, y_edges)

        G = G.tocsr()

        # -----------------------------
        # Regularized inversion
        # -----------------------------
        # Turn absolute slowness to anomaly with respect to reference model
        ref_velocity = self._format_reference_velocity(ref, n_input, n_cells, n_periods, ignore_receiv)
        s_start = 1.0 / ref_velocity
        delta_t = travel_times - G @ s_start
        # Damping toward smooth/simple model
        A = G.T @ G + lambda_reg**2 * eye(n_cells) # ???
        b = G.T @ delta_t
        # Loop on frequencies
        A_inv = np.linalg.inv(A.toarray())
        # plt.figure()
        # plt.imshow(A_inv @ A)
        # plt.show()
        s_est = map(lambda x: A_inv @ x,list(b.T))
        s_est = np.array([s for s in s_est]).T
        # s_est = map(lambda x: lsqr(A, x),list(b.T))      # slowness, s/m
        # s_est = np.array([s[0] for s in s_est]).T
        # s_est += s_start
        v_est = 1.0 / (s_est + s_start)      # velocity, m/s
        if not residual:
            return v_est.squeeze()#.reshape(ny, nx)
        else:
            # rtot = map(lambda x: lsqr(A, x)[3],list(b.T))
            # rtot = np.linalg.norm(np.array([s for s in rtot]).T)
            # rtot = 1.0 / rtot
            b = np.array([x for x in b])
            rtot = np.linalg.norm(A @ s_est - b)
            rfit = np.linalg.norm(G @ s_est - delta_t)
            rreg = np.linalg.norm(s_est)
            return v_est.squeeze(),rtot,rfit,rreg
        
    def plot_L_curve(self,st,indsta=-1,ref_u_kms = 'disba',xlims=None,ylims=None,lambdas=None,receiv_ignore = 6,plot=True):
        ds = self.xr_results
        if lambdas is None:
            lambdas=np.logspace(-3,3,100)
        U_app = self.xr_observed["U_ray_app"]
        periods = U_app.periods.values
        if isinstance(ref_u_kms, str) and ref_u_kms == 'disba':
            ref_u_kms = self._interp_period_axis(ds.U_ray.values, ds.periods.values, periods)
        if isinstance(ref_u_kms, str) and ref_u_kms == 'noisy':
            ref_u_kms = self._interp_period_axis(ds.U_ray.values, ds.periods.values, periods) - 0.5 + np.random.rand(periods.shape[0])
        nl = len(lambdas)
        # c_app = self.xr_observed["c_ray_app"]

        x_receivers = U_app.x
        y_receivers = np.zeros_like(x_receivers)
        receivers = np.array([x_receivers,y_receivers])
        source = [st.xsource,0]

        # Remove periods with no point
        station_mask = ~np.isnan(U_app).all(axis=1).values
        U_app = U_app[station_mask,:]
        # c_app = c_app[~no_measure,:]
        receivers = receivers[:,station_mask]
        if np.size(ref_u_kms) != 1:
            ref_u_kms = np.asarray(ref_u_kms, dtype=float)
            if ref_u_kms.ndim == 1 and ref_u_kms.size == station_mask.size:
                ref_u_kms = ref_u_kms[station_mask]
            elif ref_u_kms.ndim == 2:
                if ref_u_kms.shape[0] == station_mask.size:
                    ref_u_kms = ref_u_kms[station_mask, :]
                elif ref_u_kms.shape[1] == station_mask.size:
                    ref_u_kms = ref_u_kms[:, station_mask].T

        # Remove station with no point
        period_mask = ~np.isnan(U_app).any(axis=0).values
        U_app = U_app[:,period_mask]
        periods = periods[period_mask]
        if np.size(ref_u_kms) != 1:
            ref_u_kms = np.asarray(ref_u_kms, dtype=float)
            if ref_u_kms.ndim == 1 and ref_u_kms.size == period_mask.size:
                ref_u_kms = ref_u_kms[period_mask]
            elif ref_u_kms.ndim == 2:
                if ref_u_kms.shape[1] == period_mask.size:
                    ref_u_kms = ref_u_kms[:, period_mask]
                elif ref_u_kms.shape[0] == period_mask.size:
                    ref_u_kms = ref_u_kms[period_mask, :].T
                else: raise ValueError('Dimension of ref_u_kms unrecognised')
            else: raise ValueError('Dimension of ref_u_kms unrecognised')

        # c_app = c_app[:,~no_measure]
        U = list()
        fit = np.zeros_like(lambdas)
        reg = np.zeros_like(lambdas)
        tot = np.zeros_like(lambdas)
        for i,l in enumerate(lambdas):
            U_,tot[i],fit[i],reg[i] = self._path_vel2loc_vel(receivers,source,U_app,ref_u_kms,lambda_reg=l,residual=True,ignore_receiv=receiv_ignore)
            U.append(U_)
            # c_loc = self._path_vel2loc_vel(receivers,source,c_app,ref_slowness= None,lambda_reg=l)
        _dfit = np.diff(fit[1:-1],n=1)
        _ddfit = np.diff(fit[:-1],n=2)
        _dreg = np.diff(reg[1:-1],n=1)
        _ddreg = np.diff(reg[:-1],n=2)
        rho = (_dreg**2+_dfit**2)**1.5 / (_dreg*_ddfit - _ddreg*_dfit)
        ind_lambda = np.nanargmin(np.abs(rho))

        if not plot:
            return lambdas[ind_lambda]

        fig,axs = plt.subplots(nrows=1,ncols=2,figsize=(12,6))
        ax = axs[1]
        # plt.scatter(reg,fit,c=np.log10(lambdas),cmap='jet')
        sc = ax.scatter(reg,fit,c=lambdas,cmap='jet')
        # plt.yscale('log')
        # plt.xscale('log')
        ax.set_xlabel('Model variance')
        ax.set_ylabel('Data missfit')
        plt.colorbar(sc,ax=ax,label='lambda')
        # plt.colorbar(label='log10(lambda)')
        
        ax = axs[0]
        norm = Normalize(vmin=lambdas.min(), vmax=lambdas.max())
        # Colormap jet
        cmap = cm.get_cmap('jet')
        for i,l in enumerate(lambdas):
            if i != ind_lambda:
                ax.plot(periods,np.array(U)[i,indsta,:].T,label=f'_lambda= {lambdas[i]:0.01}',c=cmap(norm(l)),)#alpha=.1)
            else:
                ax.plot(periods,np.array(U)[i,indsta,:].T,label=f'_lambda= {lambdas[i]:0.01}',c=cmap(norm(l)),)#alpha=1)
        ax.plot(ds.periods,ds.isel(x=indsta).U_ray,'k--',label='Theory')
        # ax.plot(periods,U_app.T[:,receiv_ignore:-1],'C4--')
        ax.plot(periods,U_app.T[:,indsta],'C4--',label='Observation')
        if np.size(ref_u_kms)==1:
            ax.plot(periods,ref_u_kms*np.ones_like(periods),'r--',label='Starting point (scalar)')
        else:
            try:
                ax.plot(periods,ref_u_kms[indsta, :],'r--',label='Starting point (vector)')
            except Exception:pass
        plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap),ax=ax,label='lambda',)
        ax.set_ylabel('Group velocity (km/s)')
        ax.set_xlabel('periods (s)')
        ax.set_xlim(periods[0],periods[-1],)
        plt.title(f'Inversed group velocity at station nb{indsta}')
        if xlims:
            ax.set_ylim(*xlims)
        if ylims:
            ax.set_ylim(*ylims)
        ax.legend()
        fig.tight_layout()

    
    def plot_cross_section(self,outfile_format=None):
        ds = self.xr_results
        run_name = ds.attrs['run_name']
        outfile = (
            Path(outfile_format.format(run_name))
            if outfile_format is not None
            else self._configured_output_dir(run_name, "SWAMP") / "output_matrix.png"
        )
        outfile.parent.mkdir(parents=True, exist_ok=True)

        fig = plt.figure(figsize=(14,20))
        ax = fig.add_subplot(4,2,1)
        cm = ax.pcolormesh(ds.x,ds.periods,ds.c_ray.data.T,cmap='plasma')
        plt.gca().invert_yaxis()
        ax.set_yscale('log')
        fig.colorbar(cm, pad=0.1, label='C rayleigh (km/s)')
        ax.set_ylabel('Periods (s)')
        ax.set_xlabel('Horizontal coord (m)')

        ax = fig.add_subplot(4,2,2)
        cm = ax.pcolormesh(ds.x,ds.periods,ds.c_lov.data.T,cmap='plasma')
        plt.gca().invert_yaxis()
        ax.set_yscale('log')
        fig.colorbar(cm, pad=0.1, label='C Love (km/s)')
        ax.set_ylabel('Periods (s)')
        ax.set_xlabel('Horizontal coord (m)')

        ax = fig.add_subplot(4,2,3)
        cm = ax.pcolormesh(ds.x,ds.periods,ds.U_ray.data.T,cmap='plasma')
        plt.gca().invert_yaxis()
        ax.set_yscale('log')
        fig.colorbar(cm, pad=0.1, label='U rayleigh (km/s)')
        ax.set_ylabel('Periods (s)')
        ax.set_xlabel('Horizontal coord (m)')

        ax = fig.add_subplot(4,2,4)
        cm = ax.pcolormesh(ds.x,ds.periods,ds.TR_horz.data.T,cmap='bwr')
        plt.gca().invert_yaxis()
        ax.set_yscale('log')
        fig.colorbar(cm, pad=0.1, label='Amplification (horizontal)')
        ax.set_ylabel('Periods (s)')
        ax.set_xlabel('Horizontal coord (m)')

        ax = fig.add_subplot(4,2,5)
        cm = ax.pcolormesh(ds.x,ds.periods,ds.TR_vert.data.T,cmap='bwr')
        plt.gca().invert_yaxis()
        ax.set_yscale('log')
        fig.colorbar(cm, pad=0.1, label='Amplification (vertical)')
        ax.set_ylabel('Periods (s)')
        ax.set_xlabel('Horizontal coord (m)')

        ax = fig.add_subplot(4,2,6)
        cm = ax.pcolormesh(self.x_m,self.depth_m,self.rho_kgm3[:-1,0,:-1].T,cmap='cividis')
        ax.set_yscale('log')
        fig.colorbar(cm, pad=0.1, label='Density (kg/m3)')
        ax.set_ylabel('Depth (m)')
        ax.set_xlabel('Horizontal coord (m)')
        ax.set_ylim(5E+1,6E+3)
        plt.gca().invert_yaxis()

        ax = fig.add_subplot(4,2,7)
        cm = ax.pcolormesh(self.x_m,self.depth_m,self.vp_mps[:-1,0,:-1].T/1000,cmap='cividis')
        ax.set_yscale('log')
        fig.colorbar(cm, pad=0.1, label='Vp (km/s)')
        ax.set_ylabel('Depth (m)')
        ax.set_xlabel('Horizontal coord (m)')
        ax.set_ylim(5E+1,6E+3)
        plt.gca().invert_yaxis()

        ax = fig.add_subplot(4,2,8)
        cm = ax.pcolormesh(self.x_m,self.depth_m,self.vs_mps[:-1,0,:-1].T/1000,cmap='cividis')
        ax.set_yscale('log')
        fig.colorbar(cm, pad=0.1, label='Vs (km/s)')
        ax.set_ylabel('Depth (m)')
        ax.set_xlabel('Horizontal coord (m)')
        ax.set_ylim(5E+1,6E+3)
        plt.gca().invert_yaxis()

        fig.savefig(outfile)

    def plot_column(self,ix,output_format = None):
        ds = self.xr_results
        run_name = ds.attrs['run_name']
        outfile = (
            Path(output_format.format(run_name))
            if output_format is not None
            else self._configured_output_dir(run_name, "SWAMP") / "SWAmp_profiles"
        )
        outfile.parent.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(12,12))
        plt.subplots_adjust(hspace=.35)

        color_lov = 'palegreen'
        color_ray = 'darkgreen'
        color_vp = 'lime'
        color_vs = 'seagreen'
        color_rho = 'lightseagreen'

        ax = fig.add_subplot(2,3,1)
        # ax.semilogy(ds.S_love[ix,:],ds.periods,color=color_lov,ls='-',label='Love')
        # ax.semilogy(ds.S_ray_horz[ix,:],ds.periods,color=color_ray,ls='--',label='Ray H')
        # ax.semilogy(ds.S_ray_vert[ix,:],ds.periods,color=color_ray,ls='-',label='Ray V')
        ax.semilogy(ds.ampl_lov[ix,:],ds.periods,color=color_lov,ls='-',label='Love')
        ax.semilogy(ds.ampl_ray_h[ix,:],ds.periods,color=color_ray,ls='--',label='Ray H')
        ax.semilogy(ds.ampl_ray_v[ix,:],ds.periods,color=color_ray,ls='-',label='Ray V')
        ax.set_xlim(0,2)
        plt.gca().invert_yaxis()
        ax.set_ylabel('Periods [s]')
        # ax.set_xlabel(f'Site term at ind:{ix}')
        ax.set_xlabel('Amplification')
        ax.grid(which='both')
        ax.legend()

        ax = fig.add_subplot(2,3,2)
        ax.semilogy(ds.U_lov[ix,:],ds.periods,color=color_lov,ls='-',label='Love')
        ax.semilogy(ds.U_ray[ix,:],ds.periods,color=color_ray,ls='-',label='Ray')
        plt.gca().invert_yaxis()
        ax.grid(which='both')
        ax.set_xlabel('Group velocity [km/s]')
        ax.legend()


        ax = fig.add_subplot(2,3,3)
        ax.semilogy(ds.c_lov[ix,:],ds.periods,color=color_lov,ls='-',label='Love')
        ax.semilogy(ds.c_ray[ix,:],ds.periods,color=color_ray,ls='-',label='Ray')
        plt.gca().invert_yaxis()
        ax.grid(which='both')
        ax.set_xlabel('Phase velocity [km/s]')
        ax.legend()

        ax = fig.add_subplot(2,3,4)
        ax.semilogy(ds.ellip_ray[ix,:],ds.periods,color=color_ray,ls='-',label='Ray')
        plt.gca().invert_yaxis()
        ax.grid(which='both')
        ax.set_ylabel('Periods [s]')
        ax.set_xlabel('Ellipticity')
        ax.legend()

        ax = fig.add_subplot(2,3,5)
        ax.plot(self.vp_mps[ix,0,:]*1E-3,self.depth_m*1E-3,color=color_vp,ls='-',label='Vp')
        ax.plot(self.vs_mps[ix,0,:]*1E-3,self.depth_m*1E-3,color=color_vs,ls='-',label='Vs')
        ax.set_xlabel('Velocity [km/s]', color=color_vs)
        ax.tick_params(axis='x', colors=color_vs)
        ax.grid(which='both')
        ax.set_ylabel('Depth [km]')

        ax = ax.twiny()
        ax.plot(self.rho_kgm3[ix,0,:]*1E-3,self.depth_m*1E-3,color=color_rho,ls='-')
        plt.gca().invert_yaxis()
        ax.set_xlabel('Density [kg/m3]', color=color_rho)
        ax.tick_params(axis='x', colors=color_rho)
        ax.set_xlim(0,4)

        ax = fig.add_subplot(2,3,6)
        ax.plot(self.vp_mps[0,0,:]*1E-3,self.depth_m*1E-3,color=color_vp,ls='--',label='Vp')
        ax.plot(self.vs_mps[0,0,:]*1E-3,self.depth_m*1E-3,color=color_vs,ls='--',label='Vs')
        ax.set_xlabel('Velocity [km/s]', color=color_vs)
        ax.tick_params(axis='x', colors=color_vs)
        ax.grid(which='both')
        ax.set_ylabel('Depth [km]')

        ax = ax.twiny()
        ax.plot(self.rho_kgm3[0,0,:]*1E-3,self.depth_m*1E-3,color=color_rho,ls='--')
        plt.gca().invert_yaxis()
        ax.set_xlabel('Density [kg/m3]', color=color_rho)
        ax.tick_params(axis='x', colors=color_rho)
        ax.set_xlim(0,4)

        fig.savefig(str(outfile)+'.png',dpi=500)
        fig.savefig(str(outfile)+'.pdf',dpi=500)

    def plot_sensitivity_period(self,period,ix,output_format = None):
        ds = self.xr_results
        run_name = ds.attrs['run_name']
        if output_format is not None:
            outfile = Path(f"{output_format.format(run_name)}sensitivity_T{period:g}_ix{ix:04d}")
        else:
            outfile = self._configured_output_dir(run_name) / f"sensitivity_T{period:g}_ix{ix:04d}"
        outfile.parent.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(12,12))
        plt.subplots_adjust(hspace=.35)
        model = self.build_layered_model(ix)
        depth_km = np.cumsum(model.thickness_km) - 0.5 * model.thickness_km
        thk = np.asarray(model.thickness_km, float)
        vp = np.asarray(model.vp_kms, float)
        vs = np.asarray(model.vs_kms, float)
        rho = np.asarray(model.rho_gcc, float)

        phase = PhaseSensitivity(thk, vp, vs, rho)
        group = GroupSensitivity(thk, vp, vs, rho)
        ellipticity = EllipticitySensitivity(thk, vp, vs, rho)
        amplitude = AmplitudeSensitivity(thk, vp, vs, rho)

        def _kernel(operator, wave, parameter):
            try:
                result = operator(period, mode=0, wave=wave, parameter=parameter)
            except Exception:
                try:
                    result = operator(period, mode=0, parameter=parameter)
                except Exception:
                    return None
            values = getattr(result, "kernel", None)
            if values is None:
                return None
            values = np.asarray(values, float)
            if values.size != depth_km.size:
                return None
            return values

        def _plot_panel(position, operator, wave, title):
            ax = fig.add_subplot(3, 3, position)
            plotted = False
            for parameter, color, label in (
                ("velocity_p", "lime", "Vp"),
                ("velocity_s", "seagreen", "Vs"),
                ("density", "lightseagreen", "Rho"),
            ):
                kernel = _kernel(operator, wave, parameter)
                if kernel is None or not np.any(np.isfinite(kernel)):
                    continue
                ax.plot(kernel/thk, depth_km, color=color, label=label)
                plotted = True
            ax.set_title(title)
            ax.set_xlabel("Sensitivity")
            ax.set_ylabel("Depth [km]")
            ax.grid(which='both')
            ax.invert_yaxis()
            if plotted:
                ax.legend()
            ax.set_ylim(5,0)
            return ax

        _plot_panel(1, phase, "rayleigh", f"Rayleigh Phase T={period:g}s")
        _plot_panel(2, group, "rayleigh", f"Rayleigh Group T={period:g}s")
        _plot_panel(3, ellipticity, "rayleigh", f"Rayleigh Ellipticity T={period:g}s")
        _plot_panel(4, phase, "love", f"Love Phase T={period:g}s")
        _plot_panel(5, group, "love", f"Love Group T={period:g}s")

        ax = fig.add_subplot(3, 3, 6)
        for parameter, color, label in (
                ("velocity_p", "lime", "Vp"),
                ("velocity_s", "seagreen", "Vs"),
                ("density", "lightseagreen", "Rho"),
            ):
            result = amplitude(period,mode=0,component=0,parameter=parameter)
            values = getattr(result, "kernel", None)
            values = np.asarray(values, float)
            ax.plot(values/thk, depth_km, color=color, label=label)

        ax.set_title(f'Rayleigh Z Amplitude T={period:g}s')
        ax.set_xlabel("Sensitivity")
        ax.set_ylabel("Depth [km]")
        ax.grid(which='both')
        ax.invert_yaxis()
        ax.legend()
        ax.set_ylim(5,0)

        ax = fig.add_subplot(3, 3, 7)
        for parameter, color, label in (
                ("velocity_p", "lime", "Vp"),
                ("velocity_s", "seagreen", "Vs"),
                ("density", "lightseagreen", "Rho"),
            ):
            result = amplitude(period,mode=0,component=1,parameter=parameter)
            values = getattr(result, "kernel", None)
            values = np.asarray(values, float)
            ax.plot(values/thk, depth_km, color=color, label=label)

        ax.set_title(f'Rayleigh H Amplitude T={period:g}s')
        ax.set_xlabel("Sensitivity")
        ax.set_ylabel("Depth [km]")
        ax.grid(which='both')
        ax.invert_yaxis()
        ax.legend()
        ax.set_ylim(5,0)

        ax = fig.add_subplot(3, 3, 8)
        for parameter, color, label in (
                ("velocity_p", "lime", "Vp"),
                ("velocity_s", "seagreen", "Vs"),
                ("density", "lightseagreen", "Rho"),
            ):
            try:
                result = amplitude(period,mode=0,component=2,parameter=parameter)
                values = getattr(result, "kernel", None)
                values = np.asarray(values, float)
                ax.plot(values/thk, depth_km, color=color, label=label)
            except DispersionError:
                break

        ax.set_title(f'Love Amplitude T={period:g}s')
        ax.set_xlabel("Sensitivity")
        ax.set_ylabel("Depth [km]")
        ax.grid(which='both')
        ax.invert_yaxis()
        ax.legend()
        ax.set_ylim(5,0)

        ax = fig.add_subplot(3, 3, 9)
        ax.plot(vp, depth_km, color='lime', ls='-', label='Vp')
        ax.plot(vs, depth_km, color='seagreen', ls='-', label='Vs')
        ax.set_xlabel('Velocity [km/s]', color='seagreen')
        ax.tick_params(axis='x', colors='seagreen')
        ax.grid(which='both')
        ax.set_ylabel('Depth [km]')
        ax.invert_yaxis()
        ax.legend()
        ax.set_ylim(5,0)
        ax_rho = ax.twiny()
        ax_rho.plot(rho, depth_km, color='lightseagreen', ls='-')
        ax_rho.set_xlabel('Density [g/cm3]', color='lightseagreen')
        ax_rho.tick_params(axis='x', colors='lightseagreen')
        ax_rho.set_xlim((0,4))
        ax.invert_yaxis()
        ax.legend()
        ax.set_ylim(5,0)
        ax.set_xlim(1.5,6)
        ax.grid(which='both')

        fig.savefig(str(outfile)+'.png',dpi=500)
        fig.savefig(str(outfile)+'.pdf',dpi=500)

    def plot_site_terms(self,nbind = 5,output_format = None):
        dss = self.xr_observed
        ds = self.xr_results
        run_name = ds.attrs['run_name']
        if output_format is not None:
            outfile = Path(f"{output_format.format(run_name)}site_terms_vs_period")
        else:
            outfile = self._configured_output_dir(run_name) / "site_terms_vs_period"
        outfile.parent.mkdir(parents=True, exist_ok=True)
        fig,axs = plt.subplots(2,sharex=True)
        dss = self.xr_observed
        ds = self.xr_results
        indexs = np.floor(np.linspace(0,dss.x.size-1,nbind))
        indexs = [int(i) for i in indexs]
        for ind in indexs:
            # if ind < 30: color = 'blue'
            # else: color = 'orange'
            color = 'orange'
            axs[0].scatter(dss.isel(x=ind).periods,dss.isel(x=ind).S_ray_vert,c=color,s=2,)#label=f'{ind}')
            axs[1].scatter(dss.isel(x=ind).periods,dss.isel(x=ind).S_ray_horz,c=color,s=2,)#label=f'{ind}')
        axs[0].plot(ds.isel(x=0).periods,ds.isel(x=0).S_ray_vert,label='hard rock')
        axs[0].plot(ds.isel(x=0).periods,ds.isel(x=-1).S_ray_vert,label='bassin')
        axs[1].plot(ds.isel(x=0).periods,ds.isel(x=0).S_ray_horz,label='hard rock')
        axs[1].plot(ds.isel(x=0).periods,ds.isel(x=-1).S_ray_horz,label='bassin')
        for ax in axs:
            ax.set_ylim(-2e-6,2E-5)
            ax.set_xlim(0,1.5)
            ax.legend()
        axs[0].set_ylabel('Vertical Site term')
        axs[-1].set_ylabel('Horizontal Site term')
        axs[-1].set_xlabel('Period (s)')
        fig.savefig(str(outfile)+'.png',dpi=500)
        fig.savefig(str(outfile)+'.pdf',dpi=500)
        return fig,axs

    def plot_amplifications(self,nbind = 5,output_format = None):
        dss = self.xr_observed
        ds = self.xr_results
        run_name = ds.attrs['run_name']
        if output_format is not None:
            outfile = Path(f"{output_format.format(run_name)}amplification_vs_period")
        else:
            outfile = self._configured_output_dir(run_name) / "amplification_vs_period"
        outfile.parent.mkdir(parents=True, exist_ok=True)
        fig,axs = plt.subplots(2)
        indexs = np.floor(np.linspace(0,dss.x.size-1,nbind))
        indexs = [int(i) for i in indexs]
        for ind in indexs:
            # if ind < 30: color = 'blue'
            # else: color = 'orange'
            color = 'orange'
            axs[0].scatter(dss.isel(x=ind).periods,dss.isel(x=ind).ampl_ray_v,c=color,s=5,)#label=f'{ind}',)
            axs[1].scatter(dss.isel(x=ind).periods,dss.isel(x=ind).ampl_ray_h,c=color,s=5,)#marker='^',label=f'{ind}',)
        axs[0].plot(ds.isel(x=0).periods,ds.isel(x=0).TR_vert,label='hard rock')
        axs[0].plot(ds.isel(x=0).periods,ds.isel(x=-1).TR_vert,label='Bassin')
        axs[1].plot(ds.isel(x=0).periods,ds.isel(x=0).TR_horz,label='hard rock')
        axs[1].plot(ds.isel(x=0).periods,ds.isel(x=-1).TR_horz,label='bassin')
        for ax in axs:
            ax.set_ylim(0.8,2)
            ax.set_xlim(0,1.5)
            ax.legend()
        axs[0].set_ylabel('Vertical amplification')
        axs[-1].set_ylabel('Horizontal amplification')
        axs[-1].set_xlabel('Period (s)')
        fig.tight_layout()
        fig.savefig(str(outfile)+'.png',dpi=500)
        fig.savefig(str(outfile)+'.pdf',dpi=500)
    
    def plot_vel_section(self,type='c',app=False,output_format = None):
        dsss = self.xr_merged
        run_name = self.run_name
        if output_format is not None:
            outfile = Path(f"{output_format.format(run_name)}velocity_period_section_ref{dsss.attrs['ref_site_indexX']}")
        else:
            outfile = self._configured_output_dir(run_name) / f"velocity_period_section_ref{dsss.attrs['ref_site_indexX']}"
        outfile.parent.mkdir(parents=True, exist_ok=True)
        fig,axs = plt.subplots(nrows=1,ncols=3,figsize=(12,4))
        if type == 'c': title = 'Phase velocity'
        elif type == 'U': title = 'Group velocity'
        fig.suptitle(title)

        ax = axs[0]
        ax.set_title(f'Observed {type}')

        key_obs = f'{type}_ray_obs'
        key_pred = f'{type}_ray_pred'

        if app:
            key_obs = f'{type}_ray_app_obs'
        
        cm = ax.pcolormesh(dsss.x,dsss.periods,dsss[key_obs].values.T,cmap='magma_r',vmin=2.5,vmax=3)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Period (sec)')
        fig.colorbar(cm,label=type)
        ax.invert_yaxis()

        ax = axs[1]
        ax.set_title(f'Predicted {type}')
        cm = ax.pcolormesh(dsss.x,dsss.periods,dsss[key_pred].values.T,cmap='magma_r',vmin=2.5,vmax=3)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Period (sec)')
        fig.colorbar(cm,label=type)
        ax.invert_yaxis()

        ax = axs[2]
        ax.set_title(f'Obs - pred {type}')
        cm = ax.pcolormesh(dsss.x,dsss.periods,dsss[key_obs].values.T-dsss[key_pred].values.T,cmap='PRGn',vmin=-.5,vmax=.5)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Period (sec)')
        fig.colorbar(cm,label='Diff')
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(str(outfile)+'.png',dpi=500)
        fig.savefig(str(outfile)+'.pdf',dpi=500)


    def plot_ell_section(self,output_format = None):
        dsss = self.xr_merged
        run_name = self.run_name
        if output_format is not None:
            outfile = Path(f"{output_format.format(run_name)}ellipticity_period_section_ref{dsss.attrs['ref_site_indexX']}")
        else:
            outfile = self._configured_output_dir(run_name) / f"ellipticity_period_section_ref{dsss.attrs['ref_site_indexX']}"
        outfile.parent.mkdir(parents=True, exist_ok=True)
        fig,axs = plt.subplots(nrows=1,ncols=3,figsize=(12,4))
        fig.suptitle(f'Ellipticity')

        ax = axs[0]
        ax.set_title('Observed ellipticity')
        
        cm = ax.pcolormesh(dsss.x,dsss.periods,dsss.ellip_ray_obs.values.T,cmap='bone',vmin=.5,vmax=1)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Period (sec)')
        fig.colorbar(cm,label='Ell')
        ax.invert_yaxis()

        ax = axs[1]
        ax.set_title(f'Predicted ellipticity')
        cm = ax.pcolormesh(dsss.x,dsss.periods,dsss.ellip_ray_pred.values.T,cmap='bone',vmin=.5,vmax=1)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Period (sec)')
        fig.colorbar(cm,label='Ell')
        ax.invert_yaxis()

        ax = axs[2]
        ax.set_title(f'Obs - pred ellipticity')
        cm = ax.pcolormesh(dsss.x,dsss.periods,dsss.ellip_ray_obs.values.T-dsss.ellip_ray_pred.values.T,cmap='PRGn',vmin=-.1,vmax=.1)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Period (sec)')
        fig.colorbar(cm,label='Ell')
        ax.invert_yaxis()
        fig.tight_layout()

        fig.savefig(str(outfile)+'.png',dpi=500)
        fig.savefig(str(outfile)+'.pdf',dpi=500)


    def plot_amplitude_section(self,output_format = None):
        dsss = self.xr_merged
        run_name = self.run_name
        if output_format is not None:
            outfile = Path(f"{output_format.format(run_name)}amplification_period_section_ref{dsss.attrs['ref_site_indexX']}")
        else:
            outfile = self._configured_output_dir(run_name) / f"amplification_period_section_ref{dsss.attrs['ref_site_indexX']}"
        outfile.parent.mkdir(parents=True, exist_ok=True)
        fig,axs = plt.subplots(nrows=2,ncols=3,figsize=(12,8))
        fig.suptitle(f'Amplification in respect to ref site at x= {self.x_m[dsss.attrs["ref_site_indexX"]]:1.0f}m')

        ax = axs[0,0]
        ax.set_title('Observed')
        cm = ax.pcolormesh(dsss.x,dsss.periods,dsss.ampl_ray_v_obs.values.T,cmap='bwr',vmin=0,vmax=2)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Period (sec)')
        fig.colorbar(cm,label='ampli vert')
        ax.invert_yaxis()

        ax = axs[0,1]
        ax.set_title('Predicted')
        cm = ax.pcolormesh(dsss.x,dsss.periods,dsss.ampl_ray_v_pred.values.T,cmap='bwr',vmin=0,vmax=2)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Period (sec)')
        fig.colorbar(cm,label='ampli vert')
        ax.invert_yaxis()
    
        ax = axs[0,2]
        ax.set_title('Obs - pred')
        cm = ax.pcolormesh(dsss.x,dsss.periods,dsss.ampl_ray_v_obs.values.T-dsss.ampl_ray_v_pred.values.T,cmap='PRGn',vmin=-.25,vmax=.25)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Period (sec)')
        fig.colorbar(cm,label='Diff')
        ax.invert_yaxis()

        ############

        ax = axs[1,0]
        ax.set_title('Observed')
        cm = ax.pcolormesh(dsss.x,dsss.periods,dsss.ampl_ray_h_obs.values.T,cmap='bwr',vmin=0,vmax=2)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Period (sec)')
        fig.colorbar(cm,label='ampli horz')
        ax.invert_yaxis()

        ax = axs[1,1]
        ax.set_title('Observed')
        cm = ax.pcolormesh(dsss.x,dsss.periods,dsss.ampl_ray_h_pred.values.T,cmap='bwr',vmin=0,vmax=2)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Period (sec)')
        fig.colorbar(cm,label='ampli horz')
        ax.invert_yaxis()

        ax = axs[1,2]
        ax.set_title('Obs - pred')
        cm = ax.pcolormesh(dsss.x,dsss.periods,dsss.ampl_ray_h_obs.values.T-dsss.ampl_ray_h_pred.values.T,cmap='PRGn',vmin=-.25,vmax=.25)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Period (sec)')
        fig.colorbar(cm,label='Diff')
        ax.invert_yaxis()

        fig.tight_layout()
        fig.savefig(str(outfile)+'.png',dpi=500)
        fig.savefig(str(outfile)+'.pdf',dpi=500)

    def plot_attrs(self,st,indX,no_ampl=False):
        ds = self.xr_results
        ind_xr = np.searchsorted(ds.x.values,st[indX].stats.distance + st.xsource)
        ds = ds.isel(x=ind_xr)
        dss = self.xr_observed.isel(x=ind_xr)
        fig, ax = plt.subplots(figsize=(8,4))
        axs = list()
        fig.subplots_adjust(right=0.75)
        fig.suptitle(f'Source-receiver: {(st[indX].stats.distance)/1000:0.01f}km_{self.run_name}')

        ax.plot(
            dss.periods,dss.U_ray,
            'xb', ms=6,mew=1.5,label='U',)
        ax.plot(
            dss.periods,dss.c_ray,
            '+r', ms=6,mew=1.5,label='c',)
        if indX < 0: indX = len(st) - indX
        ax.plot(ds.U_ray.periods,ds.U_ray.values,'b-')
        ax.plot(ds.c_ray.periods,ds.c_ray.values,'r-')

        ax.legend()
        ax.set_ylim(1,3)
        # ax.set_xlim(0,1.5)
        ax.set_xlabel('Period (s)')
        ax.set_ylabel('Velocity (km/s)')
        axs.append(ax)

        if no_ampl:
            pass
        else:
            ax_ampl = ax.twinx()
            ax_ampl.plot(
                dss.periods,dss.ampl_ray_h,
                '^g', ms=6,mew=1.5,label='_Amplification horz Rayleigh',)
            ax_ampl.plot(ds.periods,ds.ampl_ray_h,'g:',label='_Amplification horz Rayleigh')
            ax_ampl.set_ylabel('Amplification horz Rayleigh',color='g')
            # ax_ampl.legend()
            # ax_ampl.set_xlim(0,2)
            axs.append(ax_ampl)

        ax_ell = ax.twinx()
        ax_ell.spines["right"].set_position(("axes", 1.2))
        ax_ell.set_frame_on(True)
        ax_ell.patch.set_visible(False)
        for sp in ax_ell.spines.values():
            sp.set_visible(False)
        ax_ell.spines["right"].set_visible(True)

        ax_ell.plot(ds.ellip_ray.periods,ds.ellip_ray.values,'C1-')
        plt.plot(dss.periods,dss.ellip_ray,
            '.C1', ms=6,mew=1.5,label='Ellipticity',)
        # ax_ell.scatter(1/f,np.abs(HoverV_fft),marker='.')
        ax_ell.set_ylim(0,2)
        ax_ell.set_ylabel('ellipticity',color='C1')
        ax_ell.yaxis.label.set_color('C1')
        ax_ell.tick_params(axis='y', colors='C1')
        axs.append(ax_ell)
        return fig,axs


class SurfaceWave1DAnalyzer:
    """Compute 1-D semi-analytical Rayleigh and Love responses with DISBA."""

    def __init__(
        self,
        periods: Sequence[float],
        *,
        vs_floor_kms: float = 0.0,
        resample_dz_km: Optional[float] = None,
        skip_love_if_no_guide: bool = True,
    ):
        self.periods = np.asarray(periods, float)
        self.vs_floor_kms = vs_floor_kms
        self.resample_dz_km = resample_dz_km
        self.skip_love_if_no_guide = skip_love_if_no_guide

    @classmethod
    def from_frequency_range(
        cls,
        fmin: float,
        fmax: float,
        nfreq: int,
        *,
        log_spacing: bool = False,
        vs_floor_kms: float = 0.0,
        resample_dz_km: Optional[float] = None,
        skip_love_if_no_guide: bool = True,
    ) -> "SurfaceWave1DAnalyzer":
        freq = np.logspace(np.log10(fmin), np.log10(fmax), nfreq) if log_spacing else np.linspace(fmin, fmax, nfreq)
        return cls(1.0 / freq, vs_floor_kms=vs_floor_kms, resample_dz_km=resample_dz_km, skip_love_if_no_guide=skip_love_if_no_guide)

    def analyze_column(
        self,
        model: LayeredModel,
        *,
        reference_rayleigh: ModalResult,
        reference_love: ModalResult,
    ) -> ColumnTransferResult:
        rayleigh = self.compute_modal_response(model, wave="rayleigh")
        love = self.compute_modal_response(model, wave="love")

        tr_v = self.transfer_function(rayleigh, reference_rayleigh, component="vertical")
        tr_h = self.transfer_function(rayleigh, reference_rayleigh, component="horizontal")
        tl = self.transfer_function(love, reference_love, component="transverse")

        srv = self.site_term(rayleigh, component="vertical")
        srh = self.site_term(rayleigh, component="horizontal")
        sl = self.site_term(love, component="transverse")

        assert self.periods.size == rayleigh.periods.size
        assert self.periods.size == rayleigh.phase_velocity.size
        assert self.periods.size == rayleigh.group_velocity.size
        assert self.periods.size == rayleigh.integral.size
        assert self.periods.size == rayleigh.surface_horizontal.size
        assert self.periods.size == rayleigh.surface_vertical.size
        assert self.periods.size == rayleigh.ellipticity.size
        assert self.periods.size == love.periods.size 
        assert self.periods.size == love.phase_velocity.size
        assert self.periods.size == love.group_velocity.size
        assert self.periods.size == love.integral.size
        assert self.periods.size == love.surface_transverse.size
        assert self.periods.size == tr_v.size
        assert self.periods.size == tr_h.size
        assert self.periods.size == tl.size
        assert self.periods.size == srv.size
        assert self.periods.size == srh.size
        assert self.periods.size == sl.size

        return ColumnTransferResult(
            periods=self.periods,
            rayleigh=rayleigh,
            love=love,
            transfer_rayleigh_vertical=tr_v,
            transfer_rayleigh_horizontal=tr_h,
            transfer_love=tl,
            site_term_rayleigh_vertical=srv,
            site_term_rayleigh_horizontal=srh,
            site_term_love=sl,
        )
    
    def sensibility_column(self,
                           model: LayeredModel,):
        thk = np.asarray(model.thickness_km, float)
        vp = np.asarray(model.vp_kms, float)
        vs = np.asarray(model.vs_kms, float)
        rho = np.asarray(model.rho_gcc, float)

        velocity_model = (thk,vp,vs,rho)
        ps = PhaseSensitivity(*velocity_model)
        gs = GroupSensitivity(*velocity_model)
        es = EllipticitySensitivity(*velocity_model)

        return gs,ps,es

    def compute_reference(self, model: LayeredModel) -> Tuple[ModalResult, ModalResult]:
        return self.compute_modal_response(model, wave="rayleigh"), self.compute_modal_response(model, wave="love")

    @staticmethod
    def _align_to_periods(periods: np.ndarray, result_periods: np.ndarray, values: np.ndarray) -> np.ndarray:
        aligned = np.full(periods.size, np.nan, float)
        result_periods = np.asarray(result_periods, float)
        values = np.asarray(values, float)

        for period, value in zip(result_periods, values):
            matches = np.where(np.isclose(periods, period, rtol=1e-8, atol=1e-12))[0]
            if matches.size:
                aligned[matches[0]] = value

        return aligned

    def compute_modal_response(self, model: LayeredModel, *, wave: str, half_inf: bool = False,dc : float = 0.001) -> ModalResult:
        """Compute dispersion, eigenfunction amplitudes, and modal integrals.

        DISBA gives phase/group dispersion and eigenfunctions for a single
        layered model. The returned integral is the depth integral used in the
        energy-flux normalization of amplitudes: Rayleigh uses ``ur**2+uz**2``,
        Love uses ``uu**2``. Densities are converted from g/cm3 to kg/m3 and
        depths from km to m inside the integral.
        """
        thk = np.asarray(model.thickness_km, float)
        vp = np.asarray(model.vp_kms, float)
        vs = np.asarray(model.vs_kms, float)
        rho = np.asarray(model.rho_gcc, float)
        periods = self.periods

        if half_inf:
            # thk[-1] = np.inf
            thk[-1] = 100

        if self.vs_floor_kms > 0.0:
            vs = np.maximum(vs, self.vs_floor_kms)

        if wave == "love" and self.skip_love_if_no_guide and not self.has_love_waveguide(vs):
            warnings.warn('No Love wave guide detected, returning NaNs.')
            return self._nan_modal_result(wave)

        pd = PhaseDispersion(thk, vp, vs, rho, dc=dc)
        gd = GroupDispersion(thk, vp, vs, rho, dc=dc)
        ef = EigenFunction(thk, vp, vs, rho)
        ell = Ellipticity(thk, vp, vs, rho) if wave == "rayleigh" else None
        thk = gd.thickness
        depth = np.cumsum(thk) - thk/2
        rho = gd.density

        if self.resample_dz_km:
            # Thin layers can make the eigenfunction normalization noisy. A
            # fixed dz smooths the numerical quadrature without changing the
            # long-period physics too much.
            for operator in (gd, pd, ef):
                operator.resample(self.resample_dz_km)
            if ell is not None:
                ell.resample(self.resample_dz_km)
            thk = gd.thickness
            depth = np.cumsum(thk) - thk/2
            rho = gd.density

        try:
            phase_curve = pd(periods, mode=0, wave=wave)
            group_curve = gd(periods, mode=0, wave=wave)
            phase_velocity = self._align_to_periods(periods, phase_curve.period, phase_curve.velocity)
            group_velocity = self._align_to_periods(periods, group_curve.period, group_curve.velocity)
        except DispersionError:
            if half_inf:
                warnings.warn(f'Dispersion was not compute for {wave} waves in deeper model, returning NaNs.')
                print(thk.shape)
                print(thk)
                print(vp.shape)
                print(vp)
                return self._nan_modal_result(wave)
            else:
                warnings.warn(f'Dispersion was not compute for {wave} waves, trying expanding to half infinite space.')
                return self.compute_modal_response(model, wave=wave, half_inf=True,dc=dc/2)

        integral = np.full(periods.size, np.nan, float)

        if wave == "rayleigh":
            surface_horizontal = np.full(periods.size, np.nan, float)
            surface_vertical = np.full(periods.size, np.nan, float)
            try:
                if ell is not None:
                    ell_curve = ell(periods, mode=0)
                    ellipticity = self._align_to_periods(periods, ell_curve.period, ell_curve.ellipticity)
                else:
                    ellipticity = np.full(periods.size, np.nan, float)
            except Exception:
                warnings.warn(f'Ellipticity was not compute for {wave} waves, returning NaNs.')
                ellipticity = np.full(periods.size, np.nan, float)

            for i, period in enumerate(periods):
                try:
                    eigen = ef(period, mode=0, wave="rayleigh")
                    try:
                        # I0_R = integral rho(z) * (ur(z)^2 + uz(z)^2) dz.
                        integral[i] = float(np.trapezoid(rho*1E+3 * (eigen.ur ** 2 + eigen.uz ** 2), depth*1E+3))
                    except AttributeError:  # pragma: no cover
                        integral[i] = float(np.trapz(rho*1E+3 * (eigen.ur ** 2 + eigen.uz ** 2), depth*1E+3))
                    surface_horizontal[i] = eigen.ur[0]
                    surface_vertical[i] = eigen.uz[0]
                except DispersionError:
                    warnings.warn(f'Dispersion was not compute for {wave} waves, returning NaNs.')
                    pass

            return ModalResult(
                periods=periods,
                phase_velocity=phase_velocity,
                group_velocity=group_velocity,
                integral=integral,
                surface_horizontal=surface_horizontal,
                surface_vertical=surface_vertical,
                ellipticity=ellipticity,
            )

        surface_transverse = np.full(periods.size, np.nan, float)
        for i, period in enumerate(periods):
            try:
                eigen = ef(period, mode=0, wave="love")
                try:
                    # I0_L = integral rho(z) * uu(z)^2 dz.
                    integral[i] = float(np.trapezoid(rho*1E+3 * eigen.uu ** 2, depth*1E+3))
                except AttributeError:  # pragma: no cover
                    integral[i] = float(np.trapz(rho*1E+3 * eigen.uu ** 2, depth*1E+3))
                surface_transverse[i] = eigen.uu[0]
            except DispersionError:
                pass

        return ModalResult(
            periods=periods,
            phase_velocity=phase_velocity,
            group_velocity=group_velocity,
            integral=integral,
            surface_transverse=surface_transverse,
        )

    def transfer_function(self, site: ModalResult, reference: ModalResult, *, component: str) -> np.ndarray:
        """Reference/site transfer function with physical normalization."""
        site_amp = self._surface_component(site, component)
        ref_amp = self._surface_component(reference, component)
        with np.errstate(divide="ignore", invalid="ignore"):
            tf = site_amp / ref_amp  * np.sqrt(reference.group_velocity * reference.integral / (site.group_velocity * site.integral))
        tf[~np.isfinite(tf)] = np.nan
        return tf

    def site_term(self, modal: ModalResult, *, component: str) -> np.ndarray:
        amp = self._surface_component(modal, component)
        with np.errstate(divide="ignore", invalid="ignore"):
            site_term = amp / np.sqrt(modal.integral*modal.group_velocity*1E+3)
        site_term[~np.isfinite(site_term)] = np.nan
        return site_term

    @staticmethod
    def has_love_waveguide(vs_kms: np.ndarray, frac_tol: float = 0.01) -> bool:
        values = np.asarray(vs_kms, float)
        values = values[np.isfinite(values)]
        if values.size < 2:
            return False
        vmax = np.nanmax(values)
        vmin = np.nanmin(values)
        if vmax <= 0.0 or (vmax - vmin) / vmax < frac_tol:
            return False
        return np.nanmax(values[1:]) > values[0] * (1.0 + 0.5 * frac_tol)

    def save_column_result(self, result: ColumnTransferResult, path: str | os.PathLike[str]) -> Path:
        payload = {
            "periods": result.periods,
            "c_ray": result.rayleigh.phase_velocity,
            "U_ray": result.rayleigh.group_velocity,
            "I0_ray": result.rayleigh.integral,
            "u0_h": result.rayleigh.surface_horizontal,
            "u0_v": result.rayleigh.surface_vertical,
            "ellip_ray": result.rayleigh.ellipticity,
            "TR_vert": result.transfer_rayleigh_vertical,
            "TR_horz": result.transfer_rayleigh_horizontal,
            "S_ray_vert": result.site_term_rayleigh_vertical,
            "S_ray_horz": result.site_term_rayleigh_horizontal,
            "c_lov": result.love.phase_velocity,
            "U_lov": result.love.group_velocity,
            "I0_lov": result.love.integral,
            "u0_t": result.love.surface_transverse,
            "TL": result.transfer_love,
            "S_love": result.site_term_love,
        }
        np.savez_compressed(path, **payload)
        return path
    
    @staticmethod
    def _surface_component(modal: ModalResult, component: str) -> np.ndarray:
        if component == "vertical":
            if modal.surface_vertical is None:
                raise ValueError("Vertical component requested for a mode without vertical displacement")
            return modal.surface_vertical
        if component == "horizontal":
            if modal.surface_horizontal is None:
                raise ValueError("Horizontal component requested for a mode without horizontal displacement")
            return modal.surface_horizontal
        if component == "transverse":
            if modal.surface_transverse is None:
                raise ValueError("Transverse component requested for a mode without transverse displacement")
            return modal.surface_transverse
        raise ValueError(f"Unknown component: {component}")


    def _nan_modal_result(self, wave: str) -> ModalResult:
        nan = np.full(self.periods.size, np.nan, float)
        if wave == "rayleigh":
            return ModalResult(
                periods=self.periods,
                phase_velocity=nan,
                group_velocity=nan,
                integral=nan,
                surface_horizontal=nan,
                surface_vertical=nan,
                ellipticity=nan,
            )
        return ModalResult(
            periods=self.periods,
            phase_velocity=nan,
            group_velocity=nan,
            integral=nan,
            surface_transverse=nan,
        )


__all__ = [
    "ColumnTransferResult",
    "LayeredModel",
    "ModalResult",
    "Specfem2DSection",
    "SurfaceWave1DAnalyzer",
]
