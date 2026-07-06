"""pyprop8 reference synthetics for simple 1-D validation runs.

This module is optional. It generates synthetics from the same 1-D reference
column used by the DISBA predictions, so it is useful for checking whether a
strange measurement comes from SPECFEM setup, AFTAN picking, source spectrum, or
the theoretical 1-D prediction.
"""

import pyprop8 as pp
from pyprop8.utils import rtf2xyz, make_moment_tensor,stf_trapezoidal, stf_ricker
import numpy as np
import matplotlib.pyplot as plt
import obspy as obs
import pandas as pd
from aftan import pyaftan as aftan
from SWanalyz.config import output_directory

class pyprop_generator():
    """Generate and cache pyprop8 seismograms on the SPECFEM receiver line."""

    def __init__(self,run_name,model_section,st_specfem,nt,dt,source_central_freq,
                 source_type='ricker',force_update=False,output_root=None):
        self.run_name = run_name
        self.run_dir = output_directory(run_name, root=output_root)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.stream_path = self.run_dir / "pyprop8.stream.mseed"
        self.station_path = self.run_dir / "pyprop8.station_X_Y.csv"
        self.model = self._init_model(model_section)
        self.receivers = self._init_station(st_specfem)
        self.source, self.source_spectrum = self._init_source(st_specfem,source_central_freq,source_type)
        self._compute(nt,dt,force_update=force_update)
        self._make_stream(st_specfem,force_update=force_update)

    @staticmethod
    def _init_model(sect):
        """Use the first SPECFEM column as a horizontally layered reference."""
        model = sect.build_layered_model(0,0)
        model_array = np.vstack((model.thickness_km,model.vp_kms,model.vs_kms,model.rho_gcc))
        model_array = model_array.T
        model_array[-1,0] = np.inf
        return pp.LayeredStructureModel(model_array)
    
    @staticmethod
    def _init_station(st):
        N_station = len(st.pos_sta)
        stations_xy = np.zeros((N_station,2))
        stations_xy[:,0] = [st.xsource/1000+tr.stats.distance/1000 for tr in st]
        return pp.ListOfReceivers(*stations_xy.T,depth=0) 
    
    @staticmethod
    def _init_source(st,source_central_freq,source_type='ricker'):
        """Convert the SPECFEM moment tensor/source position to pyprop8 units."""
        f0 = source_central_freq
        mxx = st.source_params['Mxx']
        mzz = st.source_params['Mzz']
        myy = 0
        mxy = 0
        mxz = st.source_params['Mxz']
        myz = 0
        mt_xyz = np.array([ [mxx,mxy,mxz],
                            [mxy,myy,myz],
                            [mxz,myz,mzz]])

        point_force = np.zeros([3,1])
        source_x = st.xsource/1000
        source_y = 0
        source_depth = (st.height - st.zsource)/1000

        # SPECFEM and pyprop8 do not share an exact time origin here; plots
        # later align the traces by cross-correlation when needed.
        time = st.source_t[0] # The time origin is arbitrary, so we assume that it coincides with the event time.
        if source_type == 'ricker':
            source_spectrum = lambda w: w**2/2/np.pi**(2.5)/f0**3 * np.exp(-w**2/4/np.pi**2/f0**2)
        else: raise NotImplementedError('Source_type = "ricker" is the only supported choice at the moment.')
        return pp.PointSource(source_x,source_y,source_depth,mt_xyz,point_force,time), source_spectrum
    
    def _compute(self,nt,dt,kmin=0.01,kmax=50.0,nk=2500,force_update=False):
        """Run pyprop8 unless the cached MiniSEED file already exists."""
        if not self.stream_path.exists() or force_update:
            time, seismograms = pp.compute_seismograms(
                self.model, self.source, self.receivers, nt, dt,
                source_time_function=self.source_spectrum,
                xyz=True,
                pad_frac=2.0,
                alpha=0.05,
                stencil_kwargs={"kmin": kmin, "kmax": kmax, "nk": nk},
            )
            self.time = time
            self.dt = dt
            self.seismograms = seismograms
        pass

    def _make_stream(self,st_specfem,force_update=False):
        if not self.stream_path.exists() or force_update:
            pyprop_st = obs.Stream()

            comps = ['X','Y','Z']

            for i in range(self.seismograms.shape[0]):
                pos = self.receivers.xx[i]
                dist =  pos - self.source.x
                sac = {
                    'b': float(self.time[0]),
                    'e': float(self.time[-1]),
                    'dist': dist,
                }
                for j in range(self.seismograms.shape[1]):
                    channel = comps[j]
                    stats = {
                        'sampling_rate': 1/self.dt,
                        'delta': self.dt,
                        'npts': len(self.time),
                        'network': 'PyPr',
                        'station': f'S{i+1:04}',
                        'location':f'{dist:.6f}',
                        'channel': channel,
                        'sac': sac,
                        'distance': dist*1E+3,
                    }
                    pyprop_st += aftan.aftantrace(data=self.seismograms[i,j,:],header=stats)

            pyprop_st.write(str(self.stream_path))
            df = pd.DataFrame(np.hstack(self.receivers.as_xy()),index=[f'S{i+1:04}' for i in range(self.seismograms.shape[0])],columns=('x','y'))
            df['dist'] = df.x - st_specfem.xsource/1000
            df.to_csv(self.station_path,index_label='station')
        else : 
            station_x_y = pd.read_csv(self.station_path)
            pyprop_st = obs.read(str(self.stream_path))
            for i,tr in enumerate(pyprop_st): 
                d = station_x_y[station_x_y.station==tr.stats.station].dist.values[0]
                tr.stats.distance = d
                sac = {
                    'b': float(tr.times()[0]),
                    'e': float(tr.times()[-1]),
                    'dist': d,
                }
                tr.stats.sac = sac
                pyprop_st[i] = aftan.aftantrace(data=tr.data,header=tr.stats)
        self.stream = pyprop_st
        pass

    ##############
    # PLOT METHODS
    ##############

    def plot_spectrum_validation(self,st):
        '''
        st in the reference specfem stream
        '''
        w = np.arange(-20*2*np.pi,20*2*np.pi,1/st.fs_source)
        plt.plot(w/2/np.pi,self.source_spectrum(w),'b-.')
        plt.twinx()
        z_tilde = np.fft.fft(st.source_z)
        z_tilde = np.fft.fftshift(z_tilde)
        f = np.fft.fftshift(np.fft.fftfreq(n=len(z_tilde),d=1/st.fs_source))
        plt.plot(f,np.abs(z_tilde),'r--')
        plt.xlim(-20,20)
        pass

    def plot_map(self):
        fig = plt.figure(figsize=(6,2))
        ax = fig.add_subplot(111)
        ax.plot(*self.receivers.as_xy(),marker='^',lw=0)
        ax.plot([self.source.x],[self.source.y],marker='*',markersize=10)
        for i in range(0,self.receivers.nr,5):
            ax.text(self.receivers.as_xy()[0][i],self.receivers.as_xy()[1][i],"%i"%(i+1),verticalalignment='bottom',horizontalalignment='left')
        ax.set_xlim(self.source.x-1,self.receivers.as_xy()[0][-1]+1)
        yl = 0.000025
        ax.set_ylim(-yl,yl)
        ax.set_xticks([-25,0,25])
        ax.set_yticks([-yl,0,yl])
        ax.set_xlabel("West-East")
        ax.set_ylabel("South-North")
        pass
