"""Small FTAN diagnostic helper for individual synthetic traces.

The production attribute extraction uses the bundled AFTAN implementation in
``synthetic_stream.stream_synth``. This class is useful when debugging one
trace by hand: it applies a Gaussian filter bank, stores the time-frequency
matrix, and plots envelope maxima as a quick group-velocity diagnostic.
"""

import obspy as obs
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

from aftan import pyaftan as aftan


class ftan_synth():
    """Manual Gaussian-filter FTAN view of a single ObsPy trace."""

    def __init__(self, tr, decim=1, sec_pad_before=2.5, sec_pad_after=30):
        """Copy, optionally decimate, and zero-pad a trace before FFT filtering."""
        self.decim = decim
        self.fs = tr.stats.sampling_rate / self.decim
        self.dt = 1 / self.fs
        self.d_to_source_km = float(tr.stats.sac.dist)
        self.trace = tr.copy().data[::self.decim]
        self.npts_data = len(self.trace)

        pad_before = np.zeros(int(sec_pad_before * self.fs))
        pad_after = np.zeros(int(sec_pad_after * self.fs))
        self.N_pad_b = len(pad_before)
        self.N_pad_a = len(pad_after)
        self.x = np.concatenate((pad_before, self.trace, pad_after))
        self.nfft = len(self.x)
        self.x_tilde = np.fft.fft(self.x)
        self.analytical = hilbert(self.x)
        self.hilbert = np.imag(self.analytical)
        self.phase = np.angle(self.analytical)
        self.envelope = np.abs(self.analytical)
        self.frq = np.fft.fftfreq(self.nfft, d=self.dt)
        self.omega = 2 * np.pi * self.frq
        self.t = np.arange(self.nfft) * self.dt

    def gaussian_filter(self, freq0, std_scale=50):
        """Frequency-domain Gaussian centered on ``freq0``.

        The bandwidth is controlled by ``std_scale`` through
        ``beta = omega0 / sqrt(std_scale)``. Larger values make the filter
        narrower in frequency and broader in time.
        """
        omega0 = 2 * np.pi * freq0
        beta = omega0 / np.sqrt(std_scale)
        prefix = 1 / (np.sqrt(2 * np.pi) * beta)
        return prefix * np.exp(-(self.omega - omega0) ** 2 / (2 * beta ** 2))

    def apply_gauss_filter(self, freq0, keep_in_memory=True):
        gauss = self.gaussian_filter(freq0)
        if keep_in_memory:
            if not hasattr(self, 'gauss'):
                self.gauss = {}
            self.gauss[freq0] = gauss
        filtered = np.fft.ifft(gauss * self.x_tilde)
        if keep_in_memory:
            if not hasattr(self, 'filtered'):
                self.filtered = {}
            self.filtered[freq0] = filtered
        return filtered

    def compute_ftan(self, frq_vect, multipro=None):
        """Build the filter bank and estimate group velocity from envelope peaks."""
        self.frequency_bands = np.asarray(frq_vect, dtype=float)
        if multipro:
            raise NotImplementedError('Multiprocessing is not implemented yet, please choose multipro=None')

        ftan_list = [self.apply_gauss_filter(freq0) for freq0 in self.frequency_bands]
        self.ftan = np.array(ftan_list)
        self.ftan_envelope = np.abs(self.ftan)
        self.arrival_index_of_freq = np.argmax(self.ftan_envelope, axis=1)
        self.arrival_time_of_freq = self.t[self.arrival_index_of_freq]
        self.freq_idx_of_arrival_time = np.argmax(self.ftan_envelope, axis=0)
        self.freq_of_arrivalT = self.frequency_bands[self.freq_idx_of_arrival_time]
        self.group_vel = np.divide(
            self.d_to_source_km,
            self.arrival_time_of_freq,
            out=np.full_like(self.arrival_time_of_freq, np.nan),
            where=self.arrival_time_of_freq > 0,
        )
        return self.ftan

    def plot_control_fft(self):
        fig = plt.figure(figsize=(12, 6))
        plt.subplot(121)
        plt.stem(self.frq, np.abs(self.x_tilde), 'b', markerfmt=' ', basefmt='-b')
        plt.xlim(0, 10)
        plt.subplot(122)
        plt.plot(self.t, np.real(np.fft.ifft(self.x_tilde)), 'r')
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.tight_layout()
        plt.show()
        return fig

    def plot_filter_bank(self):
        fig = plt.figure(figsize=(14, 5))
        positive = self.frq > 0
        for freq0, gauss in self.gauss.items():
            plt.semilogx(1 / self.frq[positive], gauss[positive], label=f'{freq0:0.02f} Hz')
        plt.xlim(0.04, 25)
        plt.legend(ncol=2)
        plt.xlabel('Periods [s]')
        plt.ylabel('Filter amplitude')
        return fig

    def plot_dispersion(self, gain=5E+6,normalise='trace', mode='waveforms', xlim=None, ylim=None, logy=False):
        if mode == 'waveforms':
            fig = plt.figure(figsize=(14, 6))

            traces = [np.real(self.ftan[i, :]) for i in range(len(self.frequency_bands))]
            env = [self.ftan_envelope[i, :] for i in range(len(self.frequency_bands))]
            if normalise=='none':
                coef = gain
            elif normalise=='trace':
                coef = 1
                traces = [tr/tr.max() for tr in traces]
                env = [tr/tr.max() for tr in env]
            elif normalise=='stream':
                coef = 1/np.max(traces)
            else: raise ValueError(f'Unrecognised normalise mode: {normalise}.')

            for i, freq0 in enumerate(self.frequency_bands):
                plt.plot(self.t, traces[i] * coef + freq0, 'k-', lw=.5)
                plt.plot(self.t, env[i] * coef + freq0, 'r--', lw=.5)
                if xlim:
                    arg_xmin = np.argmin(np.abs(self.t-xlim[0]))
                    arg_xmax = np.argmin(np.abs(self.t-xlim[1]))
                    arg_EnvMax = arg_xmin + np.argmax(self.ftan_envelope[i, arg_xmin:arg_xmax])
                    plt.scatter(self.t[arg_EnvMax],self.ftan_envelope[i,arg_EnvMax]* coef + freq0, marker='*', c='r')
            plt.xlabel('Time [s]')
            plt.ylabel('Frequency [Hz]')
        elif mode == 'mat':
            fig = plt.figure(figsize=(14, 6))
            plt.subplot(121)
            plt.pcolormesh(self.t, self.frequency_bands, self.ftan_envelope, shading='auto', cmap='cividis')
            plt.colorbar(label='Envelope amplitude')
            plt.xlabel('Time [s]')
            plt.ylabel('Frequency [Hz]')
            if isinstance(xlim, tuple):
                plt.xlim(xlim[0], xlim[1])
            if isinstance(ylim, tuple):
                plt.ylim(ylim[0], ylim[1])
            if logy:
                plt.yscale('log')
            plt.subplot(122)
            plt.pcolormesh(self.t, self.frequency_bands, np.angle(self.ftan), shading='auto', cmap='hsv')
            plt.colorbar(label='Phase [rad]')
            plt.xlabel('Time [s]')
            plt.ylabel('Frequency [Hz]')
        else:
            raise ValueError(f'Unrecognised plotting mode: {mode}')

        if isinstance(xlim, tuple):
            plt.xlim(xlim[0], xlim[1])
        if isinstance(ylim, tuple):
            plt.ylim(ylim[0], ylim[1])
        if logy:
            plt.yscale('log')
        plt.show()
        return fig

    def plot_ftan(self, env=True, xlim=None, show=True, ylim=(1.5, 5.0),coef_colorbar=.75, **kwargs):
        fig = plt.figure(figsize=(14, 6))
        amplitude = np.abs(hilbert(self.ftan_envelope.T[1:, :])) if env else self.ftan_envelope.T[1:, :]
        plt.subplot(121)
        plt.pcolormesh(1 / self.frequency_bands, self.d_to_source_km/self.t[1:], amplitude, shading='None', cmap='magma',
                       vmin=0,vmax=coef_colorbar*np.max(amplitude),**kwargs)
        plt.colorbar(label='Envelope amplitude' if env else 'Amplitude')
        plt.xscale('log')
        plt.xlabel('Periods [s]')
        plt.ylabel('Group velocity [km/s]')
        if isinstance(ylim, tuple):
            plt.ylim(*ylim)
        if isinstance(xlim, tuple):
            plt.xlim(*xlim)

        plt.subplot(122)
        plt.pcolormesh(1 / self.frequency_bands, self.d_to_source_km/self.t[1:], np.angle(self.ftan.T)[1:, :], shading='None', cmap='hsv', **kwargs)
        plt.colorbar(label='Phase [rad]')
        plt.xscale('log')
        plt.xlabel('Periods [s]')
        plt.ylabel('Group velocity [km/s]')
        if isinstance(ylim, tuple):
            plt.ylim(*ylim)
        if isinstance(xlim, tuple):
            plt.xlim(*xlim)
        if show: plt.show()
        else: return fig


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Create synthetic trace from aftan trace.")
    parser.add_argument("trace", type=aftan.aftantrace, help="Specfem2d run name, should be at the correct path")
    # optional
    parser.add_argument("--decim",default=1, type=int, help="Decimation factor")

    args = parser.parse_args()
    st = ftan_synth(tr,decim=args.decim,sec_pad_before=0, sec_pad_after=0)
    st.write(args.outfile)
