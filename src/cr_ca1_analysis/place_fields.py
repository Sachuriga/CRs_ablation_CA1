"""Measures on place fields: theta phase precession, and firing inside and outside the field.

Parts of this module, in this order:

    corr_cc                               functions
    core                                  functions
    phase_precession_bandpass_extended    step phase_precession_bandpass_extended
    visualize_precession                  step visualize_precession
    compute_infield_outfield              step compute_infield_outfield

A step is run with ``python -m cr_ca1_analysis.place_fields <step>``; without a step the steps are listed.
Importing the module runs nothing.
"""
from cr_ca1_analysis import paths


# ================================================================================================
# corr_cc
# ================================================================================================
import numpy as np
import numpy as np
from scipy.stats import norm


def corr_cc(alpha, beta):
	'''computes circular correlation coefficient

	input:
	alpha	sample of angles in radians
	beta	sample of angles in radians

	output:
	rho		correlation coefficient
	pval	significance probability

	references:
	Topics in circular statistics, S.R. Jammalamadaka et al., p. 176

	PHB 3/19/2006 2:02PM

	copyright (c) 2006 philipp berens
	berens@tuebingen.mpg.de - www.kyb.mpg.de/~berens
	distributed under GPL with no liability
	http://www.gnu.org/copyleft/gpl.html
	'''

	n = len(alpha)
	alpha_bar = np.mean(alpha)
	beta_bar = np.mean(beta)

	num = sum(np.sin(alpha - alpha_bar) * np.sin(beta - beta_bar))
	den = np.sqrt(sum(np.sin(alpha - alpha_bar)**2) * sum(np.sin(beta - beta_bar)**2))

	rho = num / den	# correlation coefficient

	l20 = np.mean(np.sin(alpha - alpha_bar)**2)
	l02 = np.mean(np.sin(beta - beta_bar)**2)
	l22 = np.mean((np.sin(alpha - alpha_bar)**2) * (np.sin(beta - beta_bar)**2))

	ts = np.sqrt((n * l20 * l02) / l22) * rho
	pval = 2 * (1 - norm.cdf(abs(ts)))

	return rho, pval, ts


def corr_cc_uniform(a, b):
	'''computes a  circular correlation coefficient
	according to Jammmalamadaka 2001, page 177, equation 8.2.4, which
	can deal with uniform distributions of a or b.
	This function is equivalent to circCorrJammalamadaka2.m

	 Input
	 a	angles (samples)
	 b	angles (samples)

	 Output
	 rho   corr. coeff.
	 p	significance probability

	 Written by Richard Kempter Feb 13, 2008,
	 to deal with uniform distributions of a or b (book on page 177 , ii)
	 This function is an extension of the matlab function circCorr.m
	 by philipp berens
	 berens@tuebingen.mpg.de - www.kyb.mpg.de/~berens
	'''

	from pycircstat.descriptive import resultant_vector_length

	n = len(a)
	a_bar = np.mean(a)
	b_bar = np.mean(b)

	aplusb = a + b
	aminusb = a - b

	aplusb_bar =  np.mean(aplusb)
	aminusb_bar = np.mean(aminusb)

	R_aplusb =  resultant_vector_length(aplusb)
	R_aminusb = resultant_vector_length(aminusb)


	den = 2 * np.sqrt(sum(np.sin(a - a_bar)**2) * sum(np.sin(b - b_bar)**2))

	rho =  n* (R_aminusb - R_aplusb) / den

	#RK not sure wheter the next equations on the significance are still valid

	l20 = np.mean(np.sin(a - a_bar)**2)
	l02 = np.mean(np.sin(b - b_bar)**2)
	l22 = np.mean((np.sin(a - a_bar)**2) * (np.sin(b - b_bar)**2))

	ts = np.sqrt((n * l20 * l02) / l22) * rho
	p = 2 * (1 - norm.cdf(abs(ts)))
	return rho, p, ts


# ================================================================================================
# core
# ================================================================================================
import numpy as np
from scipy.optimize import fminbound


def model(x, slope, phi0):
    return 2 * np.pi * slope * x + phi0


def goodness(x, phase, slope):
    '''
    Determines the goodness of a fit of data in the cyclic domain
    with respect to some linear function of a specific slope
    '''
    g_cos, g_sin = summed_vector(x, phase, slope)
    return np.sqrt(g_cos**2 + g_sin**2) / len(x)


def summed_vector(x, phase, slope):
    '''
    Returns the two components of a vector,
    which is the summed difference between a linear function and the data points.
    '''
    ph = phase - model(x, slope, 0)  # phase difference
    g_cos = np.sum(np.cos(ph))       # sum up phase differences
    g_sin = np.sum(np.sin(ph))
    return g_cos, g_sin


def cl_regression(x, phase, min_slope, max_slope):
    '''Determines the best linear fit to data on the surface of a cylinder

    Translated to python from Richard Kempter (October-5, 2007)
    (December-1, 2019) by Mikkel Lepperød

    Parameters
    ----------
    x : array
        real-valued vector of `linear' instances
        (e.g. places, attenuations, frequencies, etc.)
    phase : array
        vector of phases at instances x in rad (values need NOT be
       restricted to the interval [0, 2pi)
    [min_slope, max_slope]:  float
        interval of slopes in which the best_slope is determined.
        In contrast to linear regression, we MUST restrict the range of
        slopes to some `useful' range determined by prior knowledge.
         ATTENTION ! because this is a possible source of errors,
        in particular for low numbers of data points.

    Returns
    -------
    R : float
        mean resultant lenght of the residual distribution
        is a measure of the goodness of the fit
        (also called vector strength).
        Small R indicates a bad fit (worst case R=0)
        Large R indicates a good fit (best case R=1)
    slope :  float
        slope (at the maximum of R) within the interval [min_slope, max_slope]
    phi0: float
        initial phase (or phase offset) of a cyclic regression line;
        values of phi0 are always restricted to the interval [0, 2pi]
    '''
    if len(x) != len(phase):
          raise ValueError('The lengths of x and phase must match.')

    if len(x) < 2:
          raise ValueError('The length of x is too small: len(x) < 2.')

    if not isinstance(min_slope, (float, int)):
       raise ValueError('The ''min_slope'' parameter must be a scalar')

    if not isinstance(max_slope, (float, int)):
       raise ValueError('The ''max_slope'' parameter must be a scalar')

    assert min_slope < max_slope, 'min_slope < max_slope'


    # We determine the value of the best `slope' using the MATLAB function fminbnd.
    # Please note that we have a minus sign in front of the
    # function `goodness' because we need the maximum (not the minimum)
    def func(opt_slope):
        return - goodness(x, phase, opt_slope)

    slope, fval, lerr, nfunc = fminbound(func, min_slope, max_slope,
                                         full_output=True)
    if lerr:
        print('Minimization did not converge')

    # Given the best `slope' we can explicitly calculate the goodness of the
    # fit ...
    R = goodness(x, phase, slope)

    # ... and the phase offset phi0:
    g_cos, g_sin = summed_vector(x, phase, slope)

    phi0 = np.arctan2(g_sin, g_cos)
    if phi0 < 0:   # restrict phases to the interval [0, 2pi]
      phi0 = phi0 + 2 * np.pi

    return phi0, slope, R


def cl_corr(x, phase, min_slope, max_slope, ci=.05, bootstrap_iter=1000, return_pval=True):
    '''
    Function to (1) fit a line to circular-linear data and (2) determine
    the circular-linear correlation coefficient

    Parameters
    ----------
    x : array
        real-valued vector of `linear' instances
        (e.g. places, attenuations, frequencies, etc.)
    phase : array
        vector of phases at instances x in rad (values need NOT be
       restricted to the interval [0, 2pi)
    [min_slope, max_slope]:  float
        interval of slopes in which the best_slope is determined.
        In contrast to linear regression, we MUST restrict the range of
        slopes to some `useful' range determined by prior knowledge.
         ATTENTION ! because this is a possible source of errors,
        in particular for low numbers of data points.
    ci : float
        level of confidence desired, e.g. .05 for 95 % confidence
    bootstrap_iter : int
        number of bootstrap iterations (number of samples if None)
    return_pval : bool
        return pvalue instead of confidence interval

    See also
    --------
    pycircstat.corrcc

    Returns
    -------
        circ_lin_corr : float
            circular-linear correlation coefficient
        ci/pval : array
            confidence interval
        slope : float
            slope of the fitted line in rad
        phi0_deg : float
            phase offset of the fitted line in deg
        RR : float
            goodness of fit
    '''
    from pycircstat import rayleigh, corrcc

    phi0, slope, RR = cl_regression(x, phase, min_slope, max_slope) # fit line to data
    circ_x = np.mod(2 * np.pi * abs(slope) * x, 2 * np.pi) # convert linear variable to circular one

    if return_pval:
        p_uniform = 0.5
        pval_x, _ = rayleigh(circ_x)
        pval_y, _ = rayleigh(phase)
        if (pval_x > p_uniform) or (pval_y > p_uniform):
            circ_lin_corr, pval, _ = corr_cc_uniform(circ_x, phase)
        else:
            circ_lin_corr, pval, _ = corr_cc(circ_x, phase)
        return circ_lin_corr, pval, slope, phi0, RR
    else:
        circ_lin_corr, ci_out = corrcc(circ_x, phase, ci=ci, bootstrap_iter=bootstrap_iter)
        return circ_lin_corr, ci_out, slope, phi0, RR


# ================================================================================================
# phase_precession_bandpass_extended
# ================================================================================================
"""Theta phase precession and spike-phase measures from band-pass filtered LFP (extended version; writes the table with circular statistics).

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""


def run_phase_precession_bandpass_extended():
    # %% [0]
    import os 

    from neurochat.nc_data import NData
    from neurochat.nc_spike import NSpike
    from neurochat.nc_spatial import NSpatial
    import neurochat.nc_plot as nc_plot
    from neurochat.nc_lfp import NLfp
    import matplotlib.pyplot as plt
    import numpy as np
    from pynwb import NWBHDF5IO
    import matplotlib.pyplot as plt
    import numpy as np
    import math
    import pynapple as nap
    import numpy as np
    from scipy import signal
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.preprocessing import normalize

    import sys
    import cr_ca1_analysis.spatial as mapp
    from cr_ca1_analysis.spatial import plot_ratemap_ax, plot_path
    from cr_ca1_analysis.spatial import separate_fields_by_laplace, separate_fields_by_dilation, find_peaks, separate_fields_by_laplace_of_gaussian, calculate_field_centers, distance_to_edge_function, remove_fields_by_area, map_pass_to_unit_circle, which_field, compute_crossings
    from elephant.statistics import time_histogram, instantaneous_rate
    import cr_ca1_analysis.spatial as maps
    from cr_ca1_analysis.spatial import pos2speed, speed_filtered_spikes, load_speed_fromNWB, load_units_fromNWB, get_filed_num, Speed_filtered_spikes
    from cr_ca1_analysis.unit_tables import unit_location_ch
    from scipy.ndimage import gaussian_filter
    import ast
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter1d
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    from cr_ca1_analysis.place_fields import cl_corr
    import numpy as np
    from scipy import signal
    from scipy.signal import hilbert
    import matplotlib.pyplot as plt
    import cr_ca1_analysis.spatial as mapp
    import cr_ca1_analysis.spatial as mapp

    # %% [1]
    def butter_bandpass(lowcut, highcut, fs, order=4):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = signal.butter(order, [low, high], btype='band')
        return b, a

    def bandpass_filter(data, lowcut, highcut, fs, order=4):
        b, a = butter_bandpass(lowcut, highcut, fs, order=order)
        y = signal.filtfilt(b, a, data)  # forward-backward filtering, avoids a phase shift
        return y

    import numpy as np
    from scipy import signal
    import matplotlib.pyplot as plt




    def plot_psd(freqs, psd, theta_range=(6, 12)):
        """
        Plot the power spectral density with theta range highlighted.
        """
        plt.figure(figsize=(10, 6))
        plt.plot(freqs, psd, 'b-', label='PSD')

        # Highlight theta range
        plt.axvspan(theta_range[0], theta_range[1], color='gray', alpha=0.2, label='Theta range (6-12 Hz)')

        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Power Spectral Density')
        plt.title('Power Spectral Density of Spike Train Autocorrelogram')
        plt.legend()
        plt.grid(True)
        plt.xlim(0, 50)  # Limit to 50 Hz for better visualization of theta range
        plt.show()

    def ThetaModulationIndex(spikes):
        # Convert spikes to milliseconds
        spikes_ms = spikes * 1e3
        binSize_ms = 5

        # Initialize array for mean sums
        sumsMean = np.zeros(100)

        # Process each spike
        for i in range(len(spikes_ms)):
            curSpike = spikes_ms[i]
            low_edge = curSpike
            upper_edge = curSpike + 500
            # Create bin edges
            edges = np.arange(low_edge, upper_edge + binSize_ms, binSize_ms)
            # Count spikes in bins
            N = np.histogram(spikes_ms, bins=edges)[0]
            # Subtract 1 from first bin to not count the current spike
            N[0] = N[0] - 1
            # Add to running sum
            sumsMean = sumsMean + N

        # Define bin ranges (converting time to bin indices)
        throughBins = [int(50/binSize_ms) + 1, int(70/binSize_ms) + 1]
        peakBins = [int(100/binSize_ms) + 1, int(140/binSize_ms) + 1]

        # Calculate means for through and peak periods
        through = np.mean(sumsMean[throughBins[0]-1:throughBins[1]])
        peak = np.mean(sumsMean[peakBins[0]-1:peakBins[1]])

        # Calculate theta modulation index
        thIndex = (peak- through) / (through + peak)

        return thIndex

    # Example usage:
    import numpy as np
    from scipy import signal
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter1d

    def calculate_spike_theta_modulation(spike_times, fs=1000, freq_range=(0, 125), theta_range=(6, 12)):
        """
        Calculate theta modulation index for a spike train and return PSD and ACG for plotting.
        Excludes zero-lag from autocorrelation.

        Parameters:
        -----------
        spike_times : array-like
            Array of spike timestamps in seconds
        fs : float
            Sampling frequency in Hz (default: 1000 Hz)
        freq_range : tuple
            Frequency range for total power calculation (default: 0-125 Hz)
        theta_range : tuple
            Frequency range for theta band (default: 6-12 Hz)

        Returns:
        --------
        bool : Whether the spike train is theta modulated (index > 5)
        float : Theta modulation index
        array : Frequencies from PSD
        array : Power spectral density values
        array : Time lags for ACG
        array : Autocorrelogram values
        """
        # Convert spike times to binary spike train
        try:
            duration = spike_times[-1] - spike_times[0]
            n_samples = int(duration * fs) + 1
            spike_train = np.zeros(n_samples)
            spike_indices = ((spike_times - spike_times[0]) * fs).astype(int)
            spike_train[spike_indices] = 1

            ##Calculate autocorrelogram (full mode)
            autocorr = signal.correlate(spike_train, spike_train, mode='full')

            # Exclude the zero-lag point (center of the autocorrelation)
            center = len(autocorr) // 2
            autocorr[center] = 0  # Set the zero-lag to 0
            autocorr = gaussian_filter1d(autocorr, sigma=2)
            # Take only positive lags for PSD calculation
            autocorr_psd = autocorr[center + 1:]  # Start from t=1

            # Calculate power spectral density
            freqs, psd = signal.welch(autocorr_psd, fs=fs, nperseg=min(1024, len(autocorr_psd)))

            # Find indices for frequency ranges
            freq_mask_total = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
            freq_mask_theta = (freqs >= theta_range[0]) & (freqs <= theta_range[1])

            # Find peak theta frequency
            theta_psd = psd[freq_mask_theta]
            theta_freqs = freqs[freq_mask_theta]
            peak_theta_idx = np.argmax(theta_psd)
            peak_theta_freq = theta_freqs[peak_theta_idx]

            # Calculate power in 2 Hz window around peak theta frequency
            theta_window_mask = (freqs >= (peak_theta_freq - 1)) & (freqs <= (peak_theta_freq + 1))

            # Calculate power ratios
            total_power = np.sum(psd[freq_mask_total])
            theta_power = np.sum(psd[theta_window_mask])

            # Calculate modulation index
            modulation_index = (theta_power / total_power) * 100

            # Check if theta modulated (index > 5)
            is_theta_modulated = modulation_index > 5

            # Prepare ACG for plotting (full range with positive and negative lags)
            autocorr_full = signal.correlate(spike_train, spike_train, mode='full')
            autocorr_full[center] = 0  # Exclude zero-lag
            lags = np.arange(-center, center + 1) / fs  # Time lags in seconds

            return is_theta_modulated, modulation_index, freqs, psd, lags, autocorr_full
        except Exception as e:
            is_theta_modulated=False
            modulation_index=0
            freqs=0
            psd=0
            lags=0
            autocorr_full=0

    def plot_acg_and_psd(lags, autocorr, freqs, psd, theta_range=(6, 12)):
        """
        Plot the autocorrelogram (ACG) and power spectral density (PSD) with theta range highlighted.
        """
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

        # Plot ACG
        ax1.plot(lags, autocorr, 'b-', label='Autocorrelogram')
        ax1.set_xlabel('Time Lag (s)')
        ax1.set_ylabel('Correlation')
        ax1.set_title('Spike Train Autocorrelogram (Zero-lag Excluded)')
        ax1.grid(True)
        ax1.set_xlim(-0.5, 0.5)  # Limit to ±0.5 seconds for better visualization
        ax1.legend()

        # Plot PSD
        ax2.plot(freqs, psd, 'b-', label='PSD')
        ax2.axvspan(theta_range[0], theta_range[1], color='gray', alpha=0.2, label='Theta range (6-12 Hz)')
        ax2.set_xlabel('Frequency (Hz)')
        ax2.set_ylabel('Power Spectral Density')
        ax2.set_title('Power Spectral Density')
        ax2.grid(True)
        ax2.set_xlim(0, 50)  # Limit to 50 Hz for better visualization of theta range
        ax2.legend()

        plt.tight_layout()
        plt.show()

    # Example usage with synthetic spike times




    # %% [2]
    base_folser = paths.data("nwb/test4neo")
    temp_nwb = pd.read_pickle(paths.project("tables/functional_properties_with_python_measurements_with_stability.pkl"))
    nwb_files = np.unique(temp_nwb["session_id"])
    all_temp_nwb = []
    temp_nwb["PS_p1"] = None
    temp_nwb["spike_phase"] = None
    temp_nwb["PS_cr1"] = None
    temp_nwb["PS_slope1"] = None
    temp_nwb["PS_phi1"] = None
    temp_nwb["r1"] = None
    temp_nwb["PS_p2"] = None
    temp_nwb["PS_cr2"] = None
    temp_nwb["PS_slope2"] = None
    temp_nwb["PS_phi2"] = None
    temp_nwb["r2"] = None
    temp_nwb[ "PS_p3"] = None
    temp_nwb[ "PS_cr3"] = None
    temp_nwb["PS_slope3"] = None
    temp_nwb["PS_phi3"] = None
    temp_nwb["r3"] = None
    temp_nwb["prefered_phase"] = None
    temp_nwb["min_phase"] = None
    temp_nwb["min_phase"] = None
    temp_nwb["theta_index"] = None
    temp_nwb["prefered_phase_smooth"] = None
    temp_nwb["theta_caca"] = None

    whole_phase=[]

    # %% [3]
    for file in nwb_files:

        pd_temp = temp_nwb[temp_nwb["session_id"]==file]
        unit_nums = pd_temp['unit_name']
        npdata = nap.load_file(fr"{base_folser}/{file}")
        position_cord = load_speed_fromNWB(npdata['XY_mid_brain'])
        lfp_times = npdata['lfp_times']
        lfp = npdata['lfp_raw']
        ## filter speed
        raw_pos,combined_array, mask,speeds,smoothed_speed,filtered_speed = pos2speed(position_cord[:,0], # times
                                    position_cord[:,1], # x
                                    position_cord[:,2], # y
                                    filter_speed=True, 
                                    min_speed = 0.1)
        units=npdata['units']
        spike_phase_couple=[]
        p1 = []
        p2 = []
        p3 = []
        cr1 = []
        cr2 = []
        cr3 = []
        r1=[]
        r2=[]
        r3=[]
        slope1 = []
        slope2 = []
        slope3 = []

        phi1 = []
        phi2 = []
        phi3 = []

        prefered_phase = []
        firing_phase = []
        min_phase = []
        theta_index = []  
        prefered_phase_smooth = []
        theta_caca=[]

        for unit_num in unit_nums:
            pd.set_option('display.max_rows', None)
            np.set_printoptions(threshold=np.inf)

            ## filter spikes with speed
            raw_pos = combined_array

            spikes_time =pd_temp.loc[(pd_temp["session_id"] == file)& (pd_temp["unit_name"] == unit_num), "spike_times"].values[0]

            spikes_time = Speed_filtered_spikes(spikes_time,
                                position_cord[:,0],mask)
            spk = speed_filtered_spikes(spikes_time,
                                        position_cord[:,0])

            is_modulated, mod_index, freqs, psd, lags, autocorr = calculate_spike_theta_modulation(spikes_time)
            theta_index.append(mod_index)


            ch_num = pd_temp.loc[(pd_temp["session_id"] == file)& (pd_temp["unit_name"] == unit_num), "ripple_ch_3std"].values[0]
            ## get rate_maps
            maps = mapp.SpatialMap(box_size=[1.0, 1.0], 
                                bin_size=0.05,
                                smoothing=0.1)

            ## generate ratemaps
            rate_map = maps.rate_map(raw_pos[:,1], 
                                    raw_pos[:,2], 
                                    raw_pos[:,0], 
                                    spikes_time)

            ## get_fileds with center of the files
            fields = separate_fields_by_laplace_of_gaussian(rate_map, 
                                                minimum_field_area=9)
            fiesld_afremoval = remove_fields_by_area(fields, minimum_field_area=9)
            bc = calculate_field_centers(rate_map, fiesld_afremoval, center_method='center_of_mass')
            v = get_filed_num(fiesld_afremoval)
            original_field = fiesld_afremoval.copy()
            filed_size = []
            filde_name = []
            y_c=[]
            x_c=[]
            field_name = v[0]
            each_field = []
            ## get the center of the fields
            for field_nums in v:
                y_c.append(bc[field_nums-1][0])
                x_c.append(bc[field_nums-1][1])
                filed_size.append(len(fiesld_afremoval[fiesld_afremoval==field_nums]))
                filde_name.append(field_nums)
                current_field = original_field.copy()
                current_field[current_field != field_nums] = 0
                each_field.append(current_field)

            number = 0
            ## crosssings
            f = which_field(raw_pos[:,1],raw_pos[:,2],each_field[number],[1.0,1.0])
            in_field = np.array(np.where(f==filde_name[number]))
            indices = np.zeros(len(raw_pos[:,1]))
            indices[in_field]=1
            en,ex = compute_crossings(indices)
            filter_loger_runs = ex-en
            filtered_enter = en[filter_loger_runs>50]
            filtered_exit = ex[filter_loger_runs>50]

            restrcir_en=[]
            restrcir_ex=[]

            for i in range(len(filtered_enter)):
                if np.mean(smoothed_speed[filtered_enter[i]:filtered_exit[i]]) >= 0.05:
                    restrcir_en.append(filtered_enter[i])
                    restrcir_ex.append(filtered_exit[i])

            ## infields cords
            pos_cord=raw_pos
            xf = pos_cord[:,1][in_field]
            yf = pos_cord[:,2][in_field]
            tf = pos_cord[:,0][in_field]#
            spk_in = spk[in_field-1]

            x = pos_cord[:,1]
            y = pos_cord[:,2]
            t = pos_cord[:,0]

            full_phase=[]
            full_x=[]
            full_r=[]
            full_theta = []

            fs = 1000
            # 1. Band-pass filter (6-11 Hz)
            lfp_filtered = bandpass_filter(lfp[:,ch_num], 5, 12, fs)
            # 2. Compute the instantaneous phase with the Hilbert transform
            analytic_signal = hilbert(lfp_filtered)
            # Compute the phase (radians)
            phase_rad = np.angle(analytic_signal)
            # Unwrap the phase, to avoid the jumps from -π to π
            phase_rad_unwrapped = np.unwrap(phase_rad)
            # Convert to degrees
            phase_deg = phase_rad_unwrapped * (180 / np.pi)
            theta_phase = phase_deg % 360 # modulo 720, or customise as needed

            for slide_s,slide_stop in zip(restrcir_en, restrcir_ex):
                r, theta, pdcd, pdmd = map_pass_to_unit_circle(x[slide_s:slide_stop],y[slide_s:slide_stop],t[slide_s:slide_stop], x_c[number]/20, y_c[number]/20, field=each_field[number], box_size=[1.0, 1.0])
                phase_value=[]

                temp_time = t[slide_s:slide_stop]
                temp = spikes_time[spikes_time>t[slide_s]]
                temp1 = temp[temp<=t[slide_stop-1]]
                phase_value=[]
                phase_temp = []
                pdcd_temp = []
                r_temp = []

                if len(temp1)>0:
                    for t1 in temp1:
                        index_run = np.searchsorted(temp_time, t1)
                        index_theta = np.searchsorted(lfp_times, t1)
                        phase_value.append(theta_phase[index_theta])
                        phase_temp.append(theta[index_run])
                        r_temp.append(r[index_run])
                        pdcd_temp.append(pdcd[index_run])

                        full_r.append(r[index_run])
                        full_phase.append(theta_phase[index_theta])
                        full_x.append(pdcd[index_run])
                        full_theta.append(theta[index_run])

            # Convert the list to a NumPy array for element-wise operations
            spike_phase = np.array(full_phase)

            bins = 360  # split into 20 bins, 18 degrees each
            hist, bin_edges = np.histogram(spike_phase, bins=bins, range=(0, 360))
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2  # centre of each bin

            # Step 3: apply Gaussian smoothing, sigma = 45 degrees
            # Because the bin width is 18 degrees, sigma = 45 degrees has to be converted to bin units
            sigma_in_bins = 45/ (360 / bins)  # 45 degrees divided by the width of each bin
            smoothed_hist = gaussian_filter1d(hist, sigma=sigma_in_bins, mode='wrap')  # 'wrap' handles the periodic boundary
            max_value = np.max(smoothed_hist)
            peak_indices = np.where(smoothed_hist == max_value)[0]  # Find all indices with the max value
            peak_phases = bin_centers[peak_indices]  # Corresponding phase values
            preferred_phase = np.mean(peak_phases)

            prefered_phase.append(preferred_phase)
            firing_phase.append(np.max(hist))


            print(fr"prefers {preferred_phase}")

            # Step 1: bin the spikes into 1° bins
            bins = np.arange(0, 360, 1)  # 360 bins, from 0° to 359°
            hist, bin_edges = np.histogram(full_phase, bins=bins, range=(0, 360))

            sigma = 45  # standard deviation 45°
            hist_smoothed = gaussian_filter1d(hist, sigma=sigma)  # smoothing
            prefered_phase_smooth.append(bin_centers[np.argmax(smoothed_hist)])

            # Step 3: find the phase with the minimum spike count
            min_phase_idx = np.argmin(hist_smoothed)  # index of the minimum
            phase_zero = bins[min_phase_idx]  # defined as the phase zero point
            min_phase.append(phase_zero)

            # Optional: adjust the phase (if needed)
            # If all phases should be redefined relative to phase_zero
            adjusted_phases = (spike_phase + phase_zero) % 360

            degrees_list = adjusted_phases
            radians_list = []
            full_x=np.array(full_x)

            for deg in degrees_list:
                radians_list.append(math.radians(deg))

            radians_list=[]
            full_x_stacked = np.hstack([full_x, full_x])
            full_adjusted_phases = np.hstack([adjusted_phases, adjusted_phases+360])
            for deg in adjusted_phases:
                radians_list.append(math.radians(deg))

            spike_phase_couple.append(radians_list)

            whole_phase.append(radians_list) 
            mask_pos = (full_x_stacked <= 1) & (full_x_stacked >= -1)


            try:
                circ_lin_corr, p_value, best_slope, theta_0, max_R = cl_corr(full_x, np.array(radians_list), -0.5, -0.025, 0.05, 1000, return_pval=True)       


                first_idx = (full_x <= 0) & (full_x >= -1)
                secound_idx = (full_x > 0) & (full_x <= 1)
                print(fr"p val:{p_value}")
                print(fr"slope:{best_slope}")
                print(fr"R:{max_R}")

                p1.append(p_value)
                cr1.append(circ_lin_corr)
                slope1.append(best_slope)
                phi1.append(theta_0)
                r1.append(max_R)
            except Exception as e:
                p1.append(np.nan)
                cr1.append(np.nan)
                slope1.append(np.nan)
                phi1.append(np.nan)
                r1.append(np.nan)
            try:
                circ_lin_corr, p_value, best_slope, theta_0, max_R = cl_corr(full_x[first_idx], np.array(radians_list)[first_idx], -0.5, -0.025, 0.05, 1000, return_pval=True)

                print(fr"p val:{p_value}")
                print(fr"slope:{best_slope}")
                print(fr"corr:{max_R}")
                p2.append(p_value)         # Appending results
                cr2.append(circ_lin_corr)
                slope2.append(best_slope)
                phi2.append(theta_0)
                r2.append(max_R)
            except Exception as e:
                p2.append(np.nan)         # Appending results
                cr2.append(np.nan)
                slope2.append(np.nan)
                phi2.append(np.nan)
                r2.append(max_R)

            try:
                circ_lin_corr, p_value, best_slope, theta_0, max_R = cl_corr(full_x[secound_idx], np.array(radians_list)[secound_idx], -0.5, -0.025, 0.05, 1000, return_pval=True)


                print(fr"p val:{p_value}")
                print(fr"slope:{best_slope}")
                print(fr"corr:{max_R}")
                p3.append(p_value)         # Appending results
                cr3.append(circ_lin_corr)
                slope3.append(best_slope)
                phi3.append(theta_0)
                r3.append(max_R)
            except Exception as e:

                p3.append(np.nan)         # Appending results
                cr3.append(np.nan)
                slope3.append(np.nan)
                phi3.append(np.nan)
                r3.append(max_R)



            # Assigning results to DataFrame (Correct approach using .loc)
        pd_temp ["PS_p1"] = p1
        pd_temp ["PS_cr1"] = cr1
        pd_temp ["PS_slope1"] = slope1
        pd_temp ["PS_phi1"] = phi1
        pd_temp ["r1"] = r1
        pd_temp ["PS_p2"] = p2
        pd_temp ["PS_cr2"] = cr2
        pd_temp ["PS_slope2"] = slope2
        pd_temp [ "PS_phi2"] = phi2
        pd_temp ["r2"] = r2
        pd_temp [ "PS_p3"] = p3
        pd_temp ["PS_cr3"] = cr3
        pd_temp ["PS_slope3"] = slope3
        pd_temp ["PS_phi3"] = phi3
        pd_temp ["r3"] = r3
        pd_temp ["prefered_phase"] = prefered_phase
        pd_temp ["min_phase"] = min_phase
        pd_temp [ "min_phase"] = firing_phase
        pd_temp ["theta_index"] = theta_index 
        pd_temp ["prefered_phase_smooth"] = prefered_phase_smooth
        all_temp_nwb.append(pd_temp)

    # Concatenate all temp_nwb DataFrames into a single DataFrame
    combined_temp_nwb = pd.concat(all_temp_nwb, ignore_index=True)

    # Save the combined DataFrame to a pickle file
    combined_temp_nwb.to_pickle(paths.project("tables/functional_properties_with_python_measurements_pycirc.pkl"))

    # %% [4]
    combined_temp_nwb.to_pickle(paths.project("tables/functional_properties_with_python_measurements_pycirc.pkl"))

    # %% [5]
    combined_temp_nwb["spike_phase"]=None
    combined_temp_nwb["spike_phase"]=pd.Series(whole_phase)

    # %% [7]
    import numpy as np
    from scipy.stats import circmean, circvar

    def circular_linear_fit(theta, x, slope_range):
        """
        Perform circular-linear analysis to quantify theta phase precession.

        Parameters:
        - theta: Array of instantaneous theta phases (in radians) for each spike.
        - x: Array of spatial positions of the animal at spike times.
        - slope_range: Array of slopes to test (in cycles/cm).

        Returns:
        - best_slope: Slope that maximizes the resultant length (R).
        - max_R: Maximum resultant length indicating model fit.
        - theta_0: Phase offset for the best fit.
        """
        def calculate_residuals(theta, x, slope, theta_0):
            """Calculate angular residuals for a given slope and phase offset."""
            theta_pred = (theta_0 + 2 * np.pi * slope * x) % (2 * np.pi)  # Predicted phase
            residuals = (theta - theta_pred) % (2 * np.pi)
            residuals = np.where(residuals > np.pi, residuals - 2 * np.pi, residuals)  # Wrap to [-π, π]
            return residuals

        def resultant_length(residuals):
            """Calculate resultant length (R) of angular residuals."""
            cos_sum = np.sum(np.cos(residuals))
            sin_sum = np.sum(np.sin(residuals))
            R = np.sqrt(cos_sum**2 + sin_sum**2) / len(residuals)
            return R

        best_R = -np.inf
        best_slope = None
        best_theta_0 = None

        # Test each slope in the provided range
        for slope in slope_range:
            # Estimate theta_0 using circular mean of residuals
            theta_pred = (2 * np.pi * slope * x) % (2 * np.pi)
            residuals = (theta - theta_pred) % (2 * np.pi)
            theta_0 = circmean(residuals, high=2*np.pi, low=0)

            # Calculate residuals and resultant length
            residuals = calculate_residuals(theta, x, slope, theta_0)
            R = resultant_length(residuals)

            # Update best fit if R is larger
            if R > best_R:
                best_R = R
                best_slope = slope
                best_theta_0 = theta_0

        return best_slope, best_R, best_theta_0

    def permutation_test(theta, x, best_slope, best_R, n_permutations=1000):
        """
        Perform permutation test to estimate statistical significance of the fit.

        Parameters:
        - theta: Array of theta phases.
        - x: Array of spatial positions.
        - best_slope: Slope from the original fit.
        - best_R: Resultant length from the original fit.
        - n_permutations: Number of permutations for the test.

        Returns:
        - p_value: P-value indicating significance of the fit.
        """
        perm_R = []
        for _ in range(n_permutations):
            # Randomly permute theta values
            theta_perm = np.random.permutation(theta)
            slope, R, _ = circular_linear_fit(theta_perm, x, [best_slope])
            perm_R.append(R)

        # Calculate p-value as proportion of permutations with R >= best_R
        p_value = np.sum(np.array(perm_R) >= best_R) / n_permutations
        return p_value

    # %% [8]
    file= nwb_files[74]

    pd_temp = temp_nwb[temp_nwb["session_id"]==file]
    unit_nums = pd_temp['unit_name']
    npdata = nap.load_file(fr"{base_folser}/{file}")
    position_cord = load_speed_fromNWB(npdata['XY_mid_brain'])
    lfp_times = npdata['lfp_times']
    lfp = npdata['lfp_raw']
    ## filter speed
    raw_pos,combined_array, mask,speeds,smoothed_speed,filtered_speed = pos2speed(position_cord[:,0], # times
                                position_cord[:,1], # x
                                position_cord[:,2], # y
                                filter_speed=True, 
                                min_speed = 0.1)
    units=npdata['units']

    p1 = []
    p2 = []
    p3 = []
    cr1 = []
    cr2 = []
    cr3 = []

    slope1 = []
    slope2 = []
    slope3 = []

    phi1 = []
    phi2 = []
    phi3 = []

    prefered_phase = []
    firing_phase = []
    min_phase = []
    theta_index = []  
    prefered_phase_smooth = []

    for unit_num in unit_nums:
        pd.set_option('display.max_rows', None)
        np.set_printoptions(threshold=np.inf)

        ## filter spikes with speed
        raw_pos = combined_array
        unit_idx = units[units['unit_name']==str(unit_num)].index[0]
        spikes_time = np.array(units[unit_idx].as_series().index)
        spikes_time = Speed_filtered_spikes(spikes_time,
                            position_cord[:,0],mask)

        spk = speed_filtered_spikes(spikes_time,
                                    position_cord[:,0])

        is_modulated, mod_index, freqs, psd, lags, autocorr = calculate_spike_theta_modulation(spikes_time)
        theta_index.append(mod_index)

        x_input = npdata['units']['x'][unit_idx]
        y_input = npdata['units']['y'][unit_idx]

        ch_num = unit_location_ch(x=x_input,y=y_input)
        ## get rate_maps
        maps = mapp.SpatialMap(box_size=[1.0, 1.0], 
                            bin_size=0.05,
                            smoothing=0.1)

        ## generate ratemaps
        rate_map = maps.rate_map(raw_pos[:,1], 
                                raw_pos[:,2], 
                                raw_pos[:,0], 
                                spikes_time)

        ## get_fileds with center of the files
        fields = separate_fields_by_laplace_of_gaussian(rate_map, 
                                            minimum_field_area=9)
        fiesld_afremoval = remove_fields_by_area(fields, minimum_field_area=9)
        bc = calculate_field_centers(rate_map, fiesld_afremoval, center_method='center_of_mass')
        v = get_filed_num(fiesld_afremoval)
        original_field = fiesld_afremoval.copy()
        filed_size = []
        filde_name = []
        y_c=[]
        x_c=[]
        field_name = v[0]
        each_field = []
        ## get the center of the fields
        for field_nums in v:
            y_c.append(bc[field_nums-1][0])
            x_c.append(bc[field_nums-1][1])
            filed_size.append(len(fiesld_afremoval[fiesld_afremoval==field_nums]))
            filde_name.append(field_nums)
            current_field = original_field.copy()
            current_field[current_field != field_nums] = 0
            each_field.append(current_field)

        number = 0
        ## crosssings
        f = which_field(raw_pos[:,1],raw_pos[:,2],each_field[number],[1.0,1.0])
        in_field = np.array(np.where(f==filde_name[number]))
        indices = np.zeros(len(raw_pos[:,1]))
        indices[in_field]=1
        en,ex = compute_crossings(indices)
        filter_loger_runs = ex-en
        filtered_enter = en[filter_loger_runs>50]
        filtered_exit = ex[filter_loger_runs>50]

        restrcir_en=[]
        restrcir_ex=[]

        for i in range(len(filtered_enter)):
            if np.mean(smoothed_speed[filtered_enter[i]:filtered_exit[i]]) >= 0.05:
                restrcir_en.append(filtered_enter[i])
                restrcir_ex.append(filtered_exit[i])

        ## infields cords
        pos_cord=raw_pos
        xf = pos_cord[:,1][in_field]
        yf = pos_cord[:,2][in_field]
        tf = pos_cord[:,0][in_field]#
        spk_in = spk[in_field-1]

        x = pos_cord[:,1]
        y = pos_cord[:,2]
        t = pos_cord[:,0]

        full_phase=[]
        full_x=[]
        full_r=[]
        full_theta = []

        fs = 1000
        # 1. Band-pass filter (6-11 Hz)
        lfp_filtered = bandpass_filter(lfp[:,ch_num], 5, 12, fs)
        # 2. Compute the instantaneous phase with the Hilbert transform
        analytic_signal = hilbert(lfp_filtered)
        # Compute the phase (radians)
        phase_rad = np.angle(analytic_signal)
        # Unwrap the phase, to avoid the jumps from -π to π
        phase_rad_unwrapped = np.unwrap(phase_rad)
        # Convert to degrees
        phase_deg = phase_rad_unwrapped * (180 / np.pi)
        theta_phase = phase_deg % 360 # modulo 720, or customise as needed

        for slide_s,slide_stop in zip(restrcir_en, restrcir_ex):
            r, theta, pdcd, pdmd = map_pass_to_unit_circle(x[slide_s:slide_stop],y[slide_s:slide_stop],t[slide_s:slide_stop], x_c[number]/20, y_c[number]/20, field=each_field[number], box_size=[1.0, 1.0])
            phase_value=[]

            temp_time = t[slide_s:slide_stop]
            temp = spikes_time[spikes_time>t[slide_s]]
            temp1 = temp[temp<=t[slide_stop-1]]
            phase_value=[]
            phase_temp = []
            pdcd_temp = []
            r_temp = []

            if len(temp1)>0:
                for t1 in temp1:
                    index_run = np.searchsorted(temp_time, t1)
                    index_theta = np.searchsorted(lfp_times, t1)
                    phase_value.append(theta_phase[index_theta])
                    phase_temp.append(theta[index_run])
                    r_temp.append(r[index_run])
                    pdcd_temp.append(pdcd[index_run])

                    full_r.append(r[index_run])
                    full_phase.append(theta_phase[index_theta])
                    full_x.append(pdcd[index_run])
                    full_theta.append(theta[index_run])

        # Convert the list to a NumPy array for element-wise operations
        spike_phase = np.array(full_phase)

        bins = 360  # split into 20 bins, 18 degrees each
        hist, bin_edges = np.histogram(spike_phase, bins=bins, range=(0, 360))
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2  # centre of each bin

        # Step 3: apply Gaussian smoothing, sigma = 45 degrees
        # Because the bin width is 18 degrees, sigma = 45 degrees has to be converted to bin units
        sigma_in_bins = 5/ (360 / bins)  # 45 degrees divided by the width of each bin
        smoothed_hist = gaussian_filter1d(hist, sigma=sigma_in_bins, mode='wrap')  # 'wrap' handles the periodic boundary
        max_value = np.max(smoothed_hist)
        peak_indices = np.where(smoothed_hist == max_value)[0]  # Find all indices with the max value
        peak_phases = bin_centers[peak_indices]  # Corresponding phase values
        preferred_phase = np.mean(peak_phases)

        prefered_phase.append(preferred_phase)
        firing_phase.append(np.max(hist))


        print(fr"prefers {preferred_phase}")

        # Step 1: bin the spikes into 1° bins
        bins = np.arange(0, 360, 1)  # 360 bins, from 0° to 359°
        hist, bin_edges = np.histogram(full_phase, bins=bins, range=(0, 360))

        sigma = 45  # standard deviation 45°
        hist_smoothed = gaussian_filter1d(hist, sigma=sigma)  # smoothing
        prefered_phase_smooth.append(bin_centers[np.argmax(smoothed_hist)])

        # Step 3: find the phase with the minimum spike count
        min_phase_idx = np.argmin(hist_smoothed)  # index of the minimum
        phase_zero = bins[min_phase_idx]  # defined as the phase zero point
        min_phase.append(phase_zero)

        # Optional: adjust the phase (if needed)
        # If all phases should be redefined relative to phase_zero
        adjusted_phases = (spike_phase + phase_zero) % 360

        degrees_list = adjusted_phases
        radians_list = []
        full_x=np.array(full_x)

        for deg in degrees_list:
            radians_list.append(math.radians(deg))

        radians_list=[]
        full_x_stacked = np.hstack([full_x, full_x])
        full_adjusted_phases = np.hstack([adjusted_phases, adjusted_phases+360])
        for deg in adjusted_phases:
            radians_list.append(math.radians(deg))
        mask_pos = (full_x_stacked <= 1) & (full_x_stacked >= -1)


        try:
            circ_lin_corr, pp1, slope11, phi11, RR = cl_corr(full_x, np.array(radians_list), -0.5, -0.01, 0.05, 1000, return_pval=True)       
            first_idx = (full_x <= 0) & (full_x >= -1)
            secound_idx = (full_x > 0) & (full_x <= 1)
            print(fr"p val:{pp1}")
            print(fr"slope:{slope11}")
            print(fr"corr:{circ_lin_corr}")
            p1.append(pp1)
            cr1.append(circ_lin_corr)
            slope1.append(slope11)
            phi1.append(phi11)
        except Exception as e:
            p1.append(np.nan)
            cr1.append(np.nan)
            slope1.append(np.nan)
            phi1.append(np.nan)
        try:
            circ_lin_corr, pp2, slope22, phi22, RR = cl_corr(full_x[first_idx], np.array(radians_list)[first_idx], -0.5, -0.01, 0.05, 1000, return_pval=True)
            print(fr"p val:{pp2}")
            print(fr"slope:{slope22}")
            print(fr"corr:{circ_lin_corr}")
            p2.append(pp2)         # Appending results
            cr2.append(circ_lin_corr)
            slope2.append(slope22)
            phi2.append(phi22)
        except Exception as e:
            p2.append(np.nan)         # Appending results
            cr2.append(np.nan)
            slope2.append(np.nan)
            phi2.append(np.nan)

        try:
            circ_lin_corr, pp3, slope33, phi33, RR = cl_corr(full_x[secound_idx], np.array(radians_list)[secound_idx], -0.5, -0.01, 0.05, 1000, return_pval=True)
            print(fr"p val:{pp3}")
            print(fr"slope:{slope33}")
            print(fr"corr:{circ_lin_corr}")
            p3.append(pp3)         # Appending results
            cr3.append(circ_lin_corr)
            slope3.append(slope33)
            phi3.append(phi33)
        except Exception as e:

            p3.append(np.nan)         # Appending results
            cr3.append(np.nan)
            slope3.append(np.nan)
            phi3.append(np.nan)

    # Assigning results to DataFrame (Correct approach using .loc)
    temp_nwb.loc[temp_nwb["session_id"] == file, "PS_p1"] = p1
    temp_nwb.loc[temp_nwb["session_id"] == file, "PS_cr1"] = cr1
    temp_nwb.loc[temp_nwb["session_id"] == file, "PS_slope1"] = slope1
    temp_nwb.loc[temp_nwb["session_id"] == file, "PS_phi1"] = phi1

    temp_nwb.loc[temp_nwb["session_id"] == file, "PS_p2"] = p2
    temp_nwb.loc[temp_nwb["session_id"] == file, "PS_cr2"] = cr2
    temp_nwb.loc[temp_nwb["session_id"] == file, "PS_slope2"] = slope2
    temp_nwb.loc[temp_nwb["session_id"] == file, "PS_phi2"] = phi2

    temp_nwb.loc[temp_nwb["session_id"] == file, "PS_p3"] = p3
    temp_nwb.loc[temp_nwb["session_id"] == file, "PS_cr3"] = cr3
    temp_nwb.loc[temp_nwb["session_id"] == file, "PS_slope3"] = slope3
    temp_nwb.loc[temp_nwb["session_id"] == file, "PS_phi3"] = phi3

    temp_nwb.loc[temp_nwb["session_id"] == file, "prefered_phase"] = prefered_phase
    temp_nwb.loc[temp_nwb["session_id"] == file, "min_phase"] = min_phase
    temp_nwb.loc[temp_nwb["session_id"] == file, "min_phase"] = firing_phase
    temp_nwb.loc[temp_nwb["session_id"] == file, "theta_index"] = theta_index 
    temp_nwb.loc[temp_nwb["session_id"] == file, "prefered_phase_smooth"] = prefered_phase_smooth

    # %% [9]
    temp_nwb.loc[temp_nwb["session_id"] == file, ["cell_type","theta_index", "PS_p1", "PS_slope1"]] 


# ================================================================================================
# visualize_precession
# ================================================================================================
"""Visualisation of phase precession and clean-up of the table with circular statistics.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""


def remove_duplicate_columns(df_loaded):
    """Keep one column of each group of columns that differ only by a suffix ``_x``, ``_y`` or
    ``_z`` (left by merges): the first of the group, named without the suffix. Returns a new table
    with a default index."""
    def get_base_name(col):
        # Remove suffixes such as _x, _y, _z
        return col.rsplit('_', 1)[0] if '_' in col and col.endswith(('_x', '_y', '_z')) else col

    # Get the grouping of the column names
    base_names = {}
    for col in df_loaded.columns:
        base = get_base_name(col)
        if base not in base_names:
            base_names[base] = []
        base_names[base].append(col)

    # 2. Keep only the first column of each base name, and rename it without the suffix
    keep_columns = []
    for base, cols in base_names.items():
        if len(cols) > 1:
            # If there are duplicate columns, keep the first and remove the suffix
            keep_columns.append((cols[0], base))
        else:
            # Columns without a suffix are kept as they are
            keep_columns.append((cols[0], cols[0]))

    # 3. Select the columns to keep and rename them
    selected_columns = [col for col, _ in keep_columns]
    df_cleaned = df_loaded[selected_columns].copy()
    df_cleaned.columns = [new_name for _, new_name in keep_columns]

    # 4. Optional: reset the index
    df_cleaned = df_cleaned.reset_index(drop=True)
    return df_cleaned


def run_visualize_precession():
    # %% [0]
    import pandas as pd

    # Load Good units
    df_loaded = pd.read_pickle(paths.project("tables/functional_properties_with_python_measurements_pycirc.pkl"))
    df_loaded 

    # %% [1]
    df_cleaned = remove_duplicate_columns(df_loaded)
    df_cleaned.to_pickle(paths.project("tables/functional_properties_with_python_measurements_pycirc.pkl"))


# ================================================================================================
# compute_infield_outfield
# ================================================================================================
"""
Compute within-field vs outside-field firing rate per cell and append as new
columns to the functional-properties table.

Reuses the existing pipeline:
    load_speed_fromNWB -> pos2speed (speed filter) -> Speed_filtered_spikes
    -> SpatialMap.rate_map (smoothed map for field detection)
    -> separate_fields_by_laplace (field mask)
    -> raw (unsmoothed) spike/occupancy maps for true Hz.

Position (x, y over time) is read from the NWB files; spike_times are taken
directly from the table (one row = one unit), so units never need re-matching.

New columns added:
    in_field_rate     spikes inside field(s)  / time inside field(s)      [Hz]
    out_field_rate    spikes outside field(s) / time outside (visited)    [Hz]
    in_out_ratio      in_field_rate / out_field_rate  (spatial S/N)
    log_in_out_ratio  log(in_out_ratio)
    field_peak_rate   peak of the smoothed rate map                       [Hz]
    n_fields_laplace  number of detected fields
    field_fraction    field bins / visited bins

Run on a machine that can reach the NWB files.
"""
import os
import sys
import argparse
import warnings

import numpy as np
import pandas as pd


import pynapple as nap
import cr_ca1_analysis.spatial as mapp
from cr_ca1_analysis.spatial import pos2speed, load_speed_fromNWB, Speed_filtered_spikes
from cr_ca1_analysis.spatial import separate_fields_by_laplace

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
TABLE_IN = paths.project("tables/functional_properties_with_python_measurements_pycirc.pkl")
# By default written to a new file to prevent accidental overwriting; to overwrite the original table directly, change TABLE_OUT to TABLE_IN
TABLE_OUT = paths.project("tables/functional_properties_with_python_measurements_pycirc_infield.pkl")
NWB_DIR = paths.data("nwb")
POS_KEY = "XY_mid_brain"

# spatial / field parameters (same criteria as the place-cell classification)
BOX_SIZE = [1.0, 1.0]
BIN_SIZE = 0.05          # 1x1 box -> 20x20 bins
SMOOTHING = 0.05         # smoothed map (used to detect fields)
FIELD_THRESHOLD = 0.1    # laplacian threshold of separate_fields_by_laplace
MIN_FIELD_BINS = 4       # fields with fewer bins than this are discarded
MIN_SPEED = 0.05         # speed-filter threshold of pos2speed
USE_PRIMARY_ONLY = False  # True: use only the largest field (label==1); False: all fields merged

NEW_COLS = ["in_field_rate", "out_field_rate", "in_out_ratio", "log_in_out_ratio",
            "field_peak_rate", "n_fields_laplace", "field_fraction"]


def infield_outfield_rates(x, y, t, spike_times):
    """Return dict of in/out-field metrics for one unit."""
    sm = mapp.SpatialMap(box_size=BOX_SIZE, bin_size=BIN_SIZE, smoothing=SMOOTHING)
    rate_map = sm.rate_map(x, y, t, spike_times)
    labels = separate_fields_by_laplace(rate_map, threshold=FIELD_THRESHOLD,
                                        minimum_field_area=MIN_FIELD_BINS)
    n_fields = int(labels.max())
    peak_rate = float(np.nanmax(rate_map))

    # raw (unsmoothed) counts/time -> true Hz
    raw = mapp.SpatialMap(box_size=BOX_SIZE, bin_size=BIN_SIZE, smoothing=0)
    spk = raw.spike_map(x, y, t, spike_times, mask_zero_occupancy=False)
    occ = raw.occupancy_map(x, y, t, mask_zero_occupancy=False)

    visited = occ > 0
    infield = (labels == 1) if USE_PRIMARY_ONLY else (labels >= 1)
    outfield = visited & (~infield)

    out = dict(in_field_rate=np.nan, out_field_rate=np.nan, in_out_ratio=np.nan,
               log_in_out_ratio=np.nan, field_peak_rate=peak_rate,
               n_fields_laplace=n_fields, field_fraction=0.0)
    if infield.sum() == 0 or occ[infield].sum() == 0:
        return out

    in_rate = spk[infield].sum() / occ[infield].sum()
    out_rate = (spk[outfield].sum() / occ[outfield].sum()
                if occ[outfield].sum() > 0 else np.nan)
    ratio = in_rate / out_rate if (out_rate and out_rate > 0) else np.nan
    out.update(in_field_rate=in_rate, out_field_rate=out_rate, in_out_ratio=ratio,
               log_in_out_ratio=(np.log(ratio) if ratio and ratio > 0 else np.nan),
               field_fraction=infield.sum() / visited.sum())
    return out


def run_compute_infield_outfield():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--table-in", default=TABLE_IN)
    ap.add_argument("--table-out", default=TABLE_OUT)
    ap.add_argument("--nwb-dir", default=NWB_DIR)
    ap.add_argument("--overwrite", action="store_true",
                    help="write back to --table-in instead of the *_infield.pkl copy")
    args = ap.parse_args()
    out_path = args.table_in if args.overwrite else args.table_out

    df = pd.read_pickle(args.table_in)
    print(f"loaded {len(df)} cells, {df['session_id'].nunique()} sessions")

    # init new columns
    for c in NEW_COLS:
        df[c] = np.nan

    sessions = list(pd.unique(df["session_id"]))
    n_ok, n_skip_session, n_skip_cell = 0, 0, 0

    for si, sid in enumerate(sessions, 1):
        nwb_path = os.path.join(args.nwb_dir, str(sid))
        try:
            npdata = nap.load_file(nwb_path)
            pos = load_speed_fromNWB(npdata[POS_KEY])
            _, comb, mask, *_ = pos2speed(pos[:, 0], pos[:, 1], pos[:, 2],
                                          filter_speed=True, min_speed=MIN_SPEED)
        except Exception as e:
            n_skip_session += 1
            print(f"[{si}/{len(sessions)}] SKIP session {sid}: {e}")
            continue

        idxs = df.index[df["session_id"] == sid]
        for idx in idxs:
            try:
                st = Speed_filtered_spikes(np.asarray(df.at[idx, "spike_times"]),
                                           pos[:, 0], mask)
                res = infield_outfield_rates(comb[:, 1], comb[:, 2], comb[:, 0], st)
                for c in NEW_COLS:
                    df.at[idx, c] = res[c]
                n_ok += 1
            except Exception as e:
                n_skip_cell += 1
                print(f"    cell idx={idx} failed: {e}")
        print(f"[{si}/{len(sessions)}] {sid}: {len(idxs)} cells done")

    df.to_pickle(out_path)
    print(f"\nDONE. ok={n_ok}  session_skipped={n_skip_session}  cell_failed={n_skip_cell}")
    print(f"saved -> {out_path}")
    print(df[NEW_COLS].describe())


STEPS = ("phase_precession_bandpass_extended", "visualize_precession", "compute_infield_outfield")


if __name__ == "__main__":
    from cr_ca1_analysis import command_line

    raise SystemExit(command_line("place_fields"))
