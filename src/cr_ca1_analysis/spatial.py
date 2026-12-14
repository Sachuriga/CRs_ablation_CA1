"""Spatial coding: rate maps, fields, spatial scores, speed filtering and plots of tracking data, and the place-cell measures of each unit.

Parts of this module, in this order:

    tools                                 functions
    maps                                  functions
    fields                                functions
    border_scores                         functions
    functional_scores                     functions
    data                                  functions
    tracking_plot                         functions
    place-cell measures                   functions
    functional_place_cells                step functional_place_cells

A step is run with ``python -m cr_ca1_analysis.spatial <step>``; without a step the steps are listed.
Importing the module runs nothing.
"""
from cr_ca1_analysis import paths


# ================================================================================================
# tools
# ================================================================================================
import numpy as np


def autocorrelation(rate_map, mode="full", normalize=True):
    return fftcorrelate2d(rate_map, rate_map, mode=mode, normalize=normalize)


def fftcorrelate2d(arr1, arr2, mode="full", normalize=False):
    """
    Cross correlation of two 2 dimensional arrays using fftconvolve from scipy.
    Here we exploit the fact that correlation is convolution with one input
    rotated 180 degrees. See https://dsp.stackexchange.com/questions/12684/difference-between-correlation-and-convolution-on-an-image
    Parameters
    ----------
    arr1 : np.array
        2D array
    arr2 : np.array
        2D array
    mode : str
        Sent directly to numpe.fftconvolve
    normalize : bool
        Normalize arrays before convolution or not. Default is False.
    See also
    --------
    scipy.signal.fftconvolve : SciPy convolve function using fft.
    Returns
    -------
    corr : np.array
        Cross correlation
    Example
    --------
    >>> a = np.reshape(np.arange(4), (2,2))
    >>> acorr = fftcorrelate2d(a, a)
    """
    # TODO replace with astropy - just verify results are the same
    from scipy.signal import fftconvolve

    if normalize:
        a_ = np.reshape(arr1, (1, arr1.size))
        v_ = np.reshape(arr2, (1, arr2.size))
        arr1 = (arr1 - np.mean(a_)) / (np.std(a_) * len(a_))
        arr2 = (arr2 - np.mean(v_)) / np.std(v_)
    corr = fftconvolve(arr1, np.fliplr(np.flipud(arr2)), mode=mode)
    return corr


def nancorrelate2d(X, Y, mode="frobenius") -> np.ndarray:
    """
    Calculate 2d pearson correlation from matrices with nans interpreted as
    missing values, i.e. they are not included in any calculations. Also ignore
    values outside correlation windows of X and Y.

    Parameters
    ----------
    X : np.ndarray
        2D array, input.
    Y : np.ndarray
        2D array, kernel.
    mode : string
        either 'pearson' or 'frobenius' for window aggregations

    Returns
    -------
    Z : np.ndarray
        2D array (same shape as X and Y) of nan and border ignored spatial cross correlation

    Example
    -------
    >>> import numpy as np
    >>> X, Y = np.ones((2,2)), np.ones((2,2))
    >>> Z = nancorrelate2d(X, Y, mode='frobenius')
    >>> Z
    array([[1., 1.],
           [1., 1.]])
    """
    import numpy.ma as ma

    X = ma.masked_array(X, mask=np.isnan(X))
    Y = Y[::-1][:, ::-1]  #
    Y = ma.masked_array(Y, mask=np.isnan(Y))

    result = np.zeros(X.shape)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            scope_i = slice(
                max(0, i - X.shape[0] // 2), min(i + X.shape[0] // 2, X.shape[0])
            )
            scope_j = slice(
                max(0, j - X.shape[1] // 2), min(j + X.shape[1] // 2, X.shape[1])
            )
            if mode == "pearson":
                result[i, j] = ma.corrcoef(
                    X[scope_i, scope_j].flatten(),
                    Y[scope_i, scope_j][::-1][:, ::-1].flatten(),
                )[0, 1]
            elif mode == "frobenius":  # scaled (average) frobenius inner product
                result[i, j] = (
                    X[scope_i, scope_j] * Y[scope_i, scope_j][::-1][:, ::-1]
                ).mean()
            else:
                raise NotImplementedError("Method does not have mode={}".format(mode))

    return result


def masked_corrcoef2d(arr1, arr2):
    """
    Correlation coefficient of two 2 dimensional masked arrays.
    Parameters
    ----------
    arr1 : np.array
        2D array.
    arr2 : np.array
        2D array.
    See also
    --------
    numpy.corrcoef : NumPy corrcoef function.
    numpy.ma : NumPy mask module.
    Returns
    -------
    corr : np.array
        correlation coefficient from np.corrcoef.
    Example
    --------
    >>> import numpy.ma as ma
    >>> a = np.reshape(np.arange(10), (2,5))
    >>> v = np.reshape(np.arange(10), (2,5))
    >>> mask = np.zeros((2, 5), dtype=bool)
    >>> mask[1:, 3:] = True
    >>> v = ma.masked_array(v, mask=mask)
    >>> print(v)
    [[0 1 2 3 4]
     [5 6 7 -- --]]
    >>> masked_corrcoef2d(a, v)
    masked_array(
      data=[[1.0, 1.0],
            [1.0, 1.0]],
      mask=[[False, False],
            [False, False]],
      fill_value=1e+20)
    """
    import numpy.ma as ma

    a_ = np.reshape(arr1, (1, arr1.size))
    v_ = np.reshape(arr2, (1, arr2.size))
    corr = ma.corrcoef(a_, v_)
    return corr


def gaussian2D(amp, x, y, xc, yc, s):
    return amp * np.exp(-0.5 * (((x - xc) / s) ** 2 + ((y - yc) / s) ** 2))


def gaussian2D_asym(pos, amplitude, xc, yc, sigma_x, sigma_y, theta):
    x, y = pos

    a = (np.cos(theta) ** 2) / (2 * sigma_x ** 2) + (np.sin(theta) ** 2) / (
        2 * sigma_y ** 2
    )
    b = -(np.sin(2 * theta)) / (4 * sigma_x ** 2) + (np.sin(2 * theta)) / (
        4 * sigma_y ** 2
    )
    c = (np.sin(theta) ** 2) / (2 * sigma_x ** 2) + (np.cos(theta) ** 2) / (
        2 * sigma_y ** 2
    )
    g = amplitude * np.exp(
        -(a * ((x - xc) ** 2) + 2 * b * (x - xc) * (y - yc) + c * ((y - yc) ** 2))
    )
    return g.ravel()


def fit_gauss_asym(data, p0=None, return_data=True):
    """Fits an asymmetric 2D gauss function to the given data set, with optional guess
    parameters. Optimizes amplitude, center coordinates, sigmax, sigmay and
    angle. If no guess parameters, initializes with a thin gauss bell
    centered at the data maxima

    Parameters
    -----------
    data        : 2D np array
    p0 (optional): arraylike
                  initial parameters [amplitude,x_center,y_center,sigma_x, sigma_y,angle]
    return_data : bool



    Returns
    --------
    params      : tuple of params: (amp,xc,yc,sigmax, sigmay, angle)
    (if return_data) data_fitted : 2D np array
                                   the fitted gauss data

    """
    from scipy.optimize import curve_fit

    # Create x and y indices
    sx, sy = data.shape
    xmin, xmax = 0, 1
    ymin, ymax = 0, 1
    x = np.linspace(xmin, xmax, sx)
    y = np.linspace(ymin, ymax, sy)
    x, y = np.meshgrid(x, y)

    if p0 is None:
        # initial guesses, use small gaussian at maxima as initial guess
        ia = np.max(data)  # amplitude
        index = np.unravel_index(np.argmax(data), (sx, sy))  # center
        ix, iy = x[index], y[index]
        isig = 0.01
        iang = 0

        p0 = (ia, ix, iy, isig, isig, iang)

    popt, pcov = curve_fit(gaussian2D_asym, (x, y), data.ravel(), p0=p0)
    # TODO : Add test for pcov
    if return_data:
        data_fitted = gaussian2D_asym((x, y), *popt)
        return popt, data_fitted.reshape(sx, sy)
    else:
        return popt


def stationary_poisson(t_start, t_stop, rate):
    """
    Stationary Poisson process
    Parameters
    ----------
    t_start : float
        Start time of the process (lower bound).
    t_stop : float
        Stop time of the process (upper bound).
    rate : float
        rate of the Poisson process
    Returns
    -------
    events : array
        time points from a Poisson process with rate rate.
    """
    n_exp = rate * (t_stop - t_start)
    return np.sort(np.random.uniform(t_start, t_stop, np.random.poisson(n_exp)))


def make_test_grid_rate_map(
    box_size,
    bin_size,
    sigma=0.05,
    spacing=0.3,
    amplitude=1.0,
    repeat=2,
    orientation=0,
    offset=0,
):
    box_size = np.array(box_size)
    xbins = np.arange(0, box_size[0], bin_size[0])
    ybins = np.arange(0, box_size[1], bin_size[1])
    x, y = np.meshgrid(xbins, ybins)

    p0 = np.array([box_size[0] / 2, box_size[1] / 2]) + offset
    pos = [p0]
    angles = np.linspace(0, 2 * np.pi, 7)[:-1] + orientation

    rate_map = np.zeros_like(x)
    rate_map += gaussian2D(amplitude, x, y, *p0, sigma)

    def add_hex(p0, pos, rate_map):
        for i, a in enumerate(angles):
            p = p0 + [spacing * f(a) for f in [np.cos, np.sin]]
            if not np.isclose(p, pos).prod(axis=1).any() and all(p <= box_size + sigma):
                rate_map += gaussian2D(amplitude, x, y, *p, sigma)
                pos = np.vstack((pos, p))
        return pos, rate_map

    pos, rate_map = add_hex(p0, pos, rate_map)
    for _ in range(repeat):
        pos_1 = pos.copy()
        for p1 in pos_1:
            pos, rate_map = add_hex(p1, pos, rate_map)

    return rate_map, np.array(pos), xbins, ybins


def make_test_border_map(box_size, bin_size, sigma=0.05, amplitude=1.0, offset=0):

    xbins = np.arange(0, box_size[0], bin_size[0])
    ybins = np.arange(0, box_size[1], bin_size[1])
    x, y = np.meshgrid(xbins, ybins)

    p0 = np.array((box_size[0], box_size[1] / 2)) + offset
    pos = [p0]

    angles = np.linspace(0, 2 * np.pi, 7)[:-1]

    rate_map = np.zeros_like(x)
    rate_map += gaussian2D(amplitude, x, y, *p0, sigma)

    return rate_map, np.array(pos), xbins, ybins


def random_walk(box_size, step_size, n_step, sampling_rate, low_pass=5):
    import scipy.signal as ss

    # edited from https://stackoverflow.com/questions/48777345/vectorized-random-walk-in-python-with-boundaries
    start = np.array([0, 0])
    directions = np.array([(i, j) for i in [-1, 0, 1] for j in [-1, 0, 1]])
    boundaries = np.array([(0, box_size[0]), (0, box_size[1])])
    size = np.diff(boundaries, axis=1).ravel()
    # "simulation"
    trajectory = np.cumsum(
        directions[np.random.randint(0, 9, (n_step,))] * step_size, axis=0
    )
    x, y = (
        np.abs((trajectory + start - boundaries[:, 0] + size) % (2 * size) - size)
        + boundaries[:, 0]
    ).T

    b, a = ss.butter(N=1, Wn=low_pass * 2 / sampling_rate)
    # zero phase shift filter
    x = ss.filtfilt(b, a, x)
    y = ss.filtfilt(b, a, y)
    # we tolerate small interpolation errors
    x[(x > -1e-3) & (x < 0.0)] = 0.0
    y[(y > -1e-3) & (y < 0.0)] = 0.0

    return x, y


def make_test_spike_map(
    rate, sigma, pos_fields, box_size, n_step=10 ** 4, step_size=0.05
):
    from scipy.interpolate import interp1d

    def infield(pos, pos_fields):
        dist = np.sqrt(np.sum((pos - pos_fields) ** 2, axis=1))
        if any(dist <= sigma):
            return True
        else:
            return False

    t = np.linspace(0, n_step * step_size / 1.5, n_step)  # s / max_speed
    x, y = random_walk(box_size, step_size, n_step, sampling_rate=1 / (t[1] - t[0]))

    st = stationary_poisson(rate=rate, t_start=0, t_stop=t[-1])

    spike_pos = np.array([interp1d(t, x)(st), interp1d(t, y)(st)])

    spikes = [times for times, pos in zip(st, spike_pos.T) if infield(pos, pos_fields)]

    return np.array(x), np.array(y), np.array(t), np.array(spikes)


# ================================================================================================
# maps
# ================================================================================================
import numpy as np
from astropy.convolution import Gaussian2DKernel, convolve_fft
from copy import copy


def _adjust_bin_size(box_size, bin_size=None, bin_count=None):
    if bin_size is None and box_size is None:
        raise ValueError("Bin size or box size must be set")

    if isinstance(bin_size, (float, int)):
        bin_size = np.array([bin_size, bin_size])

    if isinstance(bin_count, int):
        bin_count = np.array([bin_count, bin_count])

    if isinstance(box_size, (float, int)):
        box_size = np.array([box_size, box_size])

    if bin_size is None:
        bin_size = np.array([box_size[0] / bin_count[0], box_size[1] / bin_count[1]])

    # round bin size of to closest requested bin size
    bin_size = np.array(
        [
            box_size[0] / int(box_size[0] / bin_size[0]),
            box_size[1] / int(box_size[1] / bin_size[1]),
        ]
    )

    return box_size, bin_size


def _make_bins(box_size, bin_size):
    xbins = np.arange(0, box_size[0] + bin_size[0], bin_size[0])
    ybins = np.arange(0, box_size[1] + bin_size[1], bin_size[1])
    return xbins, ybins


def smooth_map(rate_map, bin_size, smoothing, **kwargs):
    std_dev_pixels = smoothing / bin_size
    kernel = Gaussian2DKernel(std_dev_pixels[0], std_dev_pixels[1])
    return convolve_fft(rate_map, kernel, **kwargs)


def _occupancy_map(x, y, t, xbins, ybins):
    t_ = np.append(t, t[-1] + np.median(np.diff(t)))
    time_in_bin = np.diff(t_)
    values, _, _ = np.histogram2d(x, y, bins=[xbins, ybins], weights=time_in_bin)
    return values


def _spike_map(x, y, t, spike_times, xbins, ybins):
    t_ = np.append(t, t[-1] + np.median(np.diff(t)))
    spikes_in_bin, _ = np.histogram(spike_times, t_)
    values, _, _ = np.histogram2d(x, y, bins=[xbins, ybins], weights=spikes_in_bin)
    return values


def interpolate_nan_2D(array, method="nearest"):
    from scipy import interpolate

    x = np.arange(0, array.shape[1])
    y = np.arange(0, array.shape[0])
    # mask invalid values
    array = np.ma.masked_invalid(array)
    xx, yy = np.meshgrid(x, y)
    # get only the valid values
    x1 = xx[~array.mask]
    y1 = yy[~array.mask]
    newarr = array[~array.mask]

    return interpolate.griddata(
        (x1, y1), newarr.ravel(), (xx, yy), method=method, fill_value=0
    )


class SpatialMap:
    def __init__(
        self, smoothing=0.1, box_size=[1.0, 1.0], bin_size=0.05, bin_count=None
    ):
        """
        Parameters
        ----------
        smoothing : float
            Smoothing of spike_map and occupancy_map before division
        box_size : Sequence-like
            Size of box in x and y direction
        bin_size : float
            Resolution of spatial maps
        """
        box_size, bin_size = _adjust_bin_size(box_size, bin_size, bin_count)
        xbins, ybins = _make_bins(box_size, bin_size)

        self.smoothing = smoothing
        self.bin_size = bin_size
        self.box_size = box_size
        self.xbins = xbins
        self.ybins = ybins

    def spike_map(self, x, y, t, spike_times, mask_zero_occupancy=True, **kwargs):
        spmap = _spike_map(x, y, t, spike_times, self.xbins, self.ybins)
        
        spmap = (
            smooth_map(spmap, self.bin_size, self.smoothing, **kwargs)
            if self.smoothing
            else spmap
        )
        if mask_zero_occupancy:
            spmap[_occupancy_map(x, y, t, self.xbins, self.ybins) == 0] = np.nan
        return spmap

    def occupancy_map(self, x, y, t, mask_zero_occupancy=True, **kwargs):
        ocmap = _occupancy_map(x, y, t, self.xbins, self.ybins)
        ocmap_copy = copy(ocmap)  # to mask zero occupancy after smoothing
        ocmap = (
            smooth_map(ocmap, self.bin_size, self.smoothing, **kwargs)
            if self.smoothing
            else ocmap
        )
        if mask_zero_occupancy:
            ocmap[ocmap_copy == 0] = np.nan
        return ocmap

    def rate_map(
        self,
        x,
        y,
        t,
        spike_times,
        mask_zero_occupancy=False,
        interpolate_invalid=False,
        **kwargs
        ):
        """Calculate rate map as spike_map / occupancy_map
        Parameters
        ----------
        mask_zero_occupancy : bool
            Set pixels of zero occupancy to nan
        interpolate_invalid : bool
            Interpolate rate_map after division to remove invalid values,
            if False, and mask_zero_occupancy is False,
            invalid values are set to zero.
        kwargs : key word arguments to scipy.interpolate, when smoothing > 0
        Returns
        -------
        rate_map : array
        """
        spike_map = self.spike_map(
            x, y, t, spike_times, mask_zero_occupancy=mask_zero_occupancy, **kwargs
        )

        # to avoid infinity (x/0) we set zero occupancy to nan
        occupancy_map = self.occupancy_map(x, y, t, mask_zero_occupancy=mask_zero_occupancy, **kwargs)
        rate_map = spike_map / occupancy_map
        threshold = rate_map * 0.1
        rate_map[rate_map < threshold] = 0
        if not mask_zero_occupancy:
            rate_map[np.isnan(rate_map)] = 0
        elif interpolate_invalid:
            rate_map = interpolate_nan_2D(rate_map)
        return rate_map


# ================================================================================================
# fields
# ================================================================================================
import numpy as np
import scipy.ndimage as ndimage
import scipy.ndimage.filters as filters
from scipy.interpolate import interp2d, interp1d

def fields_border_score(rate_map, fields):
    raise DeprecationWarning('This function is moved to "cr_ca1_analysis.spatial"')


def find_peaks(image):
    """
    Find peaks sorted by distance from center of image.
    Returns
    -------
    peaks : array
        coordinates for peaks in image as [row, column]
    """
    image = image.copy()
    image[~np.isfinite(image)] = 0
    image_max = filters.maximum_filter(image, 3)
    is_maxima = (image == image_max)
    labels, num_objects = ndimage.label(is_maxima)
    indices = np.arange(1, num_objects+1)
    peaks = ndimage.maximum_position(image, labels=labels, index=indices)
    peaks = np.array(peaks)
    center = (np.array(image.shape) - 1) / 2
    distances = np.linalg.norm(peaks - center, axis=1)
    peaks = peaks[distances.argsort()]
    return peaks

def sort_fields_by_rate(rate_map, fields, func=None):
    '''Sort fields by the rate value of each field
    Parameters
    ----------
    rate_map : array
        The rate map
    fields : array
        The fields same shape as rate_map
    func : function returning value to sort after, default np.max
    Returns
    -------
    sorted_fields : array
        Sorted fields
    '''
    indx = np.sort(np.unique(fields.ravel()))
    func = func or np.max
    # Sort by largest peak
    rate_means = ndimage.labeled_comprehension(
        rate_map, fields, indx, func, np.float64, 0)
    sort = np.argsort(rate_means)[::-1]
    # new rate map with fields > min_size, sorted
    sorted_fields = np.zeros_like(fields)
    for i in range(indx.max() + 1):
        sorted_fields[fields == sort[i] + 1] = i + 1

    return sorted_fields

def remove_fields_by_area(fields, minimum_field_area):
    '''Sets fields below minimum area to zero and reorders remaining labels from 1 based on size.
    Parameters
    ----------
    fields : array
        The fields
    minimum_field_area : int
        Minimum field area (number of bins in a field)
    Returns
    -------
    fields
        Fields with number of bins below minimum_field_area set to zero and remaining labels reordered
    '''
    if not isinstance(minimum_field_area, (int, np.integer)):
        raise ValueError("'minimum_field_area' should be int")

    # Get unique labels and their counts
    labels, counts = np.unique(fields, return_counts=True)
    
    # Create a dictionary of labels and counts, excluding background (0)
    label_counts = {lab: count for lab, count in zip(labels, counts) if lab != 0}
    
    # Filter out labels with counts below minimum_field_area
    valid_labels = {lab: count for lab, count in label_counts.items() 
                   if count >= minimum_field_area}
    
    if not valid_labels:  # If no labels remain after filtering
        fields[fields != 0] = 0
        return fields
    
    # Sort labels by count in descending order
    sorted_labels = sorted(valid_labels.items(), key=lambda x: x[1], reverse=True)
    
    # Create mapping from old labels to new labels (starting from 1)
    label_map = {old_label: new_label + 1 
                for new_label, (old_label, _) in enumerate(sorted_labels)}
    
    # Create output array
    result = np.zeros_like(fields)
    
    # Remap the valid labels
    for old_label, new_label in label_map.items():
        result[fields == old_label] = new_label
    
    return result



def separate_fields_by_laplace(rate_map, threshold=0.1, minimum_field_area=None):
    """Separates fields using the laplacian to identify fields separated by
    a negative second derivative.
    Parameters
    ----------
    rate_map : np 2d array
        firing rate in each bin
    threshold : float
        value of laplacian to separate fields by relative to the minima. Should be
        on the interval 0 to 1, where 0 cuts off at 0 and 1 cuts off at
        min(laplace(rate_map)). Default 0.
    minimum_field_area: int
        minimum number of bins to consider it a field. Default None (all fields are kept)
    Returns
    -------
    labels : numpy array, shape like rate_map.
        contains areas all filled with same value, corresponding to fields
        in rate_map. The fill values are in range(1,nFields + 1), sorted by size of the
        field (sum of all field values) with 0 elsewhere.
    :Authors:
        Halvard Sutterud
    """

    l = ndimage.laplace(rate_map)

    l[l > threshold * np.min(l)] = 0

    # Labels areas of the laplacian not connected by values > 0.
    fields, field_count = ndimage.label(l)
    fields = sort_fields_by_rate(rate_map, fields)
    if minimum_field_area is not None:
        fields = remove_fields_by_area(fields, minimum_field_area)
    return fields


def separate_fields_by_dilation(rate_map, seed=2.5, sigma=2.5, minimum_field_area=None):
    """Separates fields by the Laplace of Gaussian (LoG)
    on the rate map subtracted by a reconstruction of the rate map using
    dilation.
    Parameters
    ----------
    rate_map : np 2d array
        firing rate in each bin
    seed : float
        Magnitude of dilation
    sigma : float
        Standard deviation of Gaussian to separate fields Default 2.
    minimum_field_area: int
        minimum number of bins to consider it a field. Default None (all fields are kept)
    Returns
    -------
    labels : numpy array, shape like rate_map.
        contains areas all filled with same value, corresponding to fields
        in rate_map. The fill values are in range(1,nFields + 1), sorted by size of the
        field (sum of all field values) with 0 elsewhere.
    References
    ----------
    see https://scikit-image.org/docs/stable/auto_examples/color_exposure/plot_regional_maxima.html
    """
    from skimage.morphology import reconstruction
    rate_map_norm = (rate_map - rate_map.mean()) / rate_map.std()
    dilated = reconstruction(rate_map_norm - seed, rate_map_norm, method='dilation')
    rate_map_reconstructed = rate_map_norm - dilated

    l = ndimage.gaussian_laplace(rate_map_reconstructed, sigma)
    l[l > 0] = 0
    fields, field_count = ndimage.label(l)
    fields = sort_fields_by_rate(rate_map, fields)
    if minimum_field_area is not None:
        fields = remove_fields_by_area(fields, minimum_field_area)
    return fields


def separate_fields_by_laplace_of_gaussian(rate_map, sigma=2, minimum_field_area=None):
    """Separates fields using the Laplace of Gaussian (LoG) to identify fields
    separated by a negative second derivative. Works best if no smoothing is
    applied to the rate map, preferably with interpolated nans.
    Parameters
    ----------
    rate_map : np 2d array
        firing rate in each bin
    sigma : float
        Standard deviation of Gaussian to separate fields Default 2.
    minimum_field_area: int
        minimum number of bins to consider it a field. Default None (all fields are kept)
    Returns
    -------
    labels : numpy array, shape like rate_map.
        contains areas all filled with same value, corresponding to fields
        in rate_map. The fill values are in range(1,nFields + 1), sorted by size of the
        field (sum of all field values) with 0 elsewhere.
    """
    l = ndimage.gaussian_laplace(rate_map, sigma)
    l[l > 0] = 0

    # Labels areas of the laplacian not connected by values > 0.
    fields, field_count = ndimage.label(l)

    fields = sort_fields_by_rate(rate_map, fields)
    if minimum_field_area is not None:
        fields = remove_fields_by_area(fields, minimum_field_area)
    return fields


def calculate_field_centers(rate_map, labels, center_method='maxima'):
    """Finds center of fields at labels.
    :Authors:
        Halvard Sutterud
    """

    from scipy import ndimage
    indices = np.arange(1, np.max(labels) + 1)
    if center_method == 'maxima':
        bc = ndimage.maximum_position(
            rate_map, labels=labels, index=indices)
    elif center_method == 'center_of_mass':
        bc = ndimage.center_of_mass(
            rate_map, labels=labels, index=indices)
    else:
        raise ValueError(
            "invalid center_method flag '{}'".format(center_method))
    if not bc:
        # empty list
        return bc
    bc = np.array(bc)
    bc[:,[0, 1]] = bc[:,[1, 0]] # y, x -> x, y
    return bc


def which_field(x, y, fields, box_size):
    """Returns which spatial field each (x,y)-position is in.

    Parameters:
    -----------
    x : numpy array
    y : numpy array, len(y) == len(x)
    fields : numpy nd array
        labeled fields, where each field is defined by an area separated by
        zeros. The fields are labeled with indices from [1:].
    box_size: list of two floats
        extents of arena

    Returns:
    --------
    indices : numpy array, length = len(x)
        arraylike x and y with fields-labeled indices
    """

    if len(x)!= len(y):
        raise ValueError('x and y must have same length')

    sx, sy = fields.shape
    # bin sizes
    dx = box_size[0]/sx
    dy = box_size[1]/sy
    x_bins = dx + np.arange(0, box_size[0] + dx, dx)
    y_bins = dy + np.arange(0, box_size[1] + dy, dy)
    ix = np.digitize(x, x_bins)
    iy = np.digitize(y, y_bins)

    # fix for boundaries:
    ix[ix==sx] = sx-1
    iy[iy==sy] = sy-1
    return np.array(fields[ix,iy])


def compute_crossings(field_indices):
    """Compute indices at which a field is entered or exited
    Parameters
    ----------
    field_indices : 1D array
        typically obtained with in_field
    See also
    --------
    in_field
    """
    # make sure to start and end outside fields
    field_indices = np.concatenate(([0], field_indices.astype(bool).astype(int), [0]))
    enter, = np.where(np.diff(field_indices) == 1)
    exit, = np.where(np.diff(field_indices) == -1)
    assert len(enter) == len(exit), (len(enter), len(exit))
    return enter, exit


def distance_to_edge_function(x_c, y_c, field, box_size, interpolation='linear'):
    """Returns a function which for a given angle returns the distance to
    the edge of the field from the center.
    Parameters:
        x_c
        y_c
        field: numpy 2d array
            ones at field bins, zero elsewhere
    """

    from skimage import measure
    contours = measure.find_contours(field, 0.8)

    box_dim = np.array(box_size)
    edge_x, edge_y = (contours[0] * box_dim / (np.array(field.shape) - (1, 1))).T

    # # angle between 0 and 2\pi
    angles = np.arctan2((edge_y - y_c), (edge_x - x_c)) % (2 * np.pi)
    a_sort = np.argsort(angles)
    angles = angles[a_sort]
    edge_x = edge_x[a_sort]
    edge_y = edge_y[a_sort]

    # # Fill in edge values for the interpolation
    pad_a = np.pad(angles, 2, mode='linear_ramp', end_values=(0, 2 * np.pi))
    ev_x = (edge_x[0] + edge_x[-1]) / 2
    pad_x = np.pad(edge_x, 2, mode='linear_ramp', end_values=ev_x)
    ev_y = (edge_y[0] + edge_y[-1]) / 2
    pad_y = np.pad(edge_y, 2, mode='linear_ramp', end_values=ev_y)

    if interpolation=='cubic':
        mask = np.where(np.diff(pad_a) == 0)
        pad_a = np.delete(pad_a, mask)
        pad_x = np.delete(pad_x, mask)
        pad_y = np.delete(pad_y, mask)

    x_func = interp1d(pad_a, pad_x, kind=interpolation)
    y_func = interp1d(pad_a, pad_y, kind=interpolation)

    def dist_func(angle):
        x = x_func(angle)
        y = y_func(angle)
        dist = np.sqrt((x - x_c)**2 + (y - y_c)**2)
        return dist

    return dist_func


def map_pass_to_unit_circle(x, y, t, x_c, y_c, field=None, box_size=None, dist_func=None):
    """Uses three vectors {v,p,q} to map the passes to the unit circle. v
    is the average velocity vector of the pass, p is the vector from the
    position (x,y) to the center of the field and q is the vector from the
    center to the edge through (x,y). See [1].

    Parameters:
    -----------
        :x, y, t: np arrays
            should contain x,y and t data in numpy arrays
        :x_c , y_c: floats
            bump center
        :field: np 2d array (optional)
            bins indicating location of field.
        :dist_func: function (optional)
            dist_func(angle) = distance to bump edge from center
            default is distance_to_edge_function with linear interpolation
        :return_vecs(optional): bool, default False

    See also:
    ---------
    distance_to_edge_function

    Returns:
    --------
        r : array of distance to origin on unit circle
        theta : array of angles to axis defined by mean velocity vector
        pdcd : array of distance to peak projected onto the current direction
        pdmd : array of distance to peak projected onto the mean direction

    References:
    -----------
        [1]: A. Jeewajee et. al., Theta phase precession of grid and
        placecell firing in open environment
    """
    if dist_func is None:
        assert field is not None and box_size is not None, (
            'either provide "dist_func" or "field" and "box_size"')
        dist_func= distance_to_edge_function(
            x_c, y_c, field, box_size, interpolation='linear')
    pos = np.array((x, y))

    # vector from pos to center p
    p_vec = ((x_c, y_c) - pos.T).T
    # angle between x-axis and negative vector p
    angle = (np.arctan2(p_vec[1], p_vec[0]) + np.pi) % (2 * np.pi)
    # distance from center to edge at each angle
    q = dist_func(angle)
    # distance from center to pos
    p = np.linalg.norm(p_vec, axis=0)
    # r-coordinate on unit circle
    r = p / q

    dpos = np.gradient(pos, axis=1)
    dt = np.gradient(t)
    velocity = np.divide(dpos, dt)

    # mean velocity vector v
    mean_velocity = np.average(velocity, axis=1)
    # angle on unit circle, run is rotated such that mean velocity vector
    # is toward positive x
    theta = (angle - np.arctan2(mean_velocity[1], mean_velocity[0])) % (2 * np.pi)

    w_pdcd = (angle - np.arctan2(velocity[1], velocity[0]))
    pdcd = r * np.cos(w_pdcd)

    w_pdmd = (angle - np.arctan2(mean_velocity[1], mean_velocity[0]))
    pdmd = r * np.cos(w_pdmd)
    return r, theta, pdcd, pdmd


# ================================================================================================
# border_scores
# ================================================================================================
import numpy as np


def border_scores_border_score(rate_map, fields):
    """
    Uses a separation of the fields in a rate map to calculate a border
    score as described in [1].
    Parameters
    ----------
    rate_map : np 2d array
        firing rate in each bin
    fields : np 2d array of ints
        areas all filled with same value, corresponding to fields
        in rate_map. See output of separate_fields
    References
    ----------
    [1]: Geoffrey W. Diehl, Olivia J. Hon, Stefan Leutgeb, Jill K. Leutgeb,
    https://doi.org/10.1016/j.neuron.2017.03.004
    :Authors:
        Halvard Sutterud
    """
    from scipy.ndimage import labeled_comprehension

    # Find parts of fields next to border. Use a second to outer bins, as
    # outer bins won't be specified as field
    if np.all(fields == 0):
        raise ValueError("Must have at least one field")

    inner = np.zeros(np.array(rate_map.shape)-(4,4),dtype=bool)
    wall = np.pad(inner, 1, 'constant', constant_values=[[0,0],[1,0]])
    wall = np.pad(wall, 1, 'constant', constant_values=0)
    max_extent = 0

    ones = np.ones_like(rate_map)

    for i in range(4):
        borders = np.logical_and(fields > 0, wall)
        extents = labeled_comprehension(
            input=borders, labels=fields, index=None, func=np.sum,
            out_dtype=np.int64, default=0)
        max_extent = np.max([max_extent, np.max(extents)])

        # dont rotate the fourth time
        wall = np.rot90(wall) if i < 3 else wall

    C_M = max_extent / rate_map.shape[0]

    x = np.linspace(-0.5, 0.5, rate_map.shape[1])
    y = np.linspace(-0.5, 0.5, rate_map.shape[0])
    X,Y = np.meshgrid(x,y)

    # create linear increasing value towards middle
    dist_to_nearest_wall = 1 - (np.abs(X + Y) + np.abs(X - Y))

    d_m = np.average(dist_to_nearest_wall, weights=rate_map)
    b = (C_M - d_m) / (C_M + d_m)
    return b


# ================================================================================================
# functional_scores
# ================================================================================================
import numpy as np
import cr_ca1_analysis.spatial as mapp
import random
def _inf_rate(rate_map, px):
    '''
    A helper function for information rate.

    Originally from https://github.com/MattNolanLab/gridcells
    '''
    tmp_rate_map = rate_map.copy()
    tmp_rate_map[np.isnan(tmp_rate_map)] = 0
    avg_rate = np.sum(np.ravel(tmp_rate_map * px))
    return (np.nansum(np.ravel(tmp_rate_map * np.log2(tmp_rate_map/avg_rate) *
            px)), avg_rate)

import numpy as np

def map_stats_pdf(rate_map, px):
    """
    Calculate statistics of a rate map that depend on probability distribution function (PDF).
    
    Calculates information, sparsity and selectivity of a rate map according to
    Skaggs et al. (1993, 1996) papers.
    
    Parameters:
    -----------
    map_data : dict
        Dictionary with rate map containing 'time' and 'z' fields
    
    Returns:
    --------
    information : dict
        Dictionary with 'rate' (bits/sec) and 'content' (bits/spike)
    sparsity : float
        Sparsity value
    selectivity : float
        Selectivity value
    """
    

    # Probability of animal being in bin x
    pos_pdf = px
    
    # Calculate mean rate and mean square rate
    mean_rate = np.nansum(rate_map * pos_pdf)
    mean_square_rate = np.nansum((rate_map ** 2) * pos_pdf)
    
    # Calculate sparsity
    if mean_square_rate == 0:
        sparsity = np.nan
    else:
        sparsity = mean_rate**2 / mean_square_rate
    
    # Calculate selectivity and information
    max_rate = np.nanmax(rate_map)
    
    if mean_rate == 0:
        selectivity = np.nan
        information = {'rate': np.nan, 'content': np.nan}
    else:
        selectivity = max_rate / mean_rate
        
        log_arg = rate_map / mean_rate
        log_arg[log_arg < 1] = 1
        
        info_rate = np.nansum(pos_pdf * rate_map * np.log2(log_arg))
        information = {
            'rate': info_rate,
            'content': info_rate / mean_rate
        }
    
    return information, sparsity, selectivity , mean_rate


def shuffule_spi(x,y,times, spikes_times, n_itters):
    
    maps = mapp.SpatialMap(box_size=[1.0, 1.0], bin_size=0.05, smoothing=0.05)
    max_shift =  np.median(times)
    occupancy_map = maps.occupancy_map(x, y, times)
    px = occupancy_map/np.sum(occupancy_map)
    result_info_rate = []
    result_content_rate = []
    result_sparsity_rate = []
    result_selectivity_rate = []
    for i in range(n_itters):
        value = random.uniform(0, max_shift)
        new_spikes_times = []

        for t in spikes_times:
            if (t + value) < spikes_times[-1]:
                new_spikes_times.append(t + value)
            else:
                new_spikes_times.append((spikes_times[-1]  - (t + value)))
        
        rate_map = maps.rate_map(x, y, times, new_spikes_times)
        information, sparsity, selectivity , mean_rate = map_stats_pdf(rate_map,px)

        result_info_rate.append(information['rate'])
        result_content_rate.append(information['content'])
        result_sparsity_rate.append(sparsity)
        result_selectivity_rate.append(selectivity)

    return result_info_rate, result_content_rate, result_sparsity_rate, result_selectivity_rate

def sparsity(rate_map, px):
    '''
    Compute sparsity of a rate map, The sparsity  measure is an adaptation
    to space. The adaptation measures the fraction of the environment  in which
    a cell is  active. A sparsity of, 0.1 means that the place field of the
    cell occupies 1/10 of the area the subject traverses [2]_

    Parameters
    ----------
    rate_map : numpy.ndarray
        A firing rate map, any number of dimensions.

    Returns
    -------
    out : float
        sparsity

    References
    ----------
    .. [2] Skaggs, W. E., McNaughton, B. L., Wilson, M., & Barnes, C. (1996).
       Theta phase precession in hippocampal neuronal populations and the
       compression of temporal sequences. Hippocampus, 6, 149-172.
    '''
    tmp_rate_map = rate_map.copy()
    tmp_rate_map[np.isnan(tmp_rate_map)] = 0
    avg_rate = np.sum(np.ravel(tmp_rate_map * px))
    avg_sqr_rate = np.sum(np.ravel(tmp_rate_map**2 * px))
    return avg_rate**2 / avg_sqr_rate


def selectivity(rate_map, px):
    '''
    "The selectivity measure max(rate)/mean(rate)  of the cell. The more
    tightly concentrated  the cell's activity, the higher the selectivity.
    A cell with no spatial tuning at all will  have a  selectivity of 1" [2]_.

    Parameters
    ----------
    rate_map : numpy.ndarray
        A firing rate map, any number of dimensions.

    Returns
    -------
    out : float
        selectivity
    '''
    tmp_rate_map = rate_map.copy()
    tmp_rate_map[np.isnan(tmp_rate_map)] = 0
    avg_rate = np.sum(np.ravel(tmp_rate_map * px))
    max_rate = np.max(np.ravel(tmp_rate_map))
    return max_rate / avg_rate


def information_rate(rate_map, px):
    '''
    Compute information rate of a cell given variable x.
    A simple algorithm devised by [1]_. This computes the spatial information
    rate of cell spikes given variable x (e.g. position, head direction) in
    bits/second. This function is copied from Lucas Solanka, Matt Nolans lab

    Parameters
    ----------
    rate_map : numpy.ndarray
        A firing rate map, any number of dimensions. If units are in Hz, then
        the information rate will be in bits/s.
    px : numpy.ndarray
        Probability density function for variable ``x``. ``px.shape`` must be
        equal ``rate_maps.shape``

    Returns
    -------
    I : float
        Information rate.

    Notes
    -----
    Quote from [1]_:
    "To get the basic idea, imagine we are recording the activity of a neuron
    in the brain of a rat, while the rat is wandering around randomly on a
    circular platform. Suppose we observe that the cell fires only when the
    rat is on the left half of the platform, and that it fires at a constant
    rate everywhere on the left half; and suppose that on the whole the rat
    spends half of its time on the left half of the platform. In this case, if
    we are prevented from seeing where the rat is, but are informed that the
    neuron has just this very moment fired a spike, we obtain thereby one bit
    of information about the current location of the rat. Suppose we have a
    second cell, which fires only in the southwest quarter of the platform; in
    this case a spike would give us two bits of information. If there were in
    addition a small amount of background firing, the information would be
    slightly less than two bits. And so on.". Invalid positions are masked with
    ``np.nan`` and replaced with 0.

    References
    ----------
    .. [1] Skaggs, W.E. et al., 1993. An Information-Theoretic Approach to
       Deciphering the Hippocampal Code. In Advances in Neural Information
       Processing Systems 5. pp. 1030-1037.
    '''
    return _inf_rate(rate_map, px)


def information_specificity(rate_map, px):
    '''
    Compute the 'specificity' of the cell firing rate to a variable X.
    Compute :func:`information_rate` for this cell and divide by the average
    firing rate of the cell. See [1]_ for more information.

    Originally from https://github.com/MattNolanLab/gridcells

    Parameters
    ----------
    rate_map : numpy.ndarray
        A firing rate map, any number of dimensions.
    px : numpy.ndarray
        Probability density function for variable ``x``. ``px.shape`` must be
        equal ``rate_maps.shape``

    Returns
    -------
    I : float
        Information in bits/spike.
    '''
    I, avg_rate = _inf_rate(rate_map, px)
    return I / avg_rate


def prob_dist(x, y, bins):
    '''
    Calculate a probability distribution for animal positions in an arena.

    Parameters
    ----------
    x : quantities.Quantity array in m
    y : quantities.Quantity array in m
    bins : quantities.Quantity array in m

    Returns
    -------
    dist : numpy.ndarray
        Probability distribution for the positional data. The first dimension
        is the y axis, the second dimension is the x axis.
    '''

    H, _, _ = np.histogram2d(x, y, bins=bins, density=False)
    return (H / len(x))


def prob_dist_1d(x, bins):
    '''
    Calculate a probability distribution for animal positions in an arena.

    Parameters
    ----------
    x : quantities.Quantity array in m
    bins : quantities.Quantity array in m

    Returns
    -------
    dist : numpy.ndarray
        Probability distribution for the positional data. The first dimension
        is the y axis, the second dimension is the x axis.
    '''

    H, _ = np.histogram(x, bins=bins, density=False)
    return (H / len(x)).T


def functional_scores_population_vector_correlation(rmaps1, rmaps2,
                                  mask_nans=False,
                                  return_corr_coeff_map=False):
    """
    Calcualte population vector correlation between two
    stacks of rate maps.

    Parameters
    ----------
    rmaps1 : ndarray
    Array of the shape [n_units, n_bins_dim1, n_bins_dim2]
    rmaps2 : ndarray
    Array of the shape [n_units, n_bins_dim1, n_bins_dim2]
    mask_nans : bool
    If mask_nans, nan-values will be excluded for x-, y-bin
    from the correlation calculation
    return_corrcoeffs : bool
    If return_corr_coeff_map, return the correlation coefficient
    map instead for the mean.

    Returns
    -------
    pop_vec_corr : float
    Population vector correlation
    """
    bins_x = rmaps1.shape[1]
    bins_y = rmaps1.shape[2]

    assert rmaps1.shape == rmaps2.shape
    # correlation coefficient requires at least 2x2 values
    assert rmaps1.shape[0] > 1

    corr_coeff_map = np.zeros((bins_x, bins_y))
    corr_coeff_map[:] = np.nan

    for i in range(bins_x):
        for j in range(bins_y):
            xy1 = rmaps1[:, i, j]
            xy2 = rmaps2[:, i, j]
            if mask_nans:
                bool_nan_xy1 = np.isnan(xy1)
                bool_nan_xy2 = np.isnan(xy2)

                mask_invalid = np.logical_or(
                    bool_nan_xy1,
                    bool_nan_xy2)
                mask_valid = ~mask_invalid
                xy1 = xy1[mask_valid]
                xy2 = xy2[mask_valid]

            corr_coeff_map[i, j] = np.corrcoef(
                xy1,
                xy2)[0, 1]

    pop_vec_corr = np.nanmean(corr_coeff_map)

    if return_corr_coeff_map:
        return pop_vec_corr, corr_coeff_map
    else:
        return pop_vec_corr


# ================================================================================================
# data
# ================================================================================================
from scipy.ndimage import gaussian_filter1d
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import cr_ca1_analysis.spatial as mapp
import ast
import pandas as pd
import numpy as np
from scipy import signal
from scipy.stats import pearsonr
import os

# Grouping function
def group_channels_by_group(channel_list):
    file_path = paths.probe_file()
    # Read the file and parse the dictionary
    local_vars = {'np': np}
    with open(file_path, 'r') as file:
        exec(file.read(), local_vars)  # Execute the file content with NumPy in scope

        
    channel_groups = local_vars.get('channel_groups')
    if channel_groups is None:
        raise ValueError(f"'channel_groups' not found in {file_path}")

    # Assuming channel_groups is loaded from Step 1
    data = []
    for group_id, group_data in channel_groups.items():
        channels = group_data['channels']
        geometry = group_data['geometry']
        for channel in channels:
            x, y = geometry[channel]
            data.append({
                'group_id': group_id,
                'channel_id': channel,
                'x': x,
                'y': y
            })
    probe_df = pd.DataFrame(data)
    df= probe_df

    grouped = {}
    for channel in channel_list:
        group = df[df['channel_id'] == channel]['group_id'].values[0]
        if group not in grouped:
            grouped[group] = []
        grouped[group].append(channel)
    return grouped

# Find the middle channel_id of each group
def find_middle_channel_per_group(grouped_channels):
    file_path = paths.probe_file()
    # Read the file and parse the dictionary
    local_vars = {'np': np}
    with open(file_path, 'r') as file:
        exec(file.read(), local_vars)  # Execute the file content with NumPy in scope

        
    channel_groups = local_vars.get('channel_groups')
    if channel_groups is None:
        raise ValueError(f"'channel_groups' not found in {file_path}")

    # Assuming channel_groups is loaded from Step 1
    data = []
    for group_id, group_data in channel_groups.items():
        channels = group_data['channels']
        geometry = group_data['geometry']
        for channel in channels:
            x, y = geometry[channel]
            data.append({
                'group_id': group_id,
                'channel_id': channel,
                'x': x,
                'y': y
            })
    probe_df = pd.DataFrame(data)
    df= probe_df  

    middle_channels = {}
    for group, channels in grouped_channels.items():
        group_df = df[df['channel_id'].isin(channels)]
        sorted_df = group_df.sort_values('y', ascending=False).reset_index(drop=True)
        middle_idx = len(sorted_df) // 2
        middle_channel = sorted_df.iloc[middle_idx]['channel_id']
        middle_channels[group] = middle_channel
    return middle_channels

def get_nearest_8_by_position(numbers, target, bad_channels):
    # Filter out values in bad_channels
    filtered_numbers = [num for num in numbers if num not in bad_channels]
    
    # Handle empty cases
    if not filtered_numbers:
        return []
    
    # If target not found, return up to 8 values, padded if needed
    if target not in filtered_numbers:
        result = filtered_numbers[:8]
        if len(result) < 8 and result:
            result.extend([filtered_numbers[-1]] * (8 - len(result)))
        return result
    
    # Initialize result with target
    result = [target]
    target_idx = filtered_numbers.index(target)
    left = target_idx - 1
    right = target_idx + 1
    direction = 'left'  # Start with left
    
    # Sweep left and right alternately
    while len(result) < 8 and (left >= 0 or right < len(filtered_numbers)):
        if direction == 'left' and left >= 0:
            result.append(filtered_numbers[left])
            left -= 1
            direction = 'right'
        elif direction == 'right' and right < len(filtered_numbers):
            result.append(filtered_numbers[right])
            right += 1
            direction = 'left'
        elif left >= 0:  # Right exhausted
            result.append(filtered_numbers[left])
            left -= 1
        elif right < len(filtered_numbers):  # Left exhausted
            result.append(filtered_numbers[right])
            right += 1
    
    # Pad with last element if needed
    if len(result) < 8 and filtered_numbers:
        result.extend([filtered_numbers[-1]] * (8 - len(result)))
    
    return result

# Map the middle channel to the input list
def map_middle_channels_to_input(channel_list, middle_channels):
    file_path = paths.probe_file()
    # Read the file and parse the dictionary
    local_vars = {'np': np}
    with open(file_path, 'r') as file:
        exec(file.read(), local_vars)  # Execute the file content with NumPy in scope

        
    channel_groups = local_vars.get('channel_groups')
    if channel_groups is None:
        raise ValueError(f"'channel_groups' not found in {file_path}")

    # Assuming channel_groups is loaded from Step 1
    data = []
    for group_id, group_data in channel_groups.items():
        channels = group_data['channels']
        geometry = group_data['geometry']
        for channel in channels:
            x, y = geometry[channel]
            data.append({
                'group_id': group_id,
                'channel_id': channel,
                'x': x,
                'y': y
            })
    probe_df = pd.DataFrame(data)
    df= probe_df

    output_list = []
    for channel in channel_list:
        group = df[df['channel_id'] == channel]['group_id'].values[0]
        output_list.append(middle_channels[group])
    return output_list


def get_pkl_files(folder_path):
    all_files = os.listdir(folder_path)
    pkl_files = [f for f in all_files if f.endswith("withDLC.pkl")]
    return pkl_files

def find_run_indices(speed_vector, threshold=0.05):
    starts = []
    stops = []
    is_running = False
    for i, speed in enumerate(speed_vector):
        if speed > threshold and not is_running:
            starts.append(i)
            is_running = True
        elif speed <= threshold and is_running:
            stops.append(i - 1)
            is_running = False
    if is_running:  # If still running at the end
        stops.append(len(speed_vector) - 1)
    return starts, stops


def unit_location_ch(file_path:str=paths.probe_file(), x_input: float = 0.0, y_input: float = 0.0):

    # Read the file and parse the dictionary
    with open(file_path, 'r') as file:
        # If the file starts with "channel_groups =", strip it
        content = file.read().replace("channel_groups =", "").strip()
        channel_groups = ast.literal_eval(content)

    # Now channel_groups contains the dictionary

    # Assuming channel_groups is loaded from Step 1
    data = []
    for group_id, group_data in channel_groups.items():
        channels = group_data['channels']
        geometry = group_data['geometry']
        for channel in channels:
            x, y = geometry[channel]
            data.append({
                'group_id': group_id,
                'channel_id': channel,
                'x': x,
                'y': y
            })

    # Create a DataFrame
    df = pd.DataFrame(data)

    # Sort by group_id and channel_id for clarity (optional)
    dataframe = df.sort_values(by=['group_id', 'channel_id']).reset_index(drop=True)

    # Function to find the nearest channel_id given x and y coordinates

        # Calculate Euclidean distance from input (x, y) to all points in the DataFrame
    distances = np.sqrt((dataframe['x'] - x_input)**2 + (dataframe['y'] - y_input)**2)
    # Find the index of the minimum distance
    nearest_idx = distances.idxmin()
    
    # Return the channel_id at that index
    # Example usage with your input
    channel_id=dataframe.loc[nearest_idx, 'channel_id']
    distance=distances[nearest_idx]

    return channel_id,distance


def pos2speed(t,x,y,filter_speed=True,min_speed=0.05):
    delta_X = np.diff(x)
    delta_Y = np.diff(y)
    sampling_intervals = np.diff(t)
    average_sampling_interval = np.median(sampling_intervals)
    interval = round(average_sampling_interval, 4)
    samplingrate = 1 / interval

    # Set 250-ms Gaussian std
    std_ms = 250
    std_seconds = std_ms / 1000.0  # convert ms to s
    sigma = std_seconds * samplingrate  # convert std in seconds to std in samples
    truncate = 4.0  # keep same truncate value

    # Calculate distances between points
    delta_S = np.sqrt(delta_X**2 + delta_Y**2)
    speeds = delta_S * samplingrate
    speeds = np.insert(speeds, 0, 0)  # pad to preserve array length

    # Apply Gaussian smoothing
    smoothed_speed = gaussian_filter1d(speeds, sigma=sigma, truncate=truncate)

    if filter_speed == True:
        mask = (speeds >= min_speed)
        filtered_smoothed_speed = smoothed_speed[mask]
        filtered_speeds = speeds[mask]
        valid_mask = mask
    else:
        valid_mask = np.ones_like(speeds, dtype=bool)

    xx = x
    yy = y
    tt = t
    x1 = xx[valid_mask]
    y1 = yy[valid_mask]
    t1 = tt[valid_mask]

    combined_array = np.column_stack((t[valid_mask], x[valid_mask], y[valid_mask]))
    raw_pos = np.column_stack((t, x, y))

    return raw_pos, combined_array, valid_mask, speeds[valid_mask], smoothed_speed, filtered_smoothed_speed

def speed_filtered_spikes(spikes_time, t, mask : list = []):
    # Calculate the extended time bins based on median differences
    median_diff = np.median(np.diff(t[1:]))
    t_ = np.append(t[1:], t[1:][-1] + median_diff)

    # Compute the histogram of spikes across these bins
    spikes_in_bin, _ = np.histogram(spikes_time, t_)

    # If a mask is provided, use it; otherwise return all spikes
    if len(mask) > 0.05:
        spk = spikes_in_bin[mask]
    else:
        spk = spikes_in_bin

    return spk

def Speed_filtered_spikes(spikes_time, t, mask=None):
    """
    Filter original spike times based on a mask (e.g., speed condition).
    Parameters:
    - spikes_time: array of spike timestamps
    - t: array of time points corresponding to the mask
    - mask: boolean array or list of indices where the condition (e.g., running) is true
    
    Returns:
    - filtered_spikes: array of original spike times that fall within masked regions
    """
    if mask is None or len(mask) == 0:
        # If no mask is provided, return all spike times
        return spikes_time
    
    # Ensure mask is a boolean array of the same length as t
    if len(mask) != len(t):
        raise ValueError("Mask length must match time array length")

    # Find the time bins each spike falls into
    spike_indices = np.searchsorted(t, spikes_time, side='right') - 1
    
    # Filter spikes where the mask is True
    valid_spikes = (spike_indices >= 0) & (spike_indices < len(mask))
    filtered_spikes = spikes_time[valid_spikes & mask[spike_indices]]
    
    return filtered_spikes


def load_speed_fromNWB(data):
    scaler = MinMaxScaler()
    # Fit and transform the data
    pos = data
    t = data.as_dataframe().index
    scaler = MinMaxScaler(feature_range=(0, 1))
    x = scaler.fit_transform(np.array(pos['x']).reshape(-1, 1)).flatten()
    y = scaler.fit_transform(np.array(pos['y']).reshape(-1, 1)).flatten()

    return np.column_stack((t, x, y))


def load_units_fromNWB(data, unit_num: int = 0):
    units = data
    spikes_time = np.array(units[unit_num].as_series().index)

    return spikes_time

def get_filed_num(matrix):
    # Collect all nonzero values
    distinct_values = set()
    for row in matrix:
        for val in row:
            if val > 0:
                distinct_values.add(val)
    return [v for v in distinct_values]

#def spikes2phase(theta_phase,t,spikestime):

import numpy as np
from scipy import stats

import numpy as np

def calculate_spatial_coherence(place_field_map):
    """
    Calculate spatial coherence of a place field map based on Muller and Kubie (1989).
    Measures first-order spatial autocorrelation without smoothing.
    
    Parameters:
    place_field_map : 2D numpy array
        The place field map with firing rates
    
    Returns:
    float : Spatial coherence value
    """
    # Convert to float and handle potential NaN values
    fmap = np.array(place_field_map, dtype=float)
    if np.all(np.isnan(fmap)):
        return np.nan
        
    # Get dimensions
    rows, cols = fmap.shape
    
    # Create arrays to store values for correlation
    center_values = []
    neighbor_means = []
    
    # Iterate through each pixel (excluding borders)
    for i in range(1, rows-1):
        for j in range(1, cols-1):
            if not np.isnan(fmap[i, j]):
                # Current pixel value
                center = fmap[i, j]
                
                # Get 8 neighboring pixels
                neighbors = [
                    fmap[i-1, j-1], fmap[i-1, j], fmap[i-1, j+1],
                    fmap[i, j-1],                  fmap[i, j+1],
                    fmap[i+1, j-1], fmap[i+1, j], fmap[i+1, j+1]
                ]
                
                # Calculate mean of valid neighbors
                valid_neighbors = [x for x in neighbors if not np.isnan(x)]
                if valid_neighbors:  # Only if there are valid neighbors
                    neighbor_mean = np.mean(valid_neighbors)
                    center_values.append(center)
                    neighbor_means.append(neighbor_mean)
    
    # Calculate correlation if we have enough points
    if len(center_values) > 1:
        coherence = np.corrcoef(center_values, neighbor_means)[0, 1]
        return coherence if not np.isnan(coherence) else np.nan
    else:
        return np.nan
import numpy as np

def calculate_spatial_coherence1(place_field_map):
    """
    Calculate spatial coherence of a place field map based on Muller and Kubie (1989).
    Measures first-order spatial autocorrelation without smoothing.
    
    Parameters:
    place_field_map : 2D numpy array
        The place field map with firing rates
    
    Returns:
    float : Spatial coherence value
    """
    # Convert to float and handle potential NaN values
    fmap = np.array(place_field_map, dtype=float)
    if np.all(np.isnan(fmap)):
        return np.nan
        
    # Get dimensions
    rows, cols = fmap.shape
    
    # Create arrays to store values for correlation
    center_values = []
    neighbor_means = []
    
    # Iterate through each pixel (excluding borders)
    for i in range(1, rows-1):
        for j in range(1, cols-1):
            if not np.isnan(fmap[i, j]):
                # Current pixel value
                center = fmap[i, j]
                
                # Get 8 neighboring pixels
                neighbors = [
                    fmap[i-1, j-1], fmap[i-1, j], fmap[i-1, j+1],
                    fmap[i, j-1],                  fmap[i, j+1],
                    fmap[i+1, j-1], fmap[i+1, j], fmap[i+1, j+1]
                ]
                
                # Calculate mean of valid neighbors
                valid_neighbors = [x for x in neighbors if not np.isnan(x)]
                if valid_neighbors:  # Only if there are valid neighbors
                    neighbor_mean = np.mean(valid_neighbors)
                    center_values.append(center)
                    neighbor_means.append(neighbor_mean)
    
    # Calculate correlation if we have enough points
    if len(center_values) > 1:
        coherence = np.corrcoef(center_values, neighbor_means)[0, 1]
        return coherence if not np.isnan(coherence) else np.nan
    else:
        return np.nan
    
def coherence(map_data, normalize='on'):
    """
    Calculate spatial coherence of a rate map based on Muller and Kubie (1989).
    
    Parameters:
    -----------
    map_data : ndarray
        2D rate map, can contain NaNs which will be replaced with 0
    normalize : str, optional
        Whether to normalize the result using arctanh ('on' or 'off', default='on')
    
    Returns:
    --------
    float
        Coherence value
    
    Notes:
    -----
    Uses zero-padding for border values as in the original MATLAB implementation.
    """
    # Input validation
    if not isinstance(map_data, np.ndarray) or len(map_data.shape) != 2 or map_data.size == 0:
        raise ValueError("map_data must be a non-empty 2D numpy array")
    
    if normalize.lower() not in ['on', 'off']:
        raise ValueError("normalize must be 'on' or 'off'")
    
    # Convert to boolean for normalization check
    do_normalization = normalize.lower() == 'on'
    
    # Create the averaging kernel (1/8 for 8 neighbors)
    K = np.array([[0.125, 0.125, 0.125],
                  [0.125, 0.000, 0.125],
                  [0.125, 0.125, 0.125]])
    
    # Handle NaN values by replacing with 0
    map_data = np.nan_to_num(map_data, nan=0.0)
    
    # Perform 2D convolution with 'same' padding (similar to MATLAB's conv2)
    avg_map = signal.convolve2d(map_data, K, mode='same', boundary='fill', fillvalue=0)
    
    # Flatten arrays for correlation (row-major order like MATLAB's reshape with ')
    map_linear = map_data.T.ravel()
    avg_map_linear = avg_map.T.ravel()
    
    # Calculate Pearson correlation
    z, _ = pearsonr(map_linear, avg_map_linear)
    
    # Apply normalization if requested
    if do_normalization:
        z = np.arctanh(z)
    
    return z


def calculate_spatial_stability(map1, map2):
    """
    Calculate spatial stability between two pre-adjusted place field maps 
    using pixel-wise correlation.
    
    Parameters:
    map1 : 2D numpy array of time-adjusted firing rates from first trial
    map2 : 2D numpy array of time-adjusted firing rates from second trial
    
    Returns:
    float : correlation coefficient
    """
    # Ensure maps have same dimensions
    if map1.shape != map2.shape:
        raise ValueError("Map dimensions must match")
    
    # Flatten the maps to 1D arrays
    rates1 = map1.flatten()
    rates2 = map2.flatten()
    
    # Remove any nan values
    valid_pairs = np.logical_and(~np.isnan(rates1), ~np.isnan(rates2))
    valid_rates1 = rates1[valid_pairs]
    valid_rates2 = rates2[valid_pairs]
    
    # Calculate correlation if we have enough valid data points
    if len(valid_rates1) > 1:
        correlation, _ = stats.pearsonr(valid_rates1, valid_rates2)
        return correlation
    return np.nan


def data_population_vector_correlation(stack1, stack2, full='off', orientation='v'):
    import numpy as np
    """
    Calculates correlation between population vectors.
    
    Parameters:
    -----------
    stack1 : ndarray
        3D matrix representing first population vector (y_bins, x_bins, num_cells)
    stack2 : ndarray
        3D matrix representing second population vector (y_bins, x_bins, num_cells)
    full : str, optional
        'off': returns diagonal elements (2D matrix)
        'on': returns full correlation matrices (3D matrix)
        'vector': returns vector correlation (1D array)
        Default is 'off'
    orientation : str, optional
        'v': vertical (row-wise) processing
        'h': horizontal (column-wise) processing
        Only used when full='vector'. Default is 'v'
    
    Returns:
    --------
    pv_corr : ndarray
        Correlation values (1D, 2D, or 3D array depending on 'full' parameter)
    """
    
    # Define return format constants
    RETURN_2D = 0
    RETURN_3D = 1
    RETURN_1D = 2
    
    # Set default return format and orientation
    return_format = RETURN_2D
    is_orientation_x = False
    
    # Process input parameters
    full = full.lower()
    if full == 'on':
        return_format = RETURN_3D
    elif full == 'vector':
        return_format = RETURN_1D
    
    orientation = orientation.lower()
    if orientation == 'h':
        is_orientation_x = True
    
    if return_format == RETURN_1D and orientation not in ['v', 'h']:
        raise ValueError("Orientation must be 'v' or 'h' when full='vector'")
    
    # Get dimensions
    y_bins1, x_bins1, num_cells1 = stack1.shape
    y_bins2, x_bins2, num_cells2 = stack2.shape
    
    num_cells = min(num_cells1, num_cells2)
    num_x_bins = min(x_bins1, x_bins2)
    num_y_bins = min(y_bins1, y_bins2)
    
    if num_cells1 != num_cells2:
        print(f"Warning: Population vectors have different sizes: {num_cells1} vs {num_cells2}")
    
    # Initialize output array
    if return_format == RETURN_1D:
        pv_corr = np.zeros(num_x_bins if is_orientation_x else num_y_bins)
    elif return_format == RETURN_2D:
        pv_corr = np.zeros((num_y_bins, num_x_bins))
    else:  # RETURN_3D
        pv_corr = np.zeros((x_bins1, x_bins2, num_y_bins))
    
    num_bins = num_x_bins if is_orientation_x else num_y_bins
    
    # Main correlation calculation
    for i in range(num_bins):
        if is_orientation_x:
            stack1d_left = stack1[:, i, :num_cells]  # column
            stack1d_right = stack2[:, i, :num_cells]
        else:
            stack1d_left = stack1[i, :, :num_cells]  # row
            stack1d_right = stack2[i, :, :num_cells]
        
        if return_format == RETURN_1D:
            if is_orientation_x:
                reshaped_left = stack1d_left.reshape(-1)
                reshaped_right = stack1d_right.reshape(-1)
            else:
                reshaped_left = stack1d_left.reshape(-1)
                reshaped_right = stack1d_right.reshape(-1)
        else:
            # Reshape to (num_cells, num_bins) for correlation
            reshaped_left = stack1d_left.T
            reshaped_right = stack1d_right.T
        
        # Calculate correlation
        if return_format == RETURN_3D:
            corr_matrix = np.corrcoef(reshaped_left, reshaped_right)
            # Extract only the relevant part (first half vs second half)
            pv_corr[:, :, i] = corr_matrix[:reshaped_left.shape[1], 
                                         reshaped_left.shape[1]:]
            
        elif return_format == RETURN_2D:
            corr_matrix = np.corrcoef(reshaped_left, reshaped_right)
            diag_vals = np.diag(corr_matrix[:reshaped_left.shape[1], 
                                          reshaped_left.shape[1]:])
            pv_corr[i, :len(diag_vals)] = diag_vals
            pv_corr[i, np.isnan(pv_corr[i])] = 0
            
        else:  # RETURN_1D
            corr_val = np.corrcoef(reshaped_left, reshaped_right)[0, 1]
            pv_corr[i] = corr_val if not np.isnan(corr_val) else 0
    
    return pv_corr


# 1. Band-pass filter (6-11 Hz)
def butter_bandpass(lowcut, highcut, fs, order=4):
    fs = 1250
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = signal.filtfilt(b, a, data)  # forward-backward filtering, avoids a phase shift
    return y

def smooth2ripple(data2smooth, fs=1250):
	channels = range(np.shape(data2smooth)[1])
    
	for channel in channels:
		# Since data is in float16 type, we make it smaller to avoid overflows
		# and then we restore it.
		# Mean and std use float64 to have enough space
		# Then we convert the data back to float16
		lfp_filtered = bandpass_filter(data2smooth[:, channel], 160, 225, fs)
		data2smooth[:, channel] = lfp_filtered.astype('float16')
	
	return data2smooth


# ================================================================================================
# tracking_plot
# ================================================================================================
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import math
from scipy.ndimage.measurements import center_of_mass
import cr_ca1_analysis.spatial as mapp

def plot_path(x, y, t, box_size, spike_times=None,
              color='grey', alpha=0.5, origin='upper',
              spike_color='r', rate_markersize=False, markersize=10.,
              animate=False, ax=None):
    """
    Plot path visited

    Parameters
    ----------
    x : array
        1d vector of x positions
    y : array
        1d vector of y positions
    t : array
        1d vector of time at x, y positions
    spike_times : array
    box_size : scalar
        size of spatial 2d square
    color : path color
    alpha : opacity of path
    spike_color : spike marker color
    rate_markersize : bool
        scale marker size to firing rate
    markersize : float
        size of spike marker
    animate : bool
    ax : matplotlib axes

    Returns
    -------
    out : ax
    """
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(
            111, xlim=[0, box_size], ylim=[0, box_size], aspect=1)

    ax.plot(x, y, c=color, alpha=alpha)
    if spike_times is not None:
        spikes_in_bin, _ = np.histogram(spike_times, t)
        is_spikes_in_bin = spikes_in_bin > 0

        if rate_markersize:
            markersize = spikes_in_bin[is_spikes_in_bin] * markersize
        ax.scatter(x[:-1][is_spikes_in_bin], y[:-1][is_spikes_in_bin],
                   facecolor=spike_color, edgecolor=spike_color,
                   s=markersize)

    ax.grid(False)
    if origin == 'upper':
        ax.invert_yaxis()
    return ax


def animate_path(x, y, t, box_size, spike_times=None,
              color='grey', alpha=0.5, origin='upper',
              spike_color='r', rate_markersize=False, markersize=10.,
              animate=False, ax=None, title=''):
    """
    Plot path visited

    Parameters
    ----------
    x : array
        1d vector of x positions
    y : array
        1d vector of y positions
    t : array
        1d vector of time at x, y positions
    spike_times : array
    box_size : scalar
        size of spatial 2d square
    color : path color
    alpha : opacity of path
    spike_color : spike marker color
    rate_markersize : bool
        scale marker size to firing rate
    markersize : float
        size of spike marker
    animate : bool
    ax : matplotlib axes

    Returns
    -------
    out : ax
    """
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(
            111, xlim=[0, box_size], ylim=[0, box_size], aspect=1)
    if spike_times is not None:
        spikes_in_bin, _ = np.histogram(spike_times, t)
        is_spikes_in_bin = np.array(spikes_in_bin, dtype=bool)

        if rate_markersize:
            markersizes = spikes_in_bin[is_spikes_in_bin]*markersize
        else:
            markersizes = markersize*np.ones(is_spikes_in_bin.size)
    ax.set_title(title)
    ax.grid(False)
    if origin == 'upper':
        ax.invert_yaxis()
    import time
    plt.show()
    for idx, x, y, active, msize in zip(range(len(x)), x, y):
        ax.plot(x, y, c=color, alpha=alpha)
        if spike_times is not None:
            if is_spikes_in_bin[idx]:
                ax.scatter(x, y, facecolor=spike_color, edgecolor=spike_color,
                           s=markersizes[idx])
        time.sleep(0.1)  # plt.pause(0.0001)
        plt.draw()
    return ax


def plot_head_direction_rate(spike_times, ang_bins, rate_in_ang, projection='polar',
                             normalization=False, ax=None, color='k'):
    """


    Parameters
    ----------
    spike_times : neo.SpikeTrain
    ang_bins : angular bin_size
        ang_bins must be in degrees
    rate_in_ang :
    projection : 'polar' or None
    normalization :
    group_name
    ax : matplotlib axes
    mask_unvisited : True: mask bins which has not been visited

    Returns
    -------
    out : ax
    """
    import math
    if normalization:
        rate_in_ang = normalize(rate_in_ang, mode='minmax')  # noqa: F821 - never defined in the source: normalize
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection=projection)
    bin_size = ang_bins[1] - ang_bins[0]
    if projection is None:
        ax.set_xticks(range(0, 360 + 60, 60))
        ax.set_xlim(0, 360)
    elif projection == 'polar':
        ang_bins = [math.radians(deg) for deg in ang_bins]
        bin_size = math.radians(bin_size)
        ax.set_xticks([0, np.pi])
    ax.bar(ang_bins, rate_in_ang, width=bin_size, color=color)
    return ax


def plot_ratemap(x, y, t, spike_times, box_size=[1.0, 1.0], bin_size=0.05,
                 vmin=0, ax=None, smoothing=.05,
                 origin='upper', cmap='hot'):
    """


    Parameters
    ----------
    x : 1d vector of x positions
    y : 1d vector of y positions
    t : 1d vector of time at x, y positions
    spike_times : array
    bin_size : size of spatial 2d square bins
    vmin : color min
    ax : matplotlib axes
    mask_unvisited : True: mask bins which has not been visited

    Returns
    -------
    out : axes
    """
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, xlim=[0, 1], ylim=[0, 1], aspect=1)
    print("here")
    maps = mapp.SpatialMap(box_size=box_size, bin_size=bin_size,smoothing=smoothing)
    rate_map = maps.rate_map(x, y, t, spike_times)
    ax.imshow(rate_map, interpolation='none', origin=origin,
              extent=(0, 1, 0, 1), vmin=vmin, cmap=cmap,ax=ax)
    ax.set_title('%.2f Hz' % np.nanmax(rate_map))
    ax.grid(False)
    return ax


def plot_ratemap_ax(x, y, t, spike_times, box_size=[1.0, 1.0], bin_size=0.05, vmin=0, 
                 ax=None, smoothing=0.05, origin='upper', cmap='hot',plot=True):
    """
    Parameters
    ----------
    x : 1d vector of x positions
    y : 1d vector of y positions
    t : 1d vector of time at x, y positions
    spike_times : array
    box_size : size of spatial domain [width, height]
    bin_size : size of spatial 2d square bins
    vmin : color min
    ax : matplotlib axes (if None, creates a new figure)
    smoothing : Gaussian smoothing sigma
    origin : 'upper' or 'lower' for imshow
    cmap : colormap for imshow

    Returns
    -------
    out : axes
    """

    maps = mapp.SpatialMap(box_size=box_size, bin_size=bin_size, smoothing=smoothing)
    rate_map = maps.rate_map(x, y, t, spike_times)
    
    if plot:
        # Draw imshow on the given ax
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, xlim=[0, 1], ylim=[0, 1], aspect=1)
        
        ax.imshow(rate_map, interpolation='none', origin=origin,
                extent=(0, 1, 0, 1), vmin=vmin, cmap=cmap)
        ax.set_title('%.2f Hz' % np.nanmax(rate_map))
        ax.grid(False)
        return rate_map
    else:
        return rate_map


def plot_occupancy(x, y, t, bin_size=0.05, box_size=1,
                  vmin=0, ax=None, convolve=True,
                  origin='upper', cmap='jet'):
    """


    Parameters
    ----------
    x : 1d vector of x positions
    y : 1d vector of y positions
    t : 1d vector of time at x, y positions
    spike_times : one neo.SpikeTrain
    bin_size : size of spatial 2d square bins
    vmin : color min
    ax : matplotlib axes
    mask_unvisited : True: mask bins which has not been visited

    Returns
    -------
    out : axes
    """
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, xlim=[0, 1], ylim=[0, 1], aspect=1)

    occ_map = mapp.occupancy_map(x, y, t, bin_size=bin_size, 
                             box_size=box_size, convolve=convolve)
    cax = ax.imshow(occ_map.T, interpolation='none', origin=origin,
                   extent=(0, 1, 0, 1), vmin=vmin, cmap=cmap, aspect='auto')
    ax.grid(False)
    return cax, np.nanmax(occ_map)


# ================================================================================================
# place-cell measures
# ================================================================================================
def running_position(position_cord, smoothed_speed):
    """Running epochs and the positions inside them.

    ``position_cord`` is the array of ``load_speed_fromNWB`` (time, x, y) and ``smoothed_speed``
    the speed at each of its samples (that of ``pos2speed``, or the unsmoothed speed of
    ``position_speed``). Returns the epochs with speed > 0.05 (``find_run_indices``) as
    a pynapple ``IntervalSet`` and the positions restricted to them as a DataFrame with the columns
    ``X`` and ``Y`` and the time as index.
    """
    import pynapple as nap

    time_stemp = position_cord[:,0]
    starts,stops = find_run_indices(smoothed_speed, threshold=0.05)
    run_ep = nap.IntervalSet(start=time_stemp[starts], end=time_stemp[stops], time_units='s')
    positions = nap.TsdFrame(t=position_cord[:,0], d=position_cord[:,1:3], columns=['X', 'Y'])
    speed_filtered = positions.restrict(run_ep).as_dataframe()
    return run_ep, speed_filtered


def shuffule_spi_test(x, y, times, spikes_times, n_itters, n_jobs=-1):
    """Spatial scores of time-shifted spike trains.

    In each of ``n_itters`` iterations all spikes are shifted by one random time between 0 and the
    median of ``times``; a spike shifted past the last spike is moved to (last spike - shifted
    time), which lies before the first position sample and so drops out of the map. The rate map
    (20 x 20 bins, smoothing 0.05) of the shifted train gives the information rate, the information
    content, the sparsity and the selectivity (``map_stats_pdf``).

    The shifts are drawn with ``random.uniform`` before the iterations are run in ``n_jobs``
    processes, so that ``random.seed`` fixes them.

    Returns four lists of length ``n_itters``.
    """
    from joblib import Parallel, delayed

    maps = SpatialMap(box_size=[1.0, 1.0], bin_size=0.05, smoothing=0.05)
    x, y, times = np.asarray(x), np.asarray(y), np.asarray(times)
    max_shift = np.median(times)
    occupancy_map = maps.occupancy_map(x, y, times, mask_zero_occupancy=False)
    px = occupancy_map / np.sum(occupancy_map)
    spikes = np.asarray(spikes_times, dtype=float)
    values = [random.uniform(0, max_shift) for _ in range(n_itters)]
    if len(spikes) == 0:
        return [np.nan] * n_itters, [np.nan] * n_itters, [np.nan] * n_itters, [np.nan] * n_itters

    def single_iteration(value):
        shifted = spikes + value
        new_spikes_times = np.where(shifted < spikes[-1], shifted, spikes[-1] - shifted)
        rate_map = maps.rate_map(x, y, times, new_spikes_times)
        information, sparsity, selectivity, mean_rate = map_stats_pdf(rate_map, px)
        return (information['rate'], information['content'], sparsity, selectivity)

    if n_jobs == 1:
        results = [single_iteration(value) for value in values]
    else:
        results = Parallel(n_jobs=n_jobs)(delayed(single_iteration)(value) for value in values)

    result_info_rate = [r[0] for r in results]
    result_content_rate = [r[1] for r in results]
    result_sparsity_rate = [r[2] for r in results]
    result_selectivity_rate = [r[3] for r in results]

    return result_info_rate, result_content_rate, result_sparsity_rate, result_selectivity_rate


def position_speed(t, x, y):
    """Speed at each position sample, not smoothed: the ``speeds`` of ``pos2speed`` before its
    mask (distance to the sample before, times the sampling rate; 0 for the first sample)."""
    interval = round(np.median(np.diff(t)), 4)
    speeds = np.sqrt(np.diff(x)**2 + np.diff(y)**2) * (1 / interval)
    return np.insert(speeds, 0, 0)


def half_session_stability(x, y, t, s, smoothing=0.05):
    """Correlation of the rate maps (20 x 20 bins) of the two halves of the session, split at the
    middle of the time axis (``masked_corrcoef2d``). ``x``, ``y``, ``t`` are the positions and
    ``s`` the spike times inside the running epochs."""
    # Get the midpoint time value
    midpoint = (t[0] + t[-1]) / 2

    # Split t, x, y into first and second halves
    mask_first_half = t < midpoint
    mask_second_half = t >= midpoint

    t_first_half = t[mask_first_half]
    x_first_half = x[mask_first_half]
    y_first_half = y[mask_first_half]

    t_second_half = t[mask_second_half]
    x_second_half = x[mask_second_half]
    y_second_half = y[mask_second_half]

    # Split spikes times s using the same midpoint value
    s_first_half = s[s < midpoint]
    s_second_half = s[s >= midpoint]

    maps = SpatialMap(box_size=[1.0, 1.0], bin_size=0.05, smoothing=smoothing)
    rate_map_first_half = maps.rate_map(x_first_half, y_first_half, t_first_half, s_first_half)
    rate_second_half = maps.rate_map(x_second_half, y_second_half, t_second_half, s_second_half)

    return masked_corrcoef2d(rate_map_first_half, rate_second_half).data[0][1]


def place_cell_measures(x, y, t, s, n_shuffles=1000, n_jobs=-1):
    """Spatial measures of one unit from its spikes and the positions during running.

    The body of the unit loop of ``run_functional_place_cells``. All maps have 20 x 20 bins of a
    1 x 1 box.

    - ``stability_ma``: ``half_session_stability`` with smoothing 0.05;
    - ``Coherence``: ``coherence`` of the unsmoothed rate map;
    - ``Fields_number`` and ``Field_size``: fields of the smoothed rate map
      (``separate_fields_by_dilation``, at least 9 bins); the size is that of the first field in
      percent of the bins;
    - ``Information_rate``, ``Information_content_rate``, ``Sparsity``, ``Selectivity`` and
      ``Averate_rate``: ``map_stats_pdf`` of the smoothed rate map and the occupancy;
    - ``Boarder_score``: ``border_scores_border_score`` of the smoothed rate map and its fields;
    - ``Information_rate_shuffle``, ``Information_content_rate_shuffle``, ``Sparsity_shuffle``
      and ``Selectivity_shuffle``: ``shuffule_spi_test`` with ``n_shuffles`` iterations.

    Parameters
    ----------
    x, y, t : positions and their times inside the running epochs (``running_position``)
    s : spike times inside the running epochs

    Returns a dict with the names above.
    """
    out = {}
    maps1 = SpatialMap(box_size=[1.0, 1.0], bin_size=0.05, smoothing=0)
    rate_map1 = maps1.rate_map(x, y, t, s)

    maps = SpatialMap(box_size=[1.0, 1.0], bin_size=0.05, smoothing=0.05)
    out['stability_ma'] = half_session_stability(x, y, t, s, smoothing=0.05)

    out['Coherence'] = coherence(rate_map1, normalize='on')

    rate_map = maps.rate_map(x, y, t, s)
    fields = separate_fields_by_dilation(rate_map, 
                                    minimum_field_area=9)
    fiesld_afremoval_array = remove_fields_by_area(fields, minimum_field_area=9)
    fiesld_afremoval=fiesld_afremoval_array.flatten()
    fileds_num = len(np.unique(fiesld_afremoval.flatten()))-1
    fileds_size = len(fiesld_afremoval[np.where(fiesld_afremoval==1)])/len(fiesld_afremoval) * 100
    out['Fields_number'] = fileds_num
    out['Field_size'] = fileds_size
    occupancy_map = maps.occupancy_map(x, y, t, mask_zero_occupancy=False)
    px = occupancy_map/np.sum(occupancy_map)
    out['Information_rate'] = map_stats_pdf(rate_map,px)[0]['rate']
    out['Information_content_rate'] = map_stats_pdf(rate_map,px)[0]['content']
    out['Averate_rate'] = map_stats_pdf(rate_map,px)[3]
    out['Sparsity'] = map_stats_pdf(rate_map,px)[1]
    out['Selectivity'] = map_stats_pdf(rate_map,px)[2]
    out['Boarder_score'] = border_scores_border_score(rate_map, fiesld_afremoval_array)
    result_info_rate, result_content_rate, result_sparsity_rate, result_selectivity_rate = shuffule_spi_test(list(x),
                                                                                                    list(y),
                                                                                                    list(t), 
                                                                                                    list(s), 
                                                                                                    n_shuffles, n_jobs=n_jobs)
    out['Information_rate_shuffle'] = result_info_rate
    out['Information_content_rate_shuffle'] = result_content_rate
    out['Sparsity_shuffle'] = result_sparsity_rate
    out['Selectivity_shuffle'] = result_selectivity_rate
    return out


def shuffling_test(final_df):
    """``h_0_place_cell`` of each row: 1 where ``Information_content_rate`` is above the 95th
    percentile of ``Information_content_rate_shuffle``, else 0."""
    h_0_place_cell = []
    for i in range(len(final_df)):
        quantile_975 = np.nanpercentile(np.array(final_df['Information_content_rate_shuffle'].iloc[i][:]), 95)
        if final_df['Information_content_rate'].iloc[i] > quantile_975:
            h_0_place_cell.append(1)
        else:
            h_0_place_cell.append(0)
    return pd.Series(h_0_place_cell, index=final_df.index, dtype=object)



# ================================================================================================
# functional_place_cells
# ================================================================================================
"""Place-cell measures (stability, in-field peak firing) added to the functional-properties table.

Needs the data to run; the data locations are read from `cr_ca1_analysis.paths`.
"""


def run_functional_place_cells():
    # %% [0]
    import os 
    import pandas as pd
    import numpy as np
    import pynapple as nap
    from cr_ca1_analysis.spatial import pos2speed, speed_filtered_spikes, load_speed_fromNWB, load_units_fromNWB, get_filed_num, Speed_filtered_spikes, find_run_indices
    from cr_ca1_analysis.spatial import plot_ratemap_ax, plot_path
    import cr_ca1_analysis.spatial as mapp
    from cr_ca1_analysis.spatial import masked_corrcoef2d, nancorrelate2d, fftcorrelate2d
    from cr_ca1_analysis.spatial import border_scores_border_score as border_score
    from cr_ca1_analysis.spatial import prob_dist, information_specificity, information_rate, sparsity, map_stats_pdf, shuffule_spi
    from cr_ca1_analysis.spatial import separate_fields_by_laplace, separate_fields_by_dilation, find_peaks, separate_fields_by_laplace_of_gaussian, calculate_field_centers, distance_to_edge_function, remove_fields_by_area, map_pass_to_unit_circle, which_field, compute_crossings

    # %% [1]
    ## file loadings
    import pandas as pd
    from turtle import color
    from tqdm import tqdm
    import warnings

    df_loaded = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements.pkl'))
    base_folser = paths.data("nwb/test4neo")
    nwb_files = np.unique(df_loaded["session_id"])
    all_tabbles = []

    for i in range(len(nwb_files)):
        df_temp = df_loaded[df_loaded['session_id']==nwb_files[i]]
        npdata = nap.load_file(fr"{base_folser}/{nwb_files[i]}")
        position_cord = load_speed_fromNWB(npdata['XY_mid_brain'])
        raw_pos,combined_array, mask,speeds,smoothed_speed,filtered_speed = pos2speed(position_cord[:,0], # times
                                    position_cord[:,1], # x
                                    position_cord[:,2], # y
                                    filter_speed=True, 
                                    min_speed = 0.05)
        run_ep, speed_filtered = running_position(position_cord, smoothed_speed)
        df_temp['Information_rate'] = None
        df_temp['Information_content_rate'] = None
        df_temp['Sparsity'] = None
        df_temp['Selectivity'] = None
        df_temp['Averate_rate'] = None
        df_temp['Information_rate_shuffle'] = None
        df_temp['Information_content_rate_shuffle'] = None
        df_temp['Sparsity_shuffle'] = None
        df_temp['Selectivity_shuffle'] = None
        df_temp['Fields_number'] = None
        df_temp['Field_size'] = None
        df_temp['Boarder_score'] = None
        df_temp['Coherence'] = None
        df_temp['stability_ma']= None
        warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)
        warnings.filterwarnings('ignore', category=FutureWarning)
        for i in tqdm(range(len(df_temp)), desc="Processing rows"):  
            row = df_temp.iloc[[i]]
            spikes_time = list(row['spike_times'].values[0])
            temp = nap.Ts(spikes_time, time_units='s')
            spikes_time_speed_filtered = temp.restrict(run_ep)
            measures = place_cell_measures(speed_filtered['X'].values, speed_filtered['Y'].values, speed_filtered.index.values, spikes_time_speed_filtered.times(), n_shuffles=1000)
            for name, value in measures.items():
                df_temp[name].iloc[i] = value
        all_tabbles.append(df_temp)
    final_df = pd.concat(all_tabbles, ignore_index=True)
    final_df['h_0_place_cell'] = shuffling_test(final_df)

    # Optional: Save to file
    final_df.to_pickle(paths.project('tables/functional_properties_with_python_measurements_with_stability.pkl'))

    # %% [2]
    ## file loadings
    import pandas as pd
    from tqdm import tqdm
    import warnings
    import numpy as np
    import pynapple as nap

    df_loaded = pd.read_pickle(paths.project('tables/functional_properties_with_python_measurements_pycirc.pkl'))
    base_folser = paths.data("nwb/test4neo/NWBs")
    nwb_files = np.unique(df_loaded["session_id"])
    all_tabbles = []

    for i in range(len(nwb_files)):
        df_temp = df_loaded[df_loaded['session_id']==nwb_files[i]]
        npdata = nap.load_file(fr"{base_folser}/{nwb_files[i]}")
        position_cord = load_speed_fromNWB(npdata['XY_mid_brain'])
        raw_pos,combined_array, mask,speeds,smoothed_speed,filtered_speed = pos2speed(position_cord[:,0], # times
                                    position_cord[:,1], # x
                                    position_cord[:,2], # y
                                    filter_speed=True, 
                                    min_speed = 0.05)
        time_stemp = position_cord[:,0]
        starts,stops = find_run_indices(smoothed_speed, threshold=0.05)
        run_ep = nap.IntervalSet(start=time_stemp[starts], end=time_stemp[stops], time_units='s')
        positions = nap.TsdFrame(t=position_cord[:,0], d=position_cord[:,1:3], columns=['X', 'Y'])
        speed_filtered = positions.restrict(run_ep).as_dataframe()

        df_temp['in_field_peak_rate']= None
        warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)
        warnings.filterwarnings('ignore', category=FutureWarning)
        for i in tqdm(range(len(df_temp)), desc="Processing rows"):  
            row = df_temp.iloc[[i]]
            spikes_time = list(row['spike_times'].values[0])
            temp = nap.Ts(spikes_time, time_units='s')
            spikes_time_speed_filtered = temp.restrict(run_ep)
            maps1 = mapp.SpatialMap(box_size=[1.0, 1.0], bin_size=0.05, smoothing=0.1)
            rate_map1 = maps1.rate_map(speed_filtered['X'].values, speed_filtered['Y'].values, speed_filtered.index.values, spikes_time_speed_filtered.times())

            df_temp['in_field_peak_rate'].iloc[[i]] = rate_map1.max()

        all_tabbles.append(df_temp)
    final_df = pd.concat(all_tabbles, ignore_index=True)


    # Optional: Save to file
    final_df.to_pickle(paths.project('tables/in_field_peak_firing.pkl'))

    # %% [3]
    final_df['in_field_peak_rate']

    # %% [7]
    file = '63383_2024-07-30_12-33-52_A_phy_k_manual.nwb'

    df_temp = df_loaded[df_loaded['session_id']==file]
    npdata = nap.load_file(fr"{base_folser}/{file}")
    position_cord = load_speed_fromNWB(npdata['XY_mid_brain'])
    raw_pos,combined_array, mask,speeds,smoothed_speed,filtered_speed = pos2speed(position_cord[:,0], # times
                                position_cord[:,1], # x
                                position_cord[:,2], # y
                                filter_speed=True, 
                                min_speed = 0.05)

    time_stemp = position_cord[:,0]
    starts,stops = find_run_indices(smoothed_speed, threshold=0.05)
    run_ep = nap.IntervalSet(start=time_stemp[starts], end=time_stemp[stops], time_units='s')
    positions = nap.TsdFrame(t=position_cord[:,0], d=position_cord[:,1:3], columns=['X', 'Y'])
    speed_filtered = positions.restrict(run_ep).as_dataframe()

    df_temp['Information_rate'] = None
    df_temp['Information_content_rate'] = None
    df_temp['Sparsity'] = None
    df_temp['Selectivity'] = None
    df_temp['Averate_rate'] = None
    df_temp['Information_rate_shuffle'] = None
    df_temp['Information_content_rate_shuffle'] = None
    df_temp['Sparsity_shuffle'] = None
    df_temp['Selectivity_shuffle'] = None
    df_temp['Fields_number'] = None
    df_temp['Field_size'] = None
    df_temp['Boarder_score'] = None
    df_temp['Coherence'] = None


    warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)
    warnings.filterwarnings('ignore', category=FutureWarning)
    for i in tqdm(range(len(df_temp)), desc="Processing rows"):

        row = df_temp.iloc[[i]]
        spikes_time = list(row['spike_times'].values[0])
        temp = nap.Ts(spikes_time, time_units='s')
        spikes_time_speed_filtered = temp.restrict(run_ep)
        maps1 = mapp.SpatialMap(box_size=[1.0, 1.0], bin_size=0.05, smoothing=0)
        rate_map1 = maps1.rate_map(speed_filtered['X'].values, speed_filtered['Y'].values, speed_filtered.index.values, spikes_time_speed_filtered.times())
        df_temp['Coherence'].iloc[i] = coherence(rate_map1, normalize='on')

        maps = mapp.SpatialMap(box_size=[1.0, 1.0], bin_size=0.05, smoothing=0.05)
        rate_map = maps.rate_map(speed_filtered['X'].values, speed_filtered['Y'].values, speed_filtered.index.values, spikes_time_speed_filtered.times())
        fields = separate_fields_by_laplace(rate_map, 
                                        minimum_field_area=9)
        fiesld_afremoval_array = remove_fields_by_area(fields, minimum_field_area=9)
        fiesld_afremoval=fiesld_afremoval_array.flatten()
        fileds_num = len(np.unique(fiesld_afremoval.flatten()))-1
        fileds_size = len(fiesld_afremoval[np.where(fiesld_afremoval==1)])/len(fiesld_afremoval) * 100
        df_temp['Fields_number'].iloc[i] = fileds_num
        df_temp['Field_size'].iloc[i] = fileds_size
        occupancy_map = maps.occupancy_map(speed_filtered['X'].values, speed_filtered['Y'].values, speed_filtered.index.values, mask_zero_occupancy=False)

        px = occupancy_map/np.sum(occupancy_map)
        df_temp['Information_rate'].iloc[[i]] = map_stats_pdf(rate_map,px)[0]['rate']
        df_temp['Information_content_rate'].iloc[[i]] = map_stats_pdf(rate_map,px)[0]['content']

        df_temp['Averate_rate'].iloc[[i]]=map_stats_pdf(rate_map,px)[3]
        df_temp['Sparsity'].iloc[[i]] = map_stats_pdf(rate_map,px)[1]
        df_temp['Selectivity'].iloc[[i]] = map_stats_pdf(rate_map,px)[2]
        try:
            df_temp['Boarder_score'].iloc[[i]] = border_score(rate_map, fiesld_afremoval_array)
        except Exception as e:
            df_temp['Boarder_score'].iloc[[i]] = None

        result_info_rate, result_content_rate, result_sparsity_rate, result_selectivity_rate = shuffule_spi_test(list(speed_filtered['X'].values),
                                                                                                        list(speed_filtered['Y'].values),
                                                                                                        list(speed_filtered.index.values), 
                                                                                                        list(spikes_time_speed_filtered.times()), 
                                                                                                        1000)
        df_temp['Information_rate_shuffle'].iloc[i] = result_info_rate
        df_temp['Information_content_rate_shuffle'].iloc[i] = result_content_rate
        df_temp['Sparsity_shuffle'].iloc[i] = result_sparsity_rate
        df_temp['Selectivity_shuffle'].iloc[i] = result_selectivity_rate

    # %% [8]
    from scipy.signal import convolve2d
    from scipy.stats import pearsonr
    from argparse import ArgumentParser
    import argparse
    import random
    # coherence and shuffule_spi_test are functions of this module


STEPS = ("functional_place_cells",)


if __name__ == "__main__":
    from cr_ca1_analysis import command_line

    raise SystemExit(command_line("spatial"))
