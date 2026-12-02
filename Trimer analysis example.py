import numpy as np
import matplotlib.pyplot as plt
import skimage as ski
import os
import skimage.morphology as morph
import scipy.optimize as opt
from scipy.ndimage import label
from scipy.ndimage import gaussian_filter
import matplotlib.ticker as ticker
import sys

###############################################################################################################################
# !!! To be defined before execution !!!
###############################################################################################################################

# Absolute path of file location
path = '.../Example data trimers/'
if not os.path.exists(path):
    sys.exit("ERROR: Define the absolute path where <Example data trimers> is located.")

# Save plots of analyzed data
save_plots = True

###############################################################################################################################
###############################################################################################################################

path_wl = path + 'fluorescence data/wl.npz'
path_LR = path + 'fluorescence data/LR.npz'
path_LRrot = path + 'fluorescence data/LRrot.npz'
path_LR_hI = path + 'fluorescence data/hI.npz'

save_path = path + 'PROCESSED/'
if not os.path.exists(save_path):
    os.makedirs(save_path)
###############################################################################################################################

# Fixed parameters
###############################################################################################################################
# Flip image along y axis
flip_image = True

Sigma_min = 1.5  # Minimum Std deviation for Gaussioan fits
Sigma_max = 3.  # Maximum Std deviation for Gaussioan fits

Min_dist = 7  # Minimum distance allowed between emitters

threshold_detection = 0.03  # Threshold used for emitter detection

lwindow = 21  # Applied size of sub-images for single emitters used for analysis (number of pixels)
dd = int(lwindow * 0.5)

QE = 0.76  # Detector quantum efficiency (Hamamatsu OrcaFusion, for 680 nm wavelength)
e_conv = 0.24  # Detector counts to photons conversion factor
fac_conv = e_conv / QE  # Conversion factor

t_exp = 200  # Camera exposure time (ms)
conv_flux = 1000. / t_exp  # Conversion from number of photons to photon flux (number of photons per second)

p_cal = 0.794  # Leakage factor between L and R channel (That is, 20.6% leakage between channels, determined from calibration measurement)
fac_cal = 1. / (2. * p_cal - 1.)  # Correction factor to be applied on g_lum accounting for leakage
###############################################################################################################################


def threshold_windows(image, _thresh):
    _mask = (image > _thresh)
    _mask = morph.remove_small_objects(_mask, min_size=1000)
    _mask = morph.remove_small_holes(_mask, area_threshold=10000)
    return _mask


def wl_callback(wl_in):

    """
    Get L / R windows from white light image
    """

    # Binarize to define the areas of interest.
    _mask = threshold_windows(wl_in, 160)
    # _mask = threshold_windows(wl_in, 140)

    # Detect properties
    # e.g. 'centroid','orientation','axis_major_length','axis_minor_length','bbox'
    properties = ('centroid', 'bbox')
    propsW = ski.measure.regionprops_table(ski.measure.label(_mask), properties=properties)

    # Read the centroids
    centroids_w = np.round(np.array([propsW['centroid-0'], propsW['centroid-1']])).astype(int)

    # Rigid shift to translate coordinates from L to R window
    _rigid_shift = np.array(centroids_w[:, 1] - centroids_w[:, 0])

    _height = propsW['bbox-2'][0] - propsW['bbox-0'][0]
    _width = propsW['bbox-3'][0] - propsW['bbox-1'][0]

    # Corner coordinates of upper (L) window
    _box1 = np.zeros(4, dtype=int)
    _box1[0] = propsW['bbox-0'][0]
    _box1[1] = propsW['bbox-1'][0]
    _box1[2] = propsW['bbox-2'][0]
    _box1[3] = propsW['bbox-3'][0]

    print('L/R window dimensions: ' + str(_height) + ' x ' + str(_width) + ' pixels')

    return _mask, _width, _height, _box1, _rigid_shift


def gaussian_two_dim(xy, amplitude, xo, yo, sigma, offset):
    x, y = xy
    xo = float(xo)
    yo = float(yo)
    g = amplitude * np.exp(-((x - xo) ** 2 + (y - yo) ** 2) / (2 * sigma ** 2)) + offset
    return g.ravel()


def _gaussian_fit_with_filter(_image_in, _sigma_min, _sigma_max, _save_bool, _save_name, _plot_max, _plot_min):

    """
    :param _image_in: Input image to apply Gaussian fitting to
    :param _sigma_min: Minimum Std deviation of PSF fit
    :param _sigma_max: Maximum Std deviation of PSF fit
    :param _save_bool: Choose saving PSF fit image
    :param _save_name: Absolute path for saving PSF fit image
    :param _plot_max: Maximum value to apply on color scaling of PSF fit image
    :param _plot_min: Minimum value to apply on color scaling of PSF fit image
    :return: Estimated photon numbers, estimated background offset, refined x and y coordinates
    """

    _photon_numbers = -1
    _offset_opt = 0
    _x_coord = 0
    _y_coord = 0

    _n_pix, _ = _image_in.shape

    if len(_image_in) > 0:

        _x = np.linspace(0, _n_pix - 1, _n_pix)
        _y = np.linspace(0, _n_pix - 1, _n_pix)
        _x, _y = np.meshgrid(_x, _y)

        _offset = np.min(_image_in)

        _sub = _image_in[int(_n_pix / 2) - int(_n_pix / 4):int(_n_pix / 2) + int(_n_pix / 4) + 1,
                         int(_n_pix / 2) - int(_n_pix / 4):int(_n_pix / 2) + int(_n_pix / 4) + 1]
        _xy = np.where(_sub == np.max(_sub))
        _x_0 = _xy[1][0] + int(_n_pix / 4)
        _y_0 = _xy[0][0] + int(_n_pix / 4)

        _ampl = _image_in[_y_0, _x_0] - _offset
        _sigma_est = (_sigma_min + _sigma_max) * 0.5

        # First guess for fitting parameters
        _guess = (_ampl, _x_0, _y_0, _sigma_est, _offset)

        # Boundary values for fitting procedure
        _bounds = ((_ampl * 0.5, _x_0 - 2., _y_0 - 2., 0.5, _offset),
                   (1.5 * _ampl, _x_0 + 2., _y_0 + 2., 5, np.max(_image_in)))

        try:
            # Apply 2D Gauss fit
            popt, pcov = opt.curve_fit(f=gaussian_two_dim, xdata=(_x, _y), ydata=_image_in.ravel(), p0=_guess, bounds=_bounds)

            # Only continue if retrieved Std deviation of PSF is within defined boundaries
            if _sigma_min < popt[3] < _sigma_max:

                # Determine estimated photon number from Gauss fit
                _photon_numbers = popt[0] * 2 * np.pi * popt[3] ** 2

                # Retrieved offset estimate
                _offset_opt = popt[4]

                # Refined shift of emitter coordinates
                _x_coord = popt[1] - int(_n_pix / 2)
                _y_coord = popt[2] - int(_n_pix / 2)

            ##########################################################################################################
            # Plot of PSF with fitted curve
            ##########################################################################################################
            if _save_bool:
                xv = np.linspace(0, _n_pix - 1, _n_pix * 5)
                yv = np.linspace(0, _n_pix - 1, _n_pix * 5)
                xv, yv = np.meshgrid(xv, yv)
                data_fitted_v = gaussian_two_dim((xv, yv), *popt)

                proj_x = _image_in.max(axis=0)
                proj_y = _image_in.max(axis=1)
                fit_x = data_fitted_v.reshape(_n_pix * 5, _n_pix * 5).max(axis=0)
                fit_y = data_fitted_v.reshape(_n_pix * 5, _n_pix * 5).max(axis=1)

                _fig = plt.figure(figsize=(6, 6))
                grid = plt.GridSpec(3, 3, hspace=0.2, wspace=0.2)
                main_ax = _fig.add_subplot(grid[:-1, 1:])
                y_hist = _fig.add_subplot(grid[:-1, 0], xticklabels=[], sharey=main_ax)
                x_hist = _fig.add_subplot(grid[-1, 1:], yticklabels=[], sharex=main_ax)

                main_ax.imshow(_image_in, cmap='inferno', vmin=_plot_min, vmax=_plot_max)

                x_hist.bar(x=_x[0], height=proj_x, width=1, align='center', color='blue')
                y_hist.barh(y=np.transpose(_y)[0], width=proj_y, height=1, align='center', color='blue')

                x_hist.plot(xv[0], fit_x, color='red', linestyle='-', linewidth=2)
                y_hist.plot(fit_y, np.transpose(yv)[0], color='red', linestyle='-', linewidth=2)

                x_hist.invert_yaxis()
                y_hist.invert_xaxis()
                x_hist.set_xlim(0, _n_pix - 1)
                y_hist.set_ylim(0, _n_pix - 1)

                main_ax.axis('off')
                x_hist.set_xticks([])
                y_hist.set_yticks([])

                plt.savefig(_save_name, dpi=300)

                plt.close(_fig)

            ##########################################################################################################
            ##########################################################################################################

        # Case for unsuccessful fitting
        except RuntimeError:
            print("Error - curve_fit failed")

            ##########################################################################################################
            # Plot PSF
            ##########################################################################################################
            if _save_bool:
                _fig = plt.figure(figsize=(5, 5))
                _ax1 = _fig.add_subplot(projection='3d', computed_zorder=False)
                _ax1.bar3d(_x.ravel() - 0.5, _y.ravel() - 0.5, np.zeros_like(_image_in.ravel()), dx=1, dy=1,
                           dz=_image_in.ravel(),
                           shade=True, color='blue', alpha=0.12, zorder=3)
                proj_x = _image_in.max(axis=0)
                proj_y = _image_in.max(axis=1)
                _ax1.bar3d(_x[0] - 0.5, np.zeros(_n_pix) - 0.5, np.zeros_like(proj_x),
                           dx=1, dy=0.01, dz=proj_x, color='blue', alpha=0.5, zorder=0)
                _ax1.bar3d(np.zeros(_n_pix) - 0.5, np.transpose(_y)[0] - 0.5, np.zeros_like(proj_y),
                           dx=0.01, dy=1, dz=proj_y, color='blue', alpha=0.5, zorder=0)
                _ax1.view_init(elev=20, azim=45)
                plt.savefig(_save_name, dpi=300)

                plt.close(_fig)

            ##########################################################################################################
            ##########################################################################################################

    return _photon_numbers, _offset_opt, _x_coord, _y_coord


def detect_emitters(_image, _threshold, _box, _rigid_shift, _dd, _sigma_min, _sigma_max, _sigma_filter=1.2):

    """
    :param _image: Input image for single emitter detection
    :param _threshold: Threshold for emitter detection (0 to 1)
    :param _box: Corner coordinates of L windpw
    :param _rigid_shift: Pixel shift from L to R window
    :param _dd: Sub-window image size for PSF analysis
    :param _sigma_min: Mininmum Std dev for PSF fit
    :param _sigma_max: Maxinmum Std dev for PSF fit
    :param _sigma_filter: Sigma applied for Gaussian filter on image for noise suppression
    :return: Emitter coordinates
    """

    # Suppress pixel noise
    _image = gaussian_filter(_image.astype(float), sigma=_sigma_filter)

    # Threshold image
    _mask = _image >= np.max(_image) * _threshold

    # Detect features
    labeled_array, num_features = label(_mask)

    # Coordinate extraction in global image (no separation between L/R window)
    ######################################################################################
    _coordinates = []

    for _inx in range(1, num_features + 1):

        _coord = np.where(labeled_array == _inx)

        if len(_coord[0]) > 0:

            # Get position of peak in original image for current blob
            _max = 0
            x_max = 0
            y_max = 0
            for _j in range(len(_coord[0])):
                if _image[_coord[0][_j], _coord[1][_j]] > _max:
                    _max = _image[_coord[0][_j], _coord[1][_j]]
                    x_max = _coord[1][_j]
                    y_max = _coord[0][_j]

            if _inx == 1:
                _coordinates = np.array([[y_max, x_max]])
            else:
                _coordinates = np.append(_coordinates, np.array([[y_max, x_max]]), axis=0)
    ######################################################################################

    _n_coord = len(_coordinates[:, 0])

    ######################################################################################
    # Separate into coordinates in L / R window, and avoid double detections
    ######################################################################################

    _coord_L = []
    _coord_R = []

    # Minimum distance between emitters (pixels
    _threshold_dist = 7

    _used = np.zeros(_n_coord, dtype=bool)

    # Simple separation by window coordinates, and coordinate translation to other window
    ######################################################################################
    for _c in range(_n_coord):

        if _used[_c]:
            continue

        _coord_curr = _coordinates[_c, :]

        # _coord_curr in R window
        if _coord_curr[0] > _box[2]:

            _coord_curr_R = _coord_curr
            _coord_curr_L = np.array([
                _coord_curr[0] - _rigid_shift[0],
                _coord_curr[1] - _rigid_shift[1]
            ])

        # _coord_curr in L window
        else:

            _coord_curr_L = _coord_curr
            _coord_curr_R = np.array([
                _coord_curr[0] + _rigid_shift[0],
                _coord_curr[1] + _rigid_shift[1]
            ])

        # Avoid double detections
        ######################################################################################
        _dist = np.full(_n_coord - _c - 1, np.inf)

        for _n_l in range(_c + 1, _n_coord):
            if (_coordinates[_n_l, 0] > _box[2]) != (_coord_curr[0] > _box[2]):
                _dist[_n_l - _c - 1] = np.linalg.norm(
                    (_coord_curr_L if _coord_curr[0] > _box[2]
                     else _coord_curr_R) - _coordinates[_n_l, :]
            )

        if np.any(np.isfinite(_dist)):

            # Minimum distance between current coordinate and subsequent coordinate set
            _min_dist = np.min(_dist)

            # Coordinate found with small distance to translated coordinates: Replace translated coordinates
            if _min_dist < _threshold_dist:

                _match = np.argmin(_dist) + _c + 1

                if _coord_curr[0] > _box[2]:
                    _coord_curr_L = _coordinates[_match, :]
                else:
                    _coord_curr_R = _coordinates[_match, :]

                _used[_match] = True

        _coord_L.append(_coord_curr_L)
        _coord_R.append(_coord_curr_R)

        _used[_c] = True

    # Coordinates separated into L/R window without double detections
    _coord_L = np.array(_coord_L)
    _coord_R = np.array(_coord_R)

    # Coordinate refinement by PSF fitting
    ######################################################################################

    _coord_L_ref = []
    _coord_R_ref = []

    for _n_c in range(len(_coord_L)):

        _img_L = _image[_coord_L[_n_c, 0] - _dd:_coord_L[_n_c, 0] + _dd + 1,
                        _coord_L[_n_c, 1] - _dd:_coord_L[_n_c, 1] + _dd + 1]
        _img_R = _image[_coord_R[_n_c, 0] - _dd:_coord_R[_n_c, 0] + _dd + 1,
                        _coord_R[_n_c, 1] - _dd:_coord_R[_n_c, 1] + _dd + 1]

        _n_L, _, _x_L, _y_L = _gaussian_fit_with_filter(_img_L, _sigma_min, _sigma_max, False, '', 0, 0)
        _n_R, _, _x_R, _y_R = _gaussian_fit_with_filter(_img_R, _sigma_min, _sigma_max, False, '', 0, 0)

        if _n_L > 0 and _n_R > 0:
            _c_curr_L = np.array([[_coord_L[_n_c, 0] + int(round(_y_L)), _coord_L[_n_c, 1] + int(round(_x_L))]], dtype=int)
            _c_curr_R = np.array([[_coord_R[_n_c, 0] + int(round(_y_R)), _coord_R[_n_c, 1] + int(round(_x_R))]], dtype=int)
            if len(_coord_L_ref) == 0:
                _coord_L_ref = _c_curr_L
                _coord_R_ref = _c_curr_R
            else:
                _coord_L_ref = np.append(_coord_L_ref, _c_curr_L, axis=0)
                _coord_R_ref = np.append(_coord_R_ref, _c_curr_R, axis=0)

    return _coord_L_ref, _coord_R_ref


######################################################################################################################################################
# Process white light image to detect L / R sub-window borders
######################################################################################################################################################

print('Processing white light image...')

img_wl = np.load(path_wl)['array']
if flip_image:
    img_wl = img_wl[::-1, :]

mask, width, height, box1, rigid_shift = wl_callback(img_wl)

# Save processed white light image data
np.savez_compressed(save_path + 'mask.npz', array=mask)
np.savez_compressed(save_path + 'box1.npz', array=box1)
np.savez_compressed(save_path + 'rigid_shift.npz', array=rigid_shift)

if save_plots:
    # Plot and save processed wl image
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(mask, cmap='gray')
    ax.hlines(xmin=box1[1], xmax=box1[3], y=box1[0], color='red', linewidth=2, alpha=0.5)
    ax.hlines(xmin=box1[1], xmax=box1[3], y=box1[2], color='red', linewidth=2, alpha=0.5)
    ax.vlines(ymin=box1[0], ymax=box1[2], x=box1[1], color='red', linewidth=2, alpha=0.5)
    ax.vlines(ymin=box1[0], ymax=box1[2], x=box1[3], color='red', linewidth=2, alpha=0.5)
    ax.hlines(xmin=box1[1] + rigid_shift[1], xmax=box1[3] + rigid_shift[1], y=box1[0] + rigid_shift[0], color='cornflowerblue', linewidth=2, alpha=0.5)
    ax.hlines(xmin=box1[1] + rigid_shift[1], xmax=box1[3] + rigid_shift[1], y=box1[2] + rigid_shift[0], color='cornflowerblue', linewidth=2, alpha=0.5)
    ax.vlines(ymin=box1[0] + rigid_shift[0], ymax=box1[2] + rigid_shift[0], x=box1[1] + rigid_shift[1], color='cornflowerblue', linewidth=2, alpha=0.5)
    ax.vlines(ymin=box1[0] + rigid_shift[0], ymax=box1[2] + rigid_shift[0], x=box1[3] + rigid_shift[1], color='cornflowerblue', linewidth=2, alpha=0.5)
    ax.text(x=box1[1] + 50, y=box1[0] + 100, s='L window', color='red', fontsize=12)
    ax.text(x=box1[1] + rigid_shift[1] + 50, y=box1[0] + rigid_shift[0] + 100, s='R window', color='cornflowerblue', fontsize=12)
    ax.axis('off')
    plt.savefig(save_path + 'sub_windows.png', dpi=600)
    plt.close(fig)
######################################################################################################################################################

# Load raw data
print('Loading data...')
data_LR = np.load(path_LR)['array']
data_LRrot = np.load(path_LRrot)['array']
data_hI = np.load(path_LR_hI)['array']
if flip_image:
    data_LR = data_LR[:, ::-1, :]
    data_LRrot = data_LRrot[:, ::-1, :]
    data_hI = data_hI[:, ::-1, :]
print('Data loaded')

# Get number of frames for each data set
frames_LR, _, _ = data_LR.shape
frames_LRrot, _, _ = data_LRrot.shape
frames_hI, _, _ = data_hI.shape

# Apply image summation for first two acquisitions at low excitation intensity
intensity_LR = np.sum(data_LR, axis=0) / frames_LR
intensity_LRrot = np.sum(data_LRrot, axis=0) / frames_LRrot

######################################################################################################################################################
# Detect emitters
######################################################################################################################################################

print('Detecting emitters...')

# Detect emitters in L-window (box1) and R-window (box2)
positions_box1, positions_box2 = detect_emitters(intensity_LR, threshold_detection, box1, rigid_shift, dd,  Sigma_min, Sigma_max)

psf_number = len(positions_box1)

print('Number of detected emitters: ' + str(psf_number))

if save_plots:
    # Plot and save processed data
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(intensity_LR, cmap='inferno', vmax=np.max(intensity_LR) * 0.1)
    ax.scatter(positions_box1[:, 1], positions_box1[:, 0], marker='o', facecolor='none', edgecolor='red', s=7, linewidth=0.3)
    ax.scatter(positions_box2[:, 1], positions_box2[:, 0], marker='o', facecolor='none', edgecolor='cornflowerblue', s=7, linewidth=0.3)
    for i in range(psf_number):
        ax.text(x=positions_box1[i, 1] + 5, y=positions_box1[i, 0], s=str(i), color='white', fontsize=3)
        ax.text(x=positions_box2[i, 1] + 5, y=positions_box2[i, 0], s=str(i), color='white', fontsize=3)
    ax.axis('off')
    plt.savefig(save_path + 'detection.png', dpi=600)
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.imshow(intensity_LR[box1[0]:box1[2], box1[1]:box1[3]], cmap='inferno', vmax=np.max(intensity_LR) * 0.1)
    ax.scatter(positions_box1[:, 1] - box1[1], positions_box1[:, 0] - box1[0], marker='o', facecolor='none', edgecolor='red', s=7, linewidth=0.3)
    for i in range(psf_number):
        ax.text(x=positions_box1[i, 1] - box1[1] + 5, y=positions_box1[i, 0] - box1[0], s=str(i), color='white', fontsize=3)
    ax.axis('off')
    plt.savefig(save_path + 'detection (L window only).png', dpi=600)
    plt.close(fig)

# Save emitter coordinates
np.savez_compressed(save_path + 'pos_L.npz', array=positions_box1)
np.savez_compressed(save_path + 'pos_R.npz', array=positions_box2)

######################################################################################################################################################
# Run g_lum and g_exc calculation
######################################################################################################################################################

# Save path for PSF fit images
save_path_fits = save_path + 'PSF fits/'
if save_plots:
    print('Calculate g_lum, g_exc values and plot PSF fits...')
    if not os.path.exists(save_path_fits):
        os.makedirs(save_path_fits)
else:
    print('Calculate g_lum, g_exc...')

g_CPL_LR = np.zeros(psf_number)
g_CPL_LRrot = np.zeros(psf_number)
g_exc = np.zeros(psf_number)

for i in range(psf_number):

    # Current emitter coordinates
    p_L = np.array([int(round(positions_box1[i, 0])), int(round(positions_box1[i, 1]))])
    p_R = np.array([int(round(positions_box2[i, 0])), int(round(positions_box2[i, 1]))])

    # Get g_CPL (dissymmetry for photon emission) for L-exc data
    ##########################################################################################################

    # Sub-images in L / R window for current emitter
    img_LR_L = intensity_LR[p_L[0] - dd:p_L[0] + dd + 1, p_L[1] - dd:p_L[1] + dd + 1]
    img_LR_R = intensity_LR[p_R[0] - dd:p_R[0] + dd + 1, p_R[1] - dd:p_R[1] + dd + 1]

    img_LR_L = img_LR_L - np.min(img_LR_L)
    img_LR_R = img_LR_R - np.min(img_LR_R)

    # Calculate photon numbers, and save PSF fits if chosen
    if save_plots:
        c_max = max(np.max(img_LR_L), np.max(img_LR_R))
        c_min = min(np.min(img_LR_L), np.min(img_LR_R))
        n_L, _, _, _ = _gaussian_fit_with_filter(img_LR_L, 0., 8., True, save_path_fits + 'PSF' + str(i) + '_LR_L.png', c_max, c_min)
        n_R, _, _, _ = _gaussian_fit_with_filter(img_LR_R, 0., 8., True, save_path_fits + 'PSF' + str(i) + '_LR_R.png', c_max, c_min)
    else:
        n_L, _, _, _ = _gaussian_fit_with_filter(img_LR_L, 0., 8., False,'', 0, 0)
        n_R, _, _, _ = _gaussian_fit_with_filter(img_LR_R, 0., 8., False, '', 0, 0)

    # Total photon number for L-exc
    n_tot_LR = n_R + n_L

    # dissymmetry factor for photon emission
    g_CPL_LR[i] = 2. * (n_L - n_R) / n_tot_LR * fac_cal

    # Get g_CPL (dissymmetry for photon emission) for R-exc data
    ##########################################################################################################

    # Sub-images in L / R window for current emitter
    img_LRrot_L = intensity_LRrot[p_L[0] - dd:p_L[0] + dd + 1, p_L[1] - dd:p_L[1] + dd + 1]
    img_LRrot_R = intensity_LRrot[p_R[0] - dd:p_R[0] + dd + 1, p_R[1] - dd:p_R[1] + dd + 1]

    img_LRrot_L = img_LRrot_L - np.min(img_LRrot_L)
    img_LRrot_R = img_LRrot_R - np.min(img_LRrot_R)

    # Calculate photon numbers, and save PSF fits if chosen
    if save_plots:
        c_max = max(np.max(img_LRrot_L), np.max(img_LRrot_R))
        c_min = min(np.min(img_LRrot_L), np.min(img_LRrot_R))
        n_L, _, _, _ = _gaussian_fit_with_filter(img_LRrot_L, 0., 8., True, save_path_fits + 'PSF' + str(i) + '_LRrot_L.png', c_max, c_min)
        n_R, _, _, _ = _gaussian_fit_with_filter(img_LRrot_R, 0., 8., True, save_path_fits + 'PSF' + str(i) + '_LRrot_R.png', c_max, c_min)
    else:
        n_L, _, _, _ = _gaussian_fit_with_filter(img_LRrot_L, 0., 8., False, '', 0, 0)
        n_R, _, _, _ = _gaussian_fit_with_filter(img_LRrot_R, 0., 8., False, '', 0, 0)

    # Total photon number for R-exc
    n_tot_LRrot = n_R + n_L

    g_CPL_LRrot[i] = 2. * (n_L - n_R) / n_tot_LRrot * fac_cal

    ##########################################################################################################

    # Get g_exc
    g_exc[i] = 2. * (n_tot_LR - n_tot_LRrot) / (n_tot_LR + n_tot_LRrot)

# Save data
np.savez_compressed(save_path + 'g_CPL_LR.npz', array=g_CPL_LR)
np.savez_compressed(save_path + 'g_CPL_LRrot.npz', array=g_CPL_LRrot)
np.savez_compressed(save_path + 'g_exc.npz', array=g_exc)

######################################################################################################################################################
# Calculate time traces
######################################################################################################################################################

save_path_traces = save_path + 'Traces/'
if save_plots:
    if not os.path.exists(save_path_traces):
        os.makedirs(save_path_traces)
    print('Calculate and plot time traces...')
else:
    print('Calculate time traces...')

# Time interval for each image sequence (in s)
t_LR = np.linspace(0, frames_LR - 1, frames_LR) * (t_exp / 1000)
t_LRrot = np.linspace(0, frames_LRrot - 1, frames_LRrot) * (t_exp / 1000)
t_hI = np.linspace(0, frames_hI - 1, frames_hI) * (t_exp / 1000)

# Load pre-detected emitter positions
positions_box1 = np.load(save_path + 'pos_L.npz')['array']
positions_box2 = np.load(save_path + 'pos_R.npz')['array']

n_emitters = len(positions_box1)

trace_g_LR = np.zeros((n_emitters, frames_LR))
trace_g_LRrot = np.zeros((n_emitters, frames_LRrot))
trace_g_hI = np.zeros((n_emitters, frames_hI))

trace_photons_LR = np.zeros((n_emitters, frames_LR))
trace_photons_LRrot = np.zeros((n_emitters, frames_LRrot))
trace_photons_hI = np.zeros((n_emitters, frames_hI))

for n_em in range(n_emitters):

    print(str(n_em + 1) + ' of ' + str(n_emitters))

    # Get coordinates of current emitter
    p_L = np.array([int(round(positions_box1[n_em, 0])), int(round(positions_box1[n_em, 1]))])
    p_R = np.array([int(round(positions_box2[n_em, 0])), int(round(positions_box2[n_em, 1]))])

    # Get sub-images in raw data for current emitter position and convert to photon numbers
    data_LR_L = data_LR[:, p_L[0] - dd:p_L[0] + dd + 1, p_L[1] - dd:p_L[1] + dd + 1] * fac_conv
    data_LR_R = data_LR[:, p_R[0] - dd:p_R[0] + dd + 1, p_R[1] - dd:p_R[1] + dd + 1] * fac_conv
    data_LRrot_L = data_LRrot[:, p_L[0] - dd:p_L[0] + dd + 1, p_L[1] - dd:p_L[1] + dd + 1] * fac_conv
    data_LRrot_R = data_LRrot[:, p_R[0] - dd:p_R[0] + dd + 1, p_R[1] - dd:p_R[1] + dd + 1] * fac_conv
    data_hI_L = data_hI[:, p_L[0] - dd:p_L[0] + dd + 1, p_L[1] - dd:p_L[1] + dd + 1] * fac_conv
    data_hI_R = data_hI[:, p_R[0] - dd:p_R[0] + dd + 1, p_R[1] - dd:p_R[1] + dd + 1] * fac_conv

    # Get time-resolved photon numbers and g_CPL for data set with L-exc
    ##########################################################################################################
    for j in range(frames_LR):

        n_L, _, _, _ = _gaussian_fit_with_filter(data_LR_L[j, :, :], 1.5, 3., False, '', 0, 0)
        n_R, _, _, _ = _gaussian_fit_with_filter(data_LR_R[j, :, :], 1.5, 3., False, '', 0, 0)

        n_tot = n_L + n_R

        trace_photons_LR[n_em, j] = n_tot
        trace_g_LR[n_em, j] = 2. * (n_L - n_R) / n_tot * fac_cal

    # Get time-resolved photon numbers and g_CPL for data set with R-exc
    ##########################################################################################################
    for j in range(frames_LRrot):
        n_L, _, _, _ = _gaussian_fit_with_filter(data_LRrot_L[j, :, :], 1.5, 3., False, '', 0, 0)
        n_R, _, _, _ = _gaussian_fit_with_filter(data_LRrot_R[j, :, :], 1.5, 3., False, '', 0, 0)

        n_tot = n_L + n_R

        trace_photons_LRrot[n_em, j] = n_tot
        trace_g_LRrot[n_em, j] = 2. * (n_L - n_R) / n_tot * fac_cal

    # Get time-resolved photon numbers and g_CPL for data set with high excitation intensity
    ##########################################################################################################
    for j in range(frames_hI):
        n_L, _, _, _ = _gaussian_fit_with_filter(data_hI_L[j, :, :], 1.5, 3., False, '', 0, 0)
        n_R, _, _, _ = _gaussian_fit_with_filter(data_hI_R[j, :, :], 1.5, 3., False, '', 0, 0)

        n_tot = n_L + n_R

        trace_photons_hI[n_em, j] = n_tot
        trace_g_hI[n_em, j] = 2. * (n_L - n_R) / n_tot * fac_cal

    if save_plots:
        # Plot and save traces
        fig, ax = plt.subplots(nrows=2, ncols=3, figsize=(8, 4), sharex='col')
        ax[0, 0].plot(t_LR, trace_photons_LR[n_em, :] * conv_flux, '-r')
        ax[0, 0].set_title("L-excitation at 5 mW intensity", fontsize=8)
        ax[0, 0].set_ylabel('Photon flux (1/s)', fontsize=8)
        ax[1, 0].plot(t_LR, trace_g_LR[n_em, :], '-r')
        ax[1, 0].set_ylabel('g_lum', fontsize=8)
        ax[1, 0].set_xlabel('Time (s)', fontsize=8)
        ax[0, 1].plot(t_LRrot, trace_photons_LRrot[n_em, :] * conv_flux, '-b')
        ax[0, 1].set_title("R-excitation at 5 mW intensity", fontsize=8)
        ax[1, 1].plot(t_LRrot, trace_g_LRrot[n_em, :], '-b')
        ax[1, 1].set_xlabel('Time (s)', fontsize=8)
        ax[0, 2].plot(t_hI, trace_photons_hI[n_em, :] * conv_flux, '-b')
        ax[0, 2].set_title("R-excitation at 50 mW intensity", fontsize=8)
        ax[1, 2].plot(t_hI, trace_g_hI[n_em, :], '-b')
        ax[1, 2].set_xlabel('Time (s)', fontsize=8)
        formatter = ticker.ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))
        formatter.set_useOffset(False)
        for ax_inx in range(3):
            ax[0, ax_inx].ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useOffset=False)
            ax[0, ax_inx].tick_params(axis='y', labelsize=6)
            ax[0, ax_inx].set_ylim(bottom=0)
            ax[1, ax_inx].set_ylim(-2, 2)
            ax[1, ax_inx].tick_params(axis='both', labelsize=6)
        plt.savefig(save_path_traces + 'Emitter' + str(n_em) + '.png', dpi=600)
        plt.close(fig)

np.savez_compressed(save_path + 'trace_photons_LR.npz', array=trace_photons_LR)
np.savez_compressed(save_path + 'trace_g_LR.npz', array=trace_g_LR)
np.savez_compressed(save_path + 'trace_photons_LRrot.npz', array=trace_photons_LRrot)
np.savez_compressed(save_path + 'trace_g_LRrot.npz', array=trace_g_LRrot)
np.savez_compressed(save_path + 'trace_photons_hI.npz', array=trace_photons_hI)
np.savez_compressed(save_path + 'trace_g_hI.npz', array=trace_g_hI)
