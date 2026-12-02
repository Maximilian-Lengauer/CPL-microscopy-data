# CPL-microscopy-data
Analysis example of fluorescence image sequences of 2D chiral nanoantennas, acquired with a CPL-sensitive fluorescence microscope, and single emitter colocalization with a scanning electron micoscopy image.

The provided image data in the folder 'fluorescence data' was taken with the CPL-sensitive microscope, detecting two images of the field of view on separate sub-regions on the camera array, projected on left-circular (L) and right-circular (R) polarization.

## Data download:

https://doi.org/10.6084/m9.figshare.35188297

This link contains the following data files:

- **fluorescence data**: Folder containing 3 image sequences which were acquired sequentially at the same sample position:
	- LR.npz: Left-circular excitation at 5 mW excitation intensity
	- LRrot.npz: Right-circular excitation at 5 mW excitation intensity
	- hI.npz: Right-circular excitation at 50 mW excitation intensity
	- wl.npz: Single image taken without sample with white light illumination of the microscope; used to detect the L / R sub-regions on the camera array
- **SEM.png**: Electron microscopy image of the same sample region
- **Coloc.svg**: Colocalization of SEM image and detected emitters from the fluorescence signal. To open, the free software Inkscape can be used. The given emitter detections in the fluorescence image are the same as returned by the provided analysis code when executed with the default settings.

## Trimer analysis example.py 
Python code to analyze the image sequences in fluorescence data. 

IMPORTANT: Download the data first, and define the absolute path to the extracted data folder ('Example data trimers') in the code before running.

It automatically creates the sub-folder PROCESSED, if not yet existing, where the processed data is saved.

When the variable save_plots is set to True (default), the analyzed data is saved as plots in automatically created sub-folders, otherwise the processed data is only saved as NPZ files.

The algorithm runs through the following steps:
- It first detects the L / R sub-regions on the detector array, using the white light (wl) image
	- The binarized wl image is saved as mask.npz
 	- The corner coordinates of the upper sub-window (L) is saved as box1.npz
  	- The coordinate shift from the upper (L) window to the lower (R) window is saved as rigid_shift.npz
	- If save_plots is True, the binarized wl image is saved as sub_windows.png with the detected subregions indicated
- It then detects the emitters in the LR image sequence, which was the first sequence acquired from the data set.
	- It saves the emitter coordinates in the L-window as pos_L.npz, and the coordinates in the R-window as pos_R.npz
 	- If save_plots is True, the integrated image sequence is saved as a detection.png, with the emitter coordinates indicated in both sub-windows
	- If save_plots is True, the upper (L) sub-image is saved with the detected emitters indicated as detection (L window only).png; This image can be used for colocalization with the SEM image
 - It then calculates the dissymmetry factors for emission (g_lum) and excitation (g_exc) for the detected emitters.
 	- The g_lum values for the LR sequence and the LRrot sequence are saved as g_CPL_LR.npz and g_CPL_LRrot.npz, respectively. g_exc is saved as g_exc.npz
 	- If save_plots is True, The Gaussian fits for photon number estimation are saved in the sub-folder 'PSF fits'
  - It then calculates the time traces of photon number emission and respective g_lum values for all three image sequences
  	- The photon number time trace of the LR sequence is saved as trace_photons_LR.npz, and the respective trace of g_lum as trace_g_LR.npz
   	-  The photon number time trace of the LRrot sequence is saved as trace_photons_LRrot.npz, and the respective trace of g_lum as trace_g_LRrot.npz
    -  The photon number time trace of the hI sequence is saved as trace_photons_hI.npz, and the respective trace of g_lum as trace_g_hI.npz
    -  If save_plots is True, the photon number time traces, converted to photon flux, and the respective g_lum traces are saved as plots in the sub-folder 'Traces'
