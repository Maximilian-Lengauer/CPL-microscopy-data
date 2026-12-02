# CPL-microscopy-data
Analysis example of fluorescence image sequences of 2D chiral nanoantennas, acquired with a CPL-sensitive fluorescence microscope, and single emitter colocalization with a scanning electron micoscopy image.

The provided image data in the folder 'fluorescence data' was taken with the CPL-sensitive microscope, detecting two images of the field of view on separate sub-regions on the camera array, projected on left-circular (L) and right-circular (R) polarization.

fluorescence data: Contains 3 image sequences which were acquired sequentially at the same sample position:
	- LR.tif: Left-circular excitation at 5 mW excitation intensity
	- LRrot.tif: Right-circular excitation at 5 mW excitation intensity
	- hI.tif: Right-circular excitation at 50 mW excitation intensity
	(- wl.tif: Single image taken without sample with white light illumination of the microscope; used to detect the L / R sub-regions on the camera array)

Trimer analysis example.py: Python code to analyze the fluorescence data. IMPORTANT: The absolute path to the location folder ('Example data trimers') needs to be defined in the code before running.
			    You can choose to save the analyzed data as plots in automatically created sub-folders, otherwise the processed data is only saved as NPZ files.

SEM.png: Electron microscopy image of the same sample region

Coloc.svg: Colocalization of SEM image and detected emitters from the fluorescence signal. To open, the free software Inkscape can be used. The given emitter detections in the fluorescence image are the same as returned by the provided analysis code when executed with the default settings.
