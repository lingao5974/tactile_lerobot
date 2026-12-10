# Source provenance

`src/tactile_overlay/` contains the contact detection and feature enhancement subset of tactile-overlay 0.6.0 used to prepare the existing tactile datasets. The camera overlay, object positioning and rendering code have been removed. The retained pixel processing follows the original baseline subtraction, connected components, tone curve and dilation.

The source distribution available for this preparation did not include a license file or a license declaration in its package metadata. The rights holders need to establish the redistribution terms before public release.

`src/tactile_lerobot/` adapts the FTP1 episode preparation, conversion and acceptance checks. LeRobot, FFmpeg and Python dependencies are installed separately under their own licenses.
