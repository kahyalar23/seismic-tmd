"""seismic-tmd: earthquake response of buildings and tuned mass damper (TMD) design."""
from .structure import ShearBuilding
from .ground_motion import GroundMotion, load, synthetic, response_spectrum, scale_to_target, G
from .tbdy import TBDYSpectrum
from .dynamics import LinearSystem, time_history, frf, response_spectrum_analysis, peak_summary
from .tmd import TMD, design, attach, den_hartog, warburton, detuning_study

__version__ = "1.0.0"
