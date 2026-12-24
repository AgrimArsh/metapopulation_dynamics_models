"""T sweep for Model 2.4 (stochastic Hanski dispersal; see eco_model_2_4_grid.py).

Same options as sweep_T_model_2_3_grid.py, which holds the code; only the defaults
differ (--dispersal hanski, results in ./results_Tsweep_model_2_4_<hold>_<dispersal>/).

    python sweep_T_model_2_4_grid.py --quick                  # ~2 min smoke test
    python sweep_T_model_2_4_grid.py                          # fixed fraction per transfer
    python sweep_T_model_2_4_grid.py --hold rate --rate 0.01  # fixed mixing per day
    python sweep_T_model_2_4_grid.py --colonize always        # check: no colonization rule
    python sweep_T_model_2_4_grid.py --help                   # every option
Needs sweep_T_model_2_3_grid.py, eco_model_2_3_grid.py and eco_model_2_4_grid.py in the
same folder.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep_T_model_2_3_grid import main  # noqa: E402

if __name__ == "__main__":
    main(model="2.4")
