"""Location of the plotting data.

The figure data are not stored in this repository. Download the
Zenodo record (https://doi.org/10.5281/zenodo.25116109), unpack it,
and either place it in ``data/`` at the repository root or point the
environment variable ``DATA_DIR`` to the unpacked folder. The figure
scripts then read ``<DATA_DIR>/figures/data_*``.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data")).resolve()
FIGDATA = DATA_DIR / "figures"

if not FIGDATA.is_dir():
    raise FileNotFoundError(
        f"Figure data not found in {FIGDATA}. Unpack the Zenodo "
        "record into data/ or set DATA_DIR (see README).")
