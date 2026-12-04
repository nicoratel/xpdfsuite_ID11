# xPDFsuite_ID11

**xPDFsuite_ID11** is a Python toolkit for extracting the pair distribution function (PDF, G(r)) from diffraction images acquired at beamline **ID11** (ESRF). It provides a Python API (`XRDProcessor`, `extract_xpdf`, ...) and several [Streamlit](https://streamlit.io) applications launched from the command line.

## Installation

The package is available on [PyPI](https://pypi.org/project/xpdfsuite-id11/):

```bash
pip install xpdfsuite-id11
```

To install from source (development mode), from the repository root:

```bash
pip install -e .
```

The commands below are declared in `pyproject.toml`. Applications added after the last PyPI release require the source install; after a new command is added, re-run `pip install -e .` so that it becomes available.

## Applications

| Command | Purpose | Intended experiments |
|---|---|---|
| [`xpdfsuite-monitor`](#xpdfsuite-monitor) | Track the PDF as a function of **reaction time** | **Microfluidics** (lost-flow / stop-flow) |
| [`extraction-cinetique`](#extraction-cinetique) | Automatic extraction of all PDFs of a **complete kinetics** | **Microfluidics** (lost-flow + stop-flow) |
| [`monitor_pdf`](#monitor_pdf) | Track the PDF **frame by frame** | Generic (any series of frames) |
| [`xpdfsuite-h5-processor`](#xpdfsuite-h5-processor) | Simple processing of a **single file**, one frame or a mean | Generic |

All commands open a Streamlit application in the browser. The `--port`, `--server-address` and `--headless` options of `xpdfsuite-monitor`, `monitor_pdf` and `xpdfsuite-h5-processor` are forwarded to Streamlit; `extraction-cinetique` forwards all its arguments directly to `streamlit run`.

### Common inputs

- a **`.poni`** calibration file (required, pyFAI);
- optional: mask (`.edf`), dark, flat, spline;
- ID11 HDF5 diffraction data (Eiger), and optionally a **reference** file (background, e.g. the solvent) subtracted from the sample with a `bgscale` factor.

### Shared features

- **Normalization** of each frame by the incident dose (pico4).
- **Pixel binning** (b x b) to speed up the integration, and averaging of consecutive frames.
- **Automatic `bgscale` detection**: finds the value that maximizes the height of the first G(r) peak.
- **Bad reference filtering** (air bubbles): reference frames that are too weak are replaced by the mean of the good ones.
- **Export** of G(r) curves as `.dat`, `.txt` or `.gr` (xpdfsuite format with a configuration header).

---

### xpdfsuite-monitor

> ⚠️ **Specific to microfluidic experiments.** The application computes the reaction time from motor positions, which only makes sense for a microfluidic cell.

Tracks I(q) and G(r) peaks during the reaction, with **reaction time (s)** on the x axis. Two experiment types (dropdown in the configuration tab):

- **lost-flow**: the time is derived from the capillary position (Z/Y motors) relative to position 0 after the mixer, and from the cell geometry;
- **stop-flow**: the time is computed relative to the associated `scan_z2` (or `scan_z1`) scan.

Sample frames are matched to reference frames using motor positions (`difftz`, `samty`).

Tabs: `Configure Experiment` · `Plot raw data` · `I(q) Time evolution` · `Extract xPDF` · `G(r) Time evolution`.

```bash
xpdfsuite-monitor
xpdfsuite-monitor --data-root /data/experiment_2026
xpdfsuite-monitor --port 8502 --server-address 0.0.0.0 --headless
```

### extraction-cinetique

> ⚠️ **Specific to microfluidic experiments.** It relies on the file naming convention of lost-flow / stop-flow experiments.

Extracts all PDFs of a complete kinetics in one go. One folder = one kinetics, containing (recursive search):

| File name pattern | Content |
|---|---|
| `*_scan_z1*`, `*_scan_z2*` | lost-flow runs |
| `*_sf_<i>*` | stop-flow runs (`i` = experiment index) |
| `*_R_scan_z1*`, `*_R_scan_z2*` | references (lost-flow z1 → `R_scan_z1`, z2 → `R_scan_z2`; stop-flow → `R_scan_z2`, otherwise `R_scan_z1`) |

Workflow: scan the folder, sort the references (bad refs), compute the optimal `bgscale` on the last frame of the last run, extract all PDFs with the same parameters, then visualize and export (ZIP or direct write to a folder: one `.gr`/`.dat` file per frame + `index.csv`).

```bash
extraction-cinetique
```

The computation engine (`kin_app/kinetics_core.py`) can also be used from a notebook.

### monitor_pdf

**Generic** version of `xpdfsuite-monitor`: no notion of lost-flow / stop-flow or cell geometry. Each frame (or group of averaged frames) is processed independently and identified by its **frame number** (the first frame of the group), which is used as the x axis of the peak evolution plots.

Tabs: `Configure Experiment` · `Plot raw data` · `I(q) Frame evolution` · `Extract xPDF` · `G(r) Frame evolution`.

Frame selection: all frames (with averaging `binning` and offset `step`) or manual entry using Python syntax (`[0:6]`, `[0:10:2]`, `[0, 2, 5]`). Exported PDFs are named `<source>_frame0012.gr` (or `_frames0010-0014` for a group).

```bash
monitor_pdf
monitor_pdf --data-root /data/experiment_2026 --port 8502
```

### xpdfsuite-h5-processor

Simple application for a **single file**: integration of one frame (or the mean) of the sample and the reference, I(q) plot with reference subtraction, then PDF extraction with sliders (`bgscale`, `qmin`, `qmax`, `qmaxinst`, `rpoly`) and automatic recomputation. Download as `.dat`, `.gr` or JSON.

Tabs: `Configure Files` · `Plot I(q) with Reference Subtraction` · `Extract PDF`.

```bash
xpdfsuite-h5-processor
xpdfsuite-h5-processor --port 8503 --headless
```

See also `H5_PROCESSOR_QUICKSTART.md`.

## Python usage

```python
from xpdfsuite_ID11 import XRDProcessor, extract_xpdf

kw = dict(poni_file="calib.poni", mask="mask.edf", entry=0)
sample = XRDProcessor("sample.h5", frame="mean", **kw)
ref = XRDProcessor("reference.h5", frame="mean", **kw)

r, G = extract_xpdf(
    sample, ref_processor=ref, composition="Au", bgscale=1.0,
    qmin=0.5, qmax=20.0, qmaxinst=20.0, rpoly=0.9,
    rmin=0.0, rmax=50.0, rstep=0.01, plot=False, interactive=False,
)
```

## Author

Nicolas Ratel-Ramond  
[github.com/nicoratel/xPDFsuite_ID11](https://github.com/nicoratel/xPDFsuite_ID11)

## Citation

If you use xPDFsuite_ID11 in your work, please cite it
(DOI: [10.5281/zenodo.24825474](https://doi.org/10.5281/zenodo.24825474)).

Plain text:

> Ratel-Ramond, N. (2026). xPDFsuite_ID11 (v1.2.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.24825474

BibTeX:

```bibtex
@software{ratel_ramond_xpdfsuite_id11_2026,
  author    = {Ratel-Ramond, Nicolas},
  title     = {{xPDFsuite\_ID11}},
  year      = {2026},
  version   = {v1.2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24825474},
  url       = {https://doi.org/10.5281/zenodo.24825474}
}
```

The DOI above is specific to release v1.2.0. To cite all versions, use the concept DOI
[10.5281/zenodo.24825473](https://doi.org/10.5281/zenodo.24825473).
