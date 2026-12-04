"""Tab "Configure Experiment" (framewise): files, processing parameters, frame selection."""

from __future__ import annotations

from dataclasses import dataclass
import ast
import os
import re
import tempfile
import numpy as np
import streamlit as st

from xpdfsuite_ID11.app_utilities import file_picker, folder_browser, list_files, save_config


@dataclass
class ExperimentConfig:
    """Experiment parameters, produced by the Configure tab and read by the others."""

    sample_file: str | None
    ref_file: str | None
    poni_file: str | None
    mask_path: str | None
    dark: str | None
    flat: str | None
    spline: str | None
    polarization: float
    entry_sample: int | None
    entry_ref: int | None
    frame_binning: int
    frame_step: int | None
    bad_ref_factor: float | None = None  # None = bad reference filtering disabled
    frame_group: slice | tuple | None = None  # manual entry of the frames to process (None = all)
    pixel_binning: int = 1  # b x b pixel binning of each image (1 = none)


_SLICE_RE = re.compile(r"\[?\s*(-?\d*)\s*:\s*(-?\d*)\s*(?::\s*(-?\d*))?\s*\]?")


def _parse_frame_group(text):
    """
    Python syntax -> slice or tuple of frames; empty -> None. Raises ValueError/SyntaxError if invalid.
      '[0:6]', '0:6', '[:6]', '[2:]', '[0:10:2]', '[-3:]'  -> slice (resolved later with nb_images)
      '[0, 2, 5]', '(0, 2, 5)', '3'                        -> tuple of indices
    """
    text = (text or "").strip()
    if not text:
        return None
    m = _SLICE_RE.fullmatch(text)
    if m:
        if text.startswith("[") != text.endswith("]"):
            raise ValueError("unmatched brackets")
        start, stop, step = (int(x) if x else None for x in m.groups())
        if step == 0:
            raise ValueError("zero step")
        return slice(start, stop, step)
    value = ast.literal_eval(text)
    if isinstance(value, int) and not isinstance(value, bool):
        value = (value,)
    if (not isinstance(value, (list, tuple)) or not value
            or any(not isinstance(i, int) or isinstance(i, bool) for i in value)):
        raise ValueError("list of integers expected")
    return tuple(value)


def resolve_frame_group(frame_group, nb_images):
    """Converts the input (slice or tuple) into a list of valid frame indices (0-based)."""
    if isinstance(frame_group, slice):
        frames = list(range(nb_images))[frame_group]
    else:
        frames = list(frame_group)
        out = [f for f in frames if f < 0 or f >= nb_images]
        if out:
            raise ValueError(f"frame_group: indices {out} out of range (0 to {nb_images - 1}).")
    if not frames:
        raise ValueError(f"frame_group selects no frame (number of images: {nb_images}).")
    return frames


def build_frame_groups(cfg: ExperimentConfig, nb_images: int) -> list[list[int]]:
    """Frame groups (0-based) to process: manual entry (1 frame per group), otherwise groups of
    `frame_binning` frames whose starts are spaced `frame_step` apart."""
    if cfg.frame_group is not None:
        frames = resolve_frame_group(cfg.frame_group, nb_images)
        st.info(f"Manual frame group: {len(frames)} frame(s) processed "
                f"individually (1 curve per frame): {frames}")
        return [[f] for f in frames]

    binning = cfg.frame_binning
    if binning < 1:
        raise ValueError("frame_binning must be >= 1.")
    step = binning if cfg.frame_step is None else cfg.frame_step
    if step < binning:
        raise ValueError(f"frame_step={step} must be >= frame_binning={binning}.")
    if nb_images < binning:
        raise ValueError(f"frame_binning={binning} is larger than the number of images ({nb_images}).")

    nb_bins = (nb_images - binning) // step + 1
    n_used = (nb_bins - 1) * step + binning
    if n_used < nb_images:
        print(f"Warning: {nb_images - n_used} trailing image(s) will not be used.")
    if step > binning:
        print(f"Info: {step - binning} image(s) will be skipped between consecutive groups.")
    return [[b * step + k for k in range(binning)] for b in range(nb_bins)]


def frame_label(frame_group) -> str:
    """'5' for a single frame, '10-14' for a group of averaged frames."""
    if len(frame_group) == 1:
        return str(frame_group[0])
    return f"{frame_group[0]}-{frame_group[-1]}"


def render() -> ExperimentConfig:
    st.markdown("## ⚙️ Experiment configuration")
    c1, c2 = st.columns([6, 1],vertical_alignment="bottom")
    c1.text_input("Working directory", key="data_root")
    with c2.popover("Browse…", width='stretch'):
        folder_browser()

    col_files, col_params = st.columns(2)

    with col_files:
        st.markdown("### 📂 Upload files")
        poni_file = st.file_uploader(
                    "Poni file for the instrument calibration (required)",
                    type=['poni'],
                    key="calibration file"
                    )
        poni_path = None
        if poni_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".poni") as tmp_poni:
                tmp_poni.write(poni_file.getvalue())
                poni_path = tmp_poni.name
            poni_file=poni_path

        mask_file = st.file_uploader(
                    "Mask file (optional)",
                    type=['edf'],
                    key="mask file",
                )

        mask_path = None

        if mask_file is not None:
            # Create a temporary file on disk
            with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp_file:
                tmp_file.write(mask_file.getvalue()) # Write the bytes of the uploaded file to it
                mask_path = tmp_file.name # Get the absolute path (e.g.: /tmp/tmp_xyz.edf)


        dark_file = st.file_uploader(
                    "Dark file (optional)",
                    type=['edf'],
                    key="dark file",
                )
        dark = None
        if dark_file is not None:
            # Create a temporary file on disk
            with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp_file:
                tmp_file.write(dark_file.getvalue()) # Write the bytes of the uploaded file to it
                dark = tmp_file.name # Get the absolute path (e.g.: /tmp/tmp_xyz.edf)

        flat_file = st.file_uploader(
                    "Flat file (optional)",
                    type=['edf'],
                    key="flat file",
                )
        flat = None
        if flat_file is not None:
            # Create a temporary file on disk
            with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp_file:
                tmp_file.write(flat_file.getvalue()) # Write the bytes of the uploaded file to it
                flat = tmp_file.name # Get the absolute path (e.g.: /tmp/tmp_xyz.edf)

        spline_file = st.file_uploader(
                    "Spline file (optional)",
                    type=['spline'],
                    key="spline file",
                )
        spline = None
        if spline_file is not None:
            # Create a temporary file on disk
            with tempfile.NamedTemporaryFile(delete=False, suffix=".spline") as tmp_file:
                tmp_file.write(spline_file.getvalue()) # Write the bytes of the uploaded file to it
                spline = tmp_file.name # Get the absolute path (e.g.: /tmp/tmp_xyz.spline)
    with col_params:
        st.markdown("### ⚙️ Processing parameters")
    # wavelength fields
        polarization = st.number_input(
                "Polarization factor",
                value=0.99,
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                format="%.2f",
                help="Enter the polarization factor."
            )
        frame_binning = st.number_input(
            "Consecutive frame grouping (binning)",
            value=1,
            min_value=1,
            step=1,
            help="Number of consecutive frames averaged in a series")
        st.session_state["frame_binning"] = frame_binning if frame_binning is not None else 1

        frame_step = st.number_input(
                "Offset between frames (None = no averaging between series)",
                value=None,
                step=1,
                help="Offset (in frames) (skipping frames saves processing time)")

        st.session_state["frame_step"] = frame_step if frame_step is not None else 1

        pixel_binning = st.number_input(
            "Pixel binning (b × b)",
            value=1,
            min_value=1,
            step=1,
            help="b×b pixel binning of each image (1 = none): the image, mask, dark and "
                 "flat are averaged in b×b blocks. Reduces the integration time by a factor of ~b² "
                 "at the cost of q resolution. Incompatible with a spline file.")
        pixel_binning = int(pixel_binning)
        if pixel_binning > 1 and spline is not None:
            st.warning("Pixel binning is incompatible with a spline file: "
                       "it is ignored (binning = 1). Remove the spline to use it.")
            pixel_binning = 1
        st.session_state["pixel_binning"] = pixel_binning

        frame_group = None
        frame_group_txt = st.text_input(
            "Frame group (manual entry, optional)",
            value="",
            placeholder="e.g.: [0:6]  or  [0, 2, 5]",
            help="Empty (None) = all groups defined by binning/offset. Otherwise, only these frames "
                 "are processed, one curve per frame (binning and offset ignored). Python syntax, "
                 "0-based indices: [0:6] = frames 0 to 5 (end bound excluded), [2:], [:6], [0:10:2], "
                 "or a list/tuple: [0, 2, 5].")
        try:
            frame_group = _parse_frame_group(frame_group_txt)
        except (ValueError, SyntaxError):
            st.error("Invalid frame group: use a Python slice ([0:6], [2:], [0:10:2]) "
                     "or a list of integers ([0, 2, 5]).")

        position_tol = st.number_input(
            "Position tolerance for matching sample/reference (mm)",
            value=0.05,
            min_value=0.0,
            step=0.01,
            format="%.3f",
            help="Tolerance (in mm, 0.05 mm = 50 µm) on the difftz, samty and samtz motor positions "
                 "to match each sample image with the corresponding reference image.")



        root = st.session_state["data_root"]
        if os.path.isdir(root):
            save_config(data_root=root)
            files = list_files(root)
        else:
            st.error("Directory not found")
            files = []
    col_sample, col_ref = st.columns(2)

    # ========== SAMPLE COLUMN ==========
    with col_sample:
        st.markdown("### 🔵 Sample")

        st.markdown("#### Upload the diffraction data")


        #if st.button("Browse sample data..."):
        #    st.session_state["sample_path"] = pick_file()
        #sample_file = st.session_state.get("sample_path")
        sample_file = file_picker("Sample data file", "sample", files, root)



        entry_sample = st.number_input(
                    "Entry number in the sample data file",
                    value=0,
                    min_value=0,
                    step=1,
                    help="For h5 files, the entry number corresponds to the dataset index (starting from 0). For EDF files, the entry number is always 0.",
                )

    # ========== REFERENCE COLUMN ==========
    with col_ref:
        st.markdown("### 🔴 Reference")

        # --- 1. Upload files ---
        st.markdown("#### Upload files")


        #if st.button("Browse reference data..."):
        #    st.session_state["ref_path"] = pick_file()
        #ref_file = st.session_state.get("ref_path")
        ref_file = file_picker("Reference data file", "ref", files, root)

        entry_ref = st.number_input(
                    "Entry number in the reference data file",
                    value=0,
                    min_value=0,
                    step=1,
                    help="For h5 files, the entry number corresponds to the dataset index (starting from 0). For EDF files, the entry number is always 0.",
                )

    # Bad reference filtering
    st.markdown("### 🔴 Reference filtering")
    bad_ref_factor = None   # None = filtering disabled
    filter_bad_refs = st.checkbox(
        "Filter bad references",
        value=True,
        help="Reference frames clearly less intense than the median are replaced "
             "by the average of the good references.")
    if filter_bad_refs:
        bad_ref_factor = st.number_input(
            "Intensity threshold of a bad reference (x good ref.)",
            value=0.80, min_value=0.01, max_value=0.99, step=0.01, format="%.2f",
            help="A ref is bad if its mean intensity is below this factor x the intensity "
                 "of a good ref (0.8 by default).")

    return ExperimentConfig(
        sample_file=sample_file,
        ref_file=ref_file,
        poni_file=poni_file,
        mask_path=mask_path,
        dark=dark,
        flat=flat,
        spline=spline,
        polarization=polarization,
        entry_sample=entry_sample,
        entry_ref=entry_ref,
        frame_binning=frame_binning,
        frame_step=frame_step,
        bad_ref_factor=bad_ref_factor,
        frame_group=frame_group,
        pixel_binning=pixel_binning,
    )
