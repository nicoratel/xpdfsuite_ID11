"""Sample/reference matching and bad reference detection (air bubble) for the framewise tabs."""

from __future__ import annotations

import os
import numpy as np
import streamlit as st
import plotly.graph_objects as go

from xpdfsuite_ID11.utilities_process import (
    match_frames_by_motor_positions,
    prepare_bad_reference_correction,
    print_bad_reference_report,
)


@st.cache_resource(show_spinner="Detecting bad references...")
def _cached_correction(ref_file, entry_ref, mask_path, factor, mtime):
    # mtime is part of the cache key: a modified file is reprocessed.
    return prepare_bad_reference_correction(
        ref_file, entry_ref=entry_ref, mask_file=mask_path, factor=factor)


def match_reference_frames(cfg, position_tol: float = 0.05) -> dict:
    """{sample frame: reference frame}, matched by motor positions (difftz, samty).

    Empty dictionary without a reference, or if the motors are absent from the files: the reference
    frames are then taken at the same index as the sample (or replaced by the average of the
    good refs if filtering is active).
    """
    if cfg.ref_file is None:
        return {}
    try:
        matches, unmatched = match_frames_by_motor_positions(
            cfg.sample_file, cfg.ref_file, tol=position_tol,
            entry_sample=cfg.entry_sample, entry_ref=cfg.entry_ref)
    except (KeyError, ValueError) as exc:
        st.warning(f"Matching by motor position impossible ({exc}): "
                   "reference frames taken at the same index as the sample.")
        return {}

    if unmatched:
        missing = [u["sample_frame"] for u in unmatched]
        fallback_txt = ("the average of the good references will be used instead"
                        if cfg.bad_ref_factor
                        else "same index used as a fallback for these")
        st.warning(f"No reference image found within {position_tol * 1000:.0f} µm for the "
                   f"sample frames {missing}; {fallback_txt}.")
    return {m["sample_frame"]: m["ref_frame"] for m in matches}


def get_ref_correction(cfg):
    """Ref correction for the current config, or None (no ref, or disabled)."""
    if cfg.ref_file is None or not cfg.bad_ref_factor:
        return None
    return _cached_correction(cfg.ref_file, cfg.entry_ref, cfg.mask_path,
                              float(cfg.bad_ref_factor), os.path.getmtime(cfg.ref_file))


def render_report(correction, ref_frame_map=None) -> None:
    """Displays the ref sorting in the app (+ terminal print)."""
    if correction is None:
        return
    print_bad_reference_report(correction, ref_frame_map)
    intensities = correction["intensities"]
    bad = sorted(correction["bad"])
    n = len(intensities)
    level, factor = correction["ref_level"], correction["factor"]

    if not bad:
        st.success(f"References: no bad ref detected among {n} frames.")
    else:
        st.warning(f"References: {len(bad)}/{n} bad ref(s) detected (frames {bad}), "
                   f"replaced by the average of the {n - len(bad)} good refs.")

    with st.expander("Reference sorting details"):
        idx = np.arange(n)
        is_bad = np.isin(idx, bad)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=idx[~is_bad], y=intensities[~is_bad], mode="markers",
                                 name="good ref", marker=dict(color="royalblue")))
        fig.add_trace(go.Scatter(x=idx[is_bad], y=intensities[is_bad], mode="markers",
                                 name="bad ref", marker=dict(color="red", size=9)))
        fig.add_hline(y=factor * level, line_dash="dash",
                      annotation_text=f"threshold = {factor:.2f} x good ref")
        fig.update_layout(xaxis_title="reference frame",
                          yaxis_title="mean intensity (unmasked pixels)")
        st.plotly_chart(fig, use_container_width=True)
