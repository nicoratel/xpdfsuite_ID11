"""Tab "Plot raw data" (framewise): image integration and frame-by-frame I(q) plotting."""

from __future__ import annotations

import json
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from xpdfsuite_ID11 import XRDProcessor
from xpdfsuite_ID11.app_utilities import open_fig_in_browser
from xpdfsuite_ID11.pdf_extraction import auto_bgscale
from xpdfsuite_ID11.utilities_process import (
    extract_number_of_images,
    replace_bad_reference_frames,
    get_ref_frame_group,
    ref_frame_arg,
)

from .configure_fw import ExperimentConfig, build_frame_groups, frame_label
from .ref_filter_fw import get_ref_correction, match_reference_frames, render_report


def render(cfg: ExperimentConfig) -> None:
    # --- Parameters provided by the "Configure Experiment" tab ---
    sample_file = cfg.sample_file
    ref_file = cfg.ref_file
    poni_file = cfg.poni_file
    mask_path = cfg.mask_path
    dark = cfg.dark
    flat = cfg.flat
    spline = cfg.spline
    polarization = cfg.polarization
    entry_sample = cfg.entry_sample
    entry_ref = cfg.entry_ref

    st.markdown("## 📈 Plot raw data")

    # ========== AUTOMATIC BGSCALE DETECTION ==========
    if "composition_iq" not in st.session_state:
        st.session_state["composition_iq"] = st.session_state.get("composition", "Au")
    composition_iq = st.text_input(
        "Chemical composition (for automatic bgscale detection)",
        key="composition_iq",
        placeholder="e.g., Au, NaCl, Au3Cu",
    )
    auto_bgscale_enabled = st.checkbox(
        "🔍 Automatic bgscale detection (1st PDF peak)",
        value=st.session_state.get("auto_bgscale_enabled_iq", False),
        key="auto_bgscale_enabled_iq",
        help="Searches for the bgscale that maximizes the height of the first G(r) peak.",
    )
    if auto_bgscale_enabled:
        if st.button("🔄 Compute optimal bgscale", key="btn_auto_bgscale_iq"):
            if sample_file is None or ref_file is None:
                st.error("Sample and reference files are required for automatic detection.")
            else:
                with st.spinner("Computing the optimal bgscale..."):
                    sample_processor0 = XRDProcessor(
                        sample_file, frame=0, poni_file=poni_file, mask=mask_path,
                        dark=dark, flat=flat, spline=spline,
                        polarization_factor=polarization, entry=entry_sample,binning=cfg.pixel_binning
                    )
                    ref_processor0 = XRDProcessor(
                        ref_file, frame=0, poni_file=poni_file, mask=mask_path,
                        dark=dark, flat=flat, spline=spline,
                        polarization_factor=polarization, entry=entry_ref,binning=cfg.pixel_binning
                    )
                    # Ref = LAST frame of the entry (not the first); replaced by the average
                    # of the good refs if it is a bad ref
                    last_ref_frame = ref_processor0.nb_frames_entry - 1
                    if last_ref_frame != 0:
                        ref_processor0 = XRDProcessor(
                            ref_file, frame=last_ref_frame, poni_file=poni_file, mask=mask_path,
                            dark=dark, flat=flat, spline=spline,
                            polarization_factor=polarization, entry=entry_ref, binning=cfg.pixel_binning
                        )  # image normalized by pico4 and binned (not the raw full-resolution data)
                    replace_bad_reference_frames(ref_processor0, [last_ref_frame], get_ref_correction(cfg))
                    q0, I0 = sample_processor0.integrate()
                    q0ref, Iref0 = ref_processor0.integrate()
                    Iref0 = np.interp(q0, q0ref, Iref0)
                    try:
                        bg_opt, h_opt, r_found = auto_bgscale(q0, I0, Iref0, composition_iq)
                        st.session_state["bgscale_value_iq"] = bg_opt
                        st.session_state["bgscale"] = bg_opt
                        st.success(
                            f"optimal bgscale = {bg_opt:.4f} "
                            f"(G(r) peak = {h_opt:.3f} at r = {r_found:.2f} Å)"
                        )
                    except Exception as exc:
                        st.error(f"Automatic detection failed: {exc}")

    # ========== PLOT RAW DATA SECTION ==========
    #checkbox to substract reference data
    subtract_ref = st.checkbox("Subtract reference data", value=False)
    # slider bgscale
    if "bgscale_value_iq" not in st.session_state:
        st.session_state["bgscale_value_iq"] = st.session_state.get("bgscale", 1.0)
    bgscale = st.slider(
        "Background scaling factor",
        min_value=0.0,
        max_value=2.0,
        step=0.01,
        key="bgscale_value_iq",
        help="Scaling factor for the background subtraction. It should be kept < 2.0",
    )
    # save the bgscale value in session state
    st.session_state["bgscale"] = bgscale


    # ========== PLOT RAW DATA SECTION ==========
    if st.button("Plot I(q)", type="primary"):

        if sample_file is None:
            st.error("Please upload sample file ")

        else:
            nb_images = extract_number_of_images(sample_file, entry_sample, poni_file)

            # 1. Frame groups to integrate
            frame_groups = build_frame_groups(cfg, nb_images)
            nb_bins = len(frame_groups)
            st.session_state["nb_bins"] = nb_bins

            # 2. Sample/reference matching + sorting of good / bad references (air bubble)
            ref_frame_map = match_reference_frames(cfg)
            ref_correction = get_ref_correction(cfg)
            render_report(ref_correction, ref_frame_map)

            palette = px.colors.sample_colorscale(
                "Bluered",
                [i / max(nb_bins - 1, 1) for i in range(nb_bins)],
            )

            # Only store the raw data so that the plot can be replayed
            # without redoing the costly integrations.
            bins_data = []
            progress_bar_iq = st.progress(0, text="Integrating frames...")

            # 3. Integration of each group of images
            for bin_idx, frame_group in enumerate(frame_groups):
                frame_arg = frame_group[0] if len(frame_group) == 1 else frame_group
                print(f"Integrating frame group: {frame_group}")
                sample_processor = XRDProcessor(
                    sample_file,
                    frame=frame_arg,
                    poni_file=poni_file,
                    mask=mask_path,
                    dark=dark,
                    flat=flat,
                    spline=spline,
                    polarization_factor=polarization,
                    entry=entry_sample, binning=cfg.pixel_binning
                )
                qsample, Isample = sample_processor.integrate()

                # 4. Integration of the corresponding reference, if available
                Iref = None
                if ref_file is not None:
                    frame_group_ref = get_ref_frame_group(frame_group, ref_frame_map, ref_correction)
                    ref_processor = XRDProcessor(
                        ref_file,
                        frame=ref_frame_arg(frame_group_ref),
                        poni_file=poni_file,
                        mask=mask_path,
                        dark=dark,
                        flat=flat,
                        spline=spline,
                        polarization_factor=polarization,
                        entry=entry_ref, binning=cfg.pixel_binning
                    )
                    replace_bad_reference_frames(ref_processor, frame_group_ref, ref_correction)
                    qref, Iref = ref_processor.integrate()

                # 5. Storage of the raw data ("frame" = first frame of the group)
                bins_data.append({
                    "frame": frame_group[0],
                    "frames": frame_group,
                    "qsample": qsample,
                    "Isample": Isample,
                    "Iref": Iref,
                    "color": palette[bin_idx],
                })
                progress_bar_iq.progress(
                    (bin_idx + 1) / nb_bins,
                    text=f"Integrating {bin_idx + 1}/{nb_bins}",
                )
            progress_bar_iq.empty()

            # 6. Storage in the Streamlit session
            st.session_state["samplename"] = sample_processor.samplename
            st.session_state["iq_raw_data"] = {
                "samplename": sample_processor.samplename,
                "bins": bins_data,
            }

    # ========== PLOT (cheap, replayed on every slider/checkbox interaction) ==========
    # Rebuilds the figure from the cached raw data (no new integration):
    # Iplot = Isample - bgscale * Iref is recomputed here with the current slider value.
    iq_raw_data = st.session_state.get("iq_raw_data")
    if iq_raw_data and iq_raw_data.get("bins"):
        fig_title = f"I(q)-{st.session_state.get('samplename')}"

        fig = go.Figure(
            layout=go.Layout(
                title=fig_title,
                xaxis_title="q ($Å^{-1}$)",
                yaxis_title="I(q)",
            )
        )
        for bin_data in iq_raw_data["bins"]:
            qsample = bin_data["qsample"]
            Isample = bin_data["Isample"]
            Iref = bin_data["Iref"]
            if subtract_ref and Iref is not None:
                Iplot = Isample - bgscale * Iref
            else:
                Iplot = Isample
            prefix = "frame" if len(bin_data["frames"]) == 1 else "frames"
            fig.add_trace(go.Scatter(
                x=qsample, y=Iplot, mode="lines",
                line=dict(color=bin_data["color"]),
                name=f"{prefix} {frame_label(bin_data['frames'])}",
            ))

        st.plotly_chart(fig, use_container_width=True)

        if st.button("🪟 Open in a separate window", key="open_window_iq"):
            safe_name = f"iq_{iq_raw_data['samplename']}".replace(" ", "_")
            open_fig_in_browser(fig, tab_title=fig_title, filename=f"{safe_name}.html")
    st.download_button(
    label="Download I(q) data as JSON",
    data=json.dumps(st.session_state.get("iq_raw_data"), indent=4,default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
    file_name=f"IQ_peak_evolution_data_{st.session_state.get('samplename')}.json",
    mime="application/json",
    key="download_iq_data"
)
