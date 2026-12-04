"""Tab "Extract xPDF" (framewise): extraction of the G(r) PDFs for each frame/group of frames."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import io
import re
import zipfile

from xpdfsuite_ID11 import extract_xpdf, XRDProcessor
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


def _safe(s: str) -> str:
    """Cleans a string for use as a file name."""
    return re.sub(r"[^\w.\-+]+", "_", str(s)).strip("_")


def _frames_tag(data: dict) -> str:
    """'frame0012' for a single frame, 'frames0010-0014' for a group (zero-padding: correct alphabetical sorting)."""
    frames = data["frames"]
    if len(frames) == 1:
        return f"frame{frames[0]:04d}"
    return f"frames{frames[0]:04d}-{frames[-1]:04d}"


def build_dat_files(res: dict, source_name: str, ext: str = "dat") -> dict[str, str]:
    """
    Builds {file_name: text_content} for each G(r) curve.

    Name: <source>_frame<NNNN>.<ext>  (or _frames<NNNN>-<MMMM> for a group of averaged frames)
    Header: '#frame= N' on the first line (first frame of the group).
    """
    files = {}
    for data in res.values():
        r = np.asarray(data["r"])
        G = np.asarray(data["G"])

        buf = io.StringIO()
        buf.write(f"#frame= {data['frame']}\n")
        buf.write(f"#source= {source_name}\n")
        buf.write(f"#frames= {data['frames']}\n")
        buf.write("#r(A)\tG(r)\n")
        np.savetxt(buf, np.column_stack([r, G]), fmt="%.6e", delimiter="\t")
        files[f"{_safe(source_name)}_{_frames_tag(data)}.{ext}"] = buf.getvalue()
    return files


def build_gr_files(res: dict, source_name: str, composition: str,
                   bgscale: float, rpoly: float, qmaxinst: float, qmin: float,
                   qmax: float, rmin: float, rmax: float, rstep: float) -> dict[str, str]:
    """
    Builds {file_name: text_content} for each G(r) curve in xpdfsuite .gr format
    (same header as the kin_app export).
    """
    files = {}
    for data in res.values():
        r = np.asarray(data["r"])
        G = np.asarray(data["G"])

        buf = io.StringIO()
        # xpdfsuite configuration
        buf.write("[DEFAULT]\n\n")
        buf.write("version = xpdfsuite 1.0\n\n")
        buf.write("#input and output specifications\n")
        buf.write("dataformat = q_A\n")
        buf.write("outputtype = gr\n\n")
        buf.write("#PDF calculation setup\n")
        buf.write("mode = xrays\n")
        buf.write(f"composition = {composition}\n")
        buf.write(f"bgscale = {bgscale:.5f}\n")
        buf.write(f"rpoly = {rpoly:.2f}\n")
        buf.write(f"qmaxinst = {qmaxinst:.2f}\n")
        buf.write(f"qmin = {qmin:.2f}\n")
        buf.write(f"qmax = {qmax:.2f}\n")
        buf.write(f"rmin = {rmin:.2f}\n")
        buf.write(f"rmax = {rmax:.2f}\n")
        buf.write(f"rstep = {rstep:.2f}\n\n")
        buf.write("# End of config --------------------------------------------------------------\n")
        buf.write("#### start data\n\n")
        buf.write("#S 1\n")
        buf.write("#L r(Å)  G(r)(Å^{-2})\n")

        np.savetxt(
            buf,
            np.column_stack([r, G]),
            fmt=["%.6f", "%.8f"],
        )
        files[f"{_safe(source_name)}_{_frames_tag(data)}.gr"] = buf.getvalue()
    return files


def zip_files(files: dict[str, str]) -> bytes:
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return mem.getvalue()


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


    st.markdown("## 🧮 Extract PDF")
    # ========== DEFAULT VALUES ==========
    _default_bgscale = st.session_state.get("bgscale", 1.0)
    _default_qmin = 0.5
    _default_qmax = 20.0
    _default_qmaxinst = 20.0
    _default_rpoly = 0.9
    _default_lorch = True
    _default_composition = "Au"

    # ========== INPUT PARAMETERS SECTION ==========
    st.markdown("## 📋 Input Parameters")

    if "composition" not in st.session_state:
        st.session_state["composition"] = _default_composition
    composition = st.text_input(
        "Chemical composition", placeholder="e.g., Au, NaCl, Au3Cu", key="composition",
    )

    st.markdown("## ⚙️ Extraction Parameters")

    col_out1, col_out2, col_out3, col_out4 = st.columns(4)

    with col_out1:
        st.markdown("**Desired R range**")
        rmin = st.number_input("rmin (Å)", value=0.0, step=0.1)
        rmax = st.number_input("rmax (Å)", value=50.0, step=0.1)
        rstep = st.number_input("rstep (Å)", value=0.01, step=0.001)



    with col_out2:
        st.markdown("**Q range used for the extraction**")

        qmin = st.number_input("qmin (Å⁻¹)", value=_default_qmin, step=0.01)
        qmax = st.number_input("qmax (Å⁻¹)", value=_default_qmax, step=0.01)


    with col_out3:
        st.markdown("**Parameters for the polynomial subtraction**")
        qmaxinst = st.number_input("qmaxinst (Å⁻¹)", value=_default_qmaxinst, step=0.01,help="Maximum Q value for the instrument correction. If None, the maximum Q value will be used.")
        rpoly = st.number_input("rpoly", value=_default_rpoly, step=0.01, help="Polynomial correction parameter. It should be kept < 1.5.")
        lorch = st.checkbox("Lorch", value=_default_lorch, help="Apply Lorch modification to the Fourier transform. It is recommended to keep this option checked.")

    with col_out4:
        st.markdown("**Background Scaling**")
        auto_bgscale_enabled = st.checkbox(
            "🔍 Automatic detection (1st PDF peak)",
            value=st.session_state.get("auto_bgscale_enabled", False),
            key="auto_bgscale_enabled",
            help="Searches for the bgscale that maximizes the height of the first G(r) peak.",
        )

        if auto_bgscale_enabled:
            r_peak_auto = st.number_input(
                "r of the 1st peak (Å)",
                value=st.session_state.get("r_peak_auto", 2.8),
                step=0.1,
                key="r_peak_auto",
            )
            if st.button("🔄 Compute optimal bgscale", key="btn_auto_bgscale_extract"):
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
                            bg_opt, h_opt, r_found = auto_bgscale(
                                q0, I0, Iref0, composition,
                                qmin=qmin, qmax=qmax, qmaxinst=qmaxinst,
                                rpoly=rpoly, Lorch=lorch, r_peak=r_peak_auto,
                            )
                            st.session_state["bgscale_value"] = bg_opt
                            st.success(
                                f"optimal bgscale = {bg_opt:.4f} "
                                f"(G(r) peak = {h_opt:.3f} at r = {r_found:.2f} Å)"
                            )
                        except Exception as exc:
                            st.error(f"Automatic detection failed: {exc}")

        if "bgscale_value" not in st.session_state:
            st.session_state["bgscale_value"] = _default_bgscale
        bgscale = st.number_input(
            "bgscale", step=0.01, key="bgscale_value",
            help="Scaling factor for the background subtraction. It should be kept < 1.5.",
        )
        st.session_state["bgscale"] = bgscale


    if st.button("Compute PDF", type="primary"):

        if sample_file is None:
            st.error("Please upload sample file ")
        else:
            nb_images = extract_number_of_images(sample_file, entry_sample, poni_file)

            # 1. Frame groups to process
            frame_groups = build_frame_groups(cfg, nb_images)
            nb_bins = len(frame_groups)
            st.session_state["nb_bins"] = nb_bins

            # 2. Sample/reference matching + sorting of good / bad references (air bubble)
            ref_frame_map = match_reference_frames(cfg)
            ref_correction = get_ref_correction(cfg)
            render_report(ref_correction, ref_frame_map)

            res = {}
            progress_bar_gr = st.progress(0, text="Computing the PDF...")

            # 3. PDF computation for each group of images
            for bin_idx, frame_group in enumerate(frame_groups):
                frame_arg = frame_group[0] if len(frame_group) == 1 else frame_group
                print(f"Processing frame group: {frame_group}")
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

                # 4. Loading the corresponding reference group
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
                else:
                    ref_processor = None

                # 5. PDF extraction
                r, G = extract_xpdf(
                    sample_processor,
                    ref_processor=ref_processor,
                    composition=composition,
                    rmin=rmin,
                    rmax=rmax,
                    rstep=rstep,
                    interactive=False,
                    plot=False,
                    bgscale=bgscale,
                    qmin=qmin,
                    qmax=qmax,
                    qmaxinst=qmaxinst,
                    rpoly=rpoly,
                    # Lorch=lorch,
                )
                # "frame" = first frame of the group
                res[str(frame_group)] = {"r": r, "G": G, "frame": frame_group[0], "frames": frame_group}

                progress_bar_gr.progress(
                    (bin_idx + 1) / nb_bins,
                    text=f"Computing PDF {bin_idx + 1}/{nb_bins}",
                )

            # 6. Finalization and storage in the Streamlit session
            progress_bar_gr.empty()
            st.session_state["samplename"] = sample_processor.samplename
            st.session_state["res"] = res

    # =========================================================
    # Rebuilding the figure from the stored data
    # =========================================================

    res = st.session_state.get("res")

    if res:

        apply_offset = st.checkbox(
            "Apply offset",
            value=True,
            key="apply_offset",
            help="Apply a vertical offset between successive PDF curves."
        )

        fig_gr_display = go.Figure()

        nb_curves = len(res)
        palette = px.colors.sample_colorscale(
            "Bluered",
            [i / max(nb_curves - 1, 1) for i in range(nb_curves)],
        )

        sample_name = st.session_state.get("samplename", "Unknown")

        fig_gr_display.update_layout(
            title=f"PDF - sample: {sample_name}",
            xaxis_title="r (Å)",
            yaxis_title="G(r)",
        )

        n = 0
        for i, data in enumerate(res.values()):
            prefix = "frame" if len(data["frames"]) == 1 else "frames"
            fig_gr_display.add_trace(
                go.Scatter(
                    x=data["r"],
                    y=data["G"] / data["G"].max() + (n if apply_offset else 0),
                    mode="lines",
                    name=f"{prefix} {frame_label(data['frames'])}",
                    line=dict(color=palette[i], width=2),
                )
            )
            if apply_offset:
                n += 0.02

        st.plotly_chart(fig_gr_display, use_container_width=True)

        if st.button("🪟 Open in a separate window", key="open_window_gr"):
            open_fig_in_browser(
                fig_gr_display,
                tab_title=f"G(r):{sample_name}",
                filename=f"PDFs_{sample_name}.html"
            )

        # ---------------------------------------------------------
        # Export TXT / DAT / GR
        # ---------------------------------------------------------
        st.markdown("### 💾 Export PDFs")
        col_e1, col_e2 = st.columns(2)
        with col_e1:
            export_ext = st.selectbox("Extension", ["dat", "txt", "gr"], key="export_ext")
        source_name = Path(cfg.sample_file).stem if cfg.sample_file else sample_name

        if export_ext == "gr":
            dat_files = build_gr_files(res, source_name, composition,
                                       bgscale, rpoly, qmaxinst, qmin, qmax, rmin, rmax, rstep)
        else:
            dat_files = build_dat_files(res, source_name, ext=export_ext)

        with col_e2:
            st.caption(f"{len(dat_files)} file(s), e.g.: `{next(iter(dat_files))}`")

        st.download_button(
            "⬇️ Download all (ZIP)",
            data=zip_files(dat_files),
            file_name=f"PDFs_{_safe(source_name)}.zip",
            mime="application/zip",
            key="dl_zip_pdf",
        )
