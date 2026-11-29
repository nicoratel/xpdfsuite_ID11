"""Onglet « Plot raw data » : intégration des images et tracé de I(q)."""

from __future__ import annotations

import json
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from xpdfsuite_ID11 import XRDProcessor
from xpdfsuite_ID11.app_utilities import open_fig_in_browser
from xpdfsuite_ID11.pdf_extraction import auto_bgscale
from xpdfsuite_ID11.utilities_process import (
    compute_reaction_time_stop_flow,
    convert_position_to_time,
    extract_number_of_images,
    match_frames_by_motor_positions,
    replace_bad_reference_frames,
    get_ref_frame_group,
    ref_frame_arg,
)

from .configure import ExperimentConfig, resolve_frame_group
from .ref_filter import get_ref_correction, render_report
position_tol=0.05

def render(cfg: ExperimentConfig) -> None:
    # --- Paramètres fournis par l'onglet « Configure Experiment » ---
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
    frame_binning = cfg.frame_binning
    frame_step = cfg.frame_step
    #nb_repeats = cfg.nb_repeats
    option = cfg.option
    position0 = cfg.position0
    

    st.markdown("## 📈 Plot raw data")

    # ========== DÉTECTION AUTOMATIQUE DU BGSCALE ==========
    if "composition_iq" not in st.session_state:
        st.session_state["composition_iq"] = st.session_state.get("composition", "Au")
    composition_iq = st.text_input(
        "Chemical composition (pour la détection auto du bgscale)",
        key="composition_iq",
        placeholder="e.g., Au, NaCl, Au3Cu",
    )
    auto_bgscale_enabled = st.checkbox(
        "🔍 Détection automatique du bgscale (1er pic PDF)",
        value=st.session_state.get("auto_bgscale_enabled_iq", False),
        key="auto_bgscale_enabled_iq",
        help="Recherche le bgscale qui maximise la hauteur du premier pic de G(r).",
    )
    if auto_bgscale_enabled:
        if st.button("🔄 Calculer bgscale optimal", key="btn_auto_bgscale_iq"):
            if sample_file is None or ref_file is None:
                st.error("Fichiers échantillon et référence requis pour la détection automatique.")
            else:
                with st.spinner("Calcul du bgscale optimal..."):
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
                    # Ref = DERNIÈRE frame de l'entry (et non la première) ; remplacée par la moyenne
                    # des bonnes refs si c'est une mauvaise ref
                    last_ref_frame = ref_processor0.nb_frames_entry - 1
                    if last_ref_frame != 0:
                        ref_processor0 = XRDProcessor(
                            ref_file, frame=last_ref_frame, poni_file=poni_file, mask=mask_path,
                            dark=dark, flat=flat, spline=spline,
                            polarization_factor=polarization, entry=entry_ref, binning=cfg.pixel_binning
                        )  # img normalisée par pico4 et binnée (et non la donnée brute pleine résolution)
                    replace_bad_reference_frames(ref_processor0, [last_ref_frame], get_ref_correction(cfg))
                    q0, I0 = sample_processor0.integrate()
                    q0ref, Iref0 = ref_processor0.integrate()
                    Iref0 = np.interp(q0, q0ref, Iref0)
                    try:
                        bg_opt, h_opt, r_found = auto_bgscale(q0, I0, Iref0, composition_iq)
                        st.session_state["bgscale_value_iq"] = bg_opt
                        st.session_state["bgscale"] = bg_opt
                        st.success(
                            f"bgscale optimal = {bg_opt:.4f} "
                            f"(pic G(r) = {h_opt:.3f} à r = {r_found:.2f} Å)"
                        )
                    except Exception as exc:
                        st.error(f"Échec de la détection automatique : {exc}")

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
    # Appariement des frames de l'échantillon avec celles de la référence par position
    # moteur (difftz/samty/samtz), à la place de l'hypothèse "même indice de frame".
    ref_frame_map = {}
    if ref_file is not None:
        matches, unmatched = match_frames_by_motor_positions(
            sample_file, ref_file, tol=position_tol,
            entry_sample=entry_sample, entry_ref=entry_ref)
        ref_frame_map = {m['sample_frame']: m['ref_frame'] for m in matches}
        if unmatched:
            missing = [u['sample_frame'] for u in unmatched]
            fallback_txt = ("la moyenne des bonnes références sera utilisée à la place"
                            if cfg.bad_ref_factor
                            else "indice identique utilisé en secours pour celles-ci")
            st.warning(f"Aucune image de référence trouvée à {position_tol*1000:.0f} µm près pour les "
                        f"frames échantillon {missing} ; {fallback_txt}.")

    if st.button("Plot I(q)", type="primary"):
            
            if sample_file is None:
                st.error("Please upload sample file ")
                
            else:
                # Call the appropriate function based on the selected option
                nb_images = extract_number_of_images(sample_file, entry_sample, poni_file)
                # Lost flow experiment
                
                if option == "lost_flow":

                    # ---------------------------------------------------------
                    # 1. Définition du pas et calcul du nombre de groupes
                    # ---------------------------------------------------------
                    if frame_step is None:
                        # Groupes consécutifs, sans saut d'images
                        frame_step_eff = frame_binning
                    else:
                        # frame_step définit l'espacement entre deux groupes
                        if frame_step < frame_binning:
                            raise ValueError(
                                f"frame_step={frame_step} must be >= "
                                f"frame_binning={frame_binning}."
                            )
                        frame_step_eff = frame_step

                    if frame_binning < 1:
                        raise ValueError("frame_binning must be >= 1.")

                    # Nombre de groupes complets possibles
                    if nb_images < frame_binning:
                        nb_bins = 0
                    else:
                        nb_bins = (
                            (nb_images - frame_binning) // frame_step_eff + 1
                        )

                    if nb_bins == 0:
                        raise ValueError(
                            f"frame_binning={frame_binning} is larger than "
                            f"the number of images ({nb_images})."
                        )

                    # Indice de la dernière image utilisée (exclusif)
                    n_images_used = (
                        (nb_bins - 1) * frame_step_eff + frame_binning
                    )

                    if n_images_used < nb_images:
                        print(
                            f"Warning: {nb_images - n_images_used} trailing image(s) "
                            f"will not be used."
                        )

                    if frame_step_eff > frame_binning:
                        print(
                            f"Info: {frame_step_eff - frame_binning} image(s) "
                            f"will be skipped between consecutive groups."
                        )

                    # Saisie manuelle des frames (onglet Configure) : seules ces frames sont traitées,
                    # une courbe par frame (frame_binning et frame_step ignorés)
                    manual_groups = None
                    if cfg.frame_group is not None:
                        manual_frames = resolve_frame_group(cfg.frame_group, nb_images)
                        manual_groups = [[f] for f in manual_frames]
                        nb_bins = len(manual_groups)
                        st.info(f"Frame group manuel : {len(manual_frames)} frame(s) traitée(s) "
                                f"individuellement (1 courbe par frame) : {manual_frames}")


                    st.session_state["nb_bins"] = nb_bins

                    # Tri bonnes / mauvaises références (bulle d'air)
                    ref_correction = get_ref_correction(cfg)
                    render_report(ref_correction, ref_frame_map)

                    # ---------------------------------------------------------
                    # 2. Initialisation du processeur et des couleurs
                    # ---------------------------------------------------------
                    sample_processor = XRDProcessor(
                        sample_file,
                        frame=0,
                        poni_file=poni_file,
                        mask=mask_path,
                        dark=dark,
                        flat=flat,
                        spline=spline,
                        polarization_factor=polarization,
                        entry=entry_sample,binning=cfg.pixel_binning
                    )

                    st.session_state["samplename"] = sample_processor.samplename

                    palette = px.colors.sample_colorscale(
                        "Bluered",
                        [i / max(nb_bins - 1, 1) for i in range(nb_bins)],
                    )

                    # Ne stocke que les données brutes pour permettre de rejouer
                    # le tracé sans refaire les intégrations coûteuses.
                    bins_data = []

                    progress_bar_iq_lostflow = st.progress(
                        0,
                        text="Intégration des frames en cours...",
                    )

                    # ---------------------------------------------------------
                    # 3. Intégration de chaque groupe d'images
                    # ---------------------------------------------------------
                    for bin_idx in range(nb_bins):

                        couleur_courbe = palette[bin_idx % len(palette)]

                        # Début du groupe courant
                        base = bin_idx * frame_step_eff

                        # Images à intégrer dans ce groupe
                        frame_group = (
                            list(manual_groups[bin_idx]) if manual_groups is not None
                            else [base + k for k in range(frame_binning)]
                        )
                        frame_arg = (
                            frame_group[0]
                            if len(frame_group) == 1
                            else frame_group
                        )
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
                            entry=entry_sample,binning=cfg.pixel_binning
                        )
                        qsample, Isample = sample_processor.integrate()
                        # -----------------------------------------------------
                        # 4. Récupération des positions des moteurs
                        # -----------------------------------------------------
                        scanned = sample_processor.scanned_motors
                        # Position supposée constante sur les frames binnées :
                        # on récupère la position de la première frame du groupe.
                        position = {
                            motor: (
                                value[frame_group[0]]
                                if frame_binning == 1
                                else value[frame_group][0]
                            )
                            for motor, value in scanned.items()
                        }
                        # Vecteur [z, y] (moteur Z, moteur Y), voir docstring de convert_position_to_time
                        position_tuple = np.array([
                            next(
                                (v for m, v in position.items() if "z" in m),
                                0.0,
                            ),
                            next(
                                (v for m, v in position.items() if "y" in m),
                                0.0,
                            ),
                        ])
                        print(
                            f"position tuple for frame group {frame_group}: "
                            f"{position_tuple}"
                        )
                        time = convert_position_to_time(
                            position_tuple,
                            position0=position0                       
                        )
                        # -----------------------------------------------------
                        # 5. Intégration de la référence, si disponible
                        # -----------------------------------------------------
                        Iref = None
                        if ref_file is not None:
                            frame_group_ref = get_ref_frame_group(frame_group, ref_frame_map, ref_correction)
                            frame_arg_ref = ref_frame_arg(frame_group_ref)
                            ref_processor = XRDProcessor(
                                ref_file,
                                frame=frame_arg_ref,
                                poni_file=poni_file,
                                mask=mask_path,
                                dark=dark,
                                flat=flat,
                                spline=spline,
                                polarization_factor=polarization,
                                entry=entry_ref,binning=cfg.pixel_binning
                            )
                            replace_bad_reference_frames(
                                ref_processor, frame_group_ref, ref_correction)
                            qref, Iref = ref_processor.integrate()
                        # -----------------------------------------------------
                        # 6. Stockage des données brutes
                        # -----------------------------------------------------
                        bins_data.append({
                            "time": time,
                            "qsample": qsample,
                            "Isample": Isample,
                            "Iref": Iref,
                            "color": couleur_courbe,
                        })
                        progress_bar_iq_lostflow.progress(
                            (bin_idx + 1) / nb_bins,
                            text=f"Intégration {bin_idx + 1}/{nb_bins}",
                        )
                    progress_bar_iq_lostflow.empty()
                    # ---------------------------------------------------------
                    # 7. Stockage dans la session Streamlit
                    # ---------------------------------------------------------
                    st.session_state["iq_raw_data"] = {
                        "option": "lost_flow",
                        "samplename": sample_processor.samplename,
                        "bins": bins_data,
                    }
                # ======================+ STOP FLOW =========================   
# ====================== STOP FLOW =========================
                elif option == "stop_flow":
                    # ---------------------------------------------------------
                    # 1. Définition du pas et calcul du nombre de groupes
                    # ---------------------------------------------------------
                    if frame_binning < 1:
                        raise ValueError("frame_binning must be >= 1.")
                    if frame_step is None:
                        # Groupes consécutifs, sans saut d'images
                        frame_step_eff = frame_binning
                    else:
                        # frame_step définit l'espacement entre les débuts des groupes
                        if frame_step < frame_binning:
                            raise ValueError(
                                f"frame_step={frame_step} must be >= "
                                f"frame_binning={frame_binning}."
                            )
                        frame_step_eff = frame_step
                    # Nombre de groupes complets possibles
                    if nb_images < frame_binning:
                        nb_bins = 0
                    else:
                        nb_bins = (
                            (nb_images - frame_binning) // frame_step_eff + 1
                        )
                    if nb_bins == 0:
                        raise ValueError(
                            f"frame_binning={frame_binning} is larger than "
                            f"the number of images ({nb_images})."
                        )
                    # Indice de la dernière image utilisée (exclusif)
                    n_images_used = (
                        (nb_bins - 1) * frame_step_eff + frame_binning
                    )
                    if n_images_used < nb_images:
                        print(
                            f"Warning: {nb_images - n_images_used} trailing image(s) "
                            f"will not be used."
                        )
                    if frame_step_eff > frame_binning:
                        print(
                            f"Info: {frame_step_eff - frame_binning} image(s) "
                            f"will be skipped between consecutive groups."
                        )
                    st.session_state["nb_bins"] = nb_bins

                    # Tri bonnes / mauvaises références (bulle d'air), comme en lost_flow
                    ref_correction = get_ref_correction(cfg)
                    render_report(ref_correction, ref_frame_map)

                    # ---------------------------------------------------------
                    # 2. Initialisation du processeur et des couleurs
                    # ---------------------------------------------------------
                    sample_processor = XRDProcessor(
                        sample_file,
                        frame=0,
                        poni_file=poni_file,
                        mask=mask_path,
                        dark=dark,
                        flat=flat,
                        spline=spline,
                        polarization_factor=polarization,
                        entry=entry_sample,binning=cfg.pixel_binning
                    )
                    st.session_state["samplename"] = sample_processor.samplename
                    palette = px.colors.sample_colorscale(
                        "Bluered",
                        [i / max(nb_bins - 1, 1) for i in range(nb_bins)],
                    )
                    # Stockage des données brutes, sans construire la figure
                    bins_data = []
                    progress_bar_iq_stopflow = st.progress(
                        0,
                        text="Intégration des frames en cours...",
                    )
                    # ---------------------------------------------------------
                    # 3. Intégration de chaque groupe d'images
                    # ---------------------------------------------------------
                    for bin_idx in range(nb_bins):
                        couleur_courbe = palette[bin_idx % len(palette)]
                        # Début du groupe courant
                        base = bin_idx * frame_step_eff
                        # Images constituant le groupe
                        frame_group = [
                            base + k for k in range(frame_binning)
                        ]
                        frame_arg = (
                            frame_group[0]
                            if len(frame_group) == 1
                            else frame_group
                        )
                        # Première frame du groupe, utilisée pour associer le temps
                        time_arg = frame_group[0]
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
                            entry=entry_sample,binning=cfg.pixel_binning
                        )
                        path_sf = Path(sample_file)
                        # Extraction du préfixe du sample
                        sample_name = path_sf.stem.split("_sf")[0]
                        # Reconstruction du chemin
                        try:
                            filez2 = (
                                path_sf.parent.parent
                                / f"{sample_name}_scan_z2"
                                / f"{sample_name}_scan_z2.h5"
    )

                            processor_scanz2 = XRDProcessor(
                                filez2,
                                poni_file=poni_file,
                                mask=mask_path,
                                dark=dark,
                                flat=flat,
                                spline=spline,
                                polarization_factor=polarization,
                                entry=entry_sample
                            )
                        except:
                            filez2 = (
                                path_sf.parent.parent
                                / f"{sample_name}_scan_z1"
                                / f"{sample_name}_scan_z1.h5"
    )

                            processor_scanz2 = XRDProcessor(
                                filez2,
                                poni_file=poni_file,
                                mask=mask_path,
                                dark=dark,
                                flat=flat,
                                spline=spline,
                                polarization_factor=polarization,
                                entry=entry_sample
                            )

                        qsample, Isample = sample_processor.integrate()

                        # -----------------------------------------------------
                        # 4. Récupération du temps de réaction
                        # -----------------------------------------------------
                        reaction_time = compute_reaction_time_stop_flow(
                            sample_processor, processor_scanz2
                        )

                        
                        if reaction_time is not None:
                            print(f"Reaction time for frame group {frame_group}: {reaction_time}")
                            time_arg = frame_group[0]
                            print(f"Reaction time for frame group {frame_group}: {reaction_time}")
                            print(f"Time argument for frame group {frame_group}: {time_arg}")
                            time = reaction_time[time_arg]
                            
                        else:
                            time = None

                        


                        # -----------------------------------------------------
                        # 5. Intégration de la référence, si disponible
                        # -----------------------------------------------------
                        Iref = None

                        if ref_file is not None:

                            frame_group_ref = get_ref_frame_group(frame_group, ref_frame_map, ref_correction)
                            frame_arg_ref = ref_frame_arg(frame_group_ref)

                            ref_processor = XRDProcessor(
                                ref_file,
                                frame=frame_arg_ref,
                                poni_file=poni_file,
                                mask=mask_path,
                                dark=dark,
                                flat=flat,
                                spline=spline,
                                polarization_factor=polarization,
                                entry=entry_ref,binning=cfg.pixel_binning
                            )

                            replace_bad_reference_frames(
                                ref_processor, frame_group_ref, ref_correction)
                            qref, Iref = ref_processor.integrate()

                        # -----------------------------------------------------
                        # 6. Stockage des données brutes
                        # -----------------------------------------------------
                        bins_data.append({
                            "time": time,
                            "qsample": qsample,
                            "Isample": Isample,
                            "Iref": Iref,
                            "color": couleur_courbe,
                        })

                        progress_bar_iq_stopflow.progress(
                            (bin_idx + 1) / nb_bins,
                            text=f"Intégration {bin_idx + 1}/{nb_bins}",
                        )

                    progress_bar_iq_stopflow.empty()

                    # ---------------------------------------------------------
                    # 7. Stockage dans la session Streamlit
                    # ---------------------------------------------------------
                    st.session_state["iq_raw_data"] = {
                        "option": "stop_flow",
                        "samplename": sample_processor.samplename,
                        "bins": bins_data,
                    }


    # ========== TRACÉ (peu coûteux, rejoué à chaque interaction du slider/case à cocher) ==========
    # Reconstruit la figure à partir des données brutes mises en cache (pas de nouvelle intégration) :
    # Iplot = Isample - bgscale * Iref est recalculé ici avec la valeur courante du slider.
    iq_raw_data = st.session_state.get("iq_raw_data")
    if iq_raw_data and iq_raw_data.get("bins"):
        label_option = "Lost flow" if iq_raw_data["option"] == "lost_flow" else "Stop flow"
        fig_title = f"I(q)-{st.session_state.get('samplename')}-{label_option}"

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
            time = bin_data["time"]
            if subtract_ref and Iref is not None:
                Iplot = Isample - bgscale * Iref
            else:
                Iplot = Isample
            time_label = f"t= {time:.2f} s" if time is not None else "t= N/A"
            fig.add_trace(go.Scatter(
                x=qsample, y=Iplot, mode="lines",
                line=dict(color=bin_data["color"]), name=time_label,
            ))

        st.plotly_chart(fig, use_container_width=True)

        if st.button("🪟 Ouvrir dans une fenêtre séparée", key="open_window_iq"):
            safe_name = f"iq_{label_option}_{iq_raw_data['samplename']}".replace(" ", "_")
            open_fig_in_browser(fig, tab_title=fig_title, filename=f"{safe_name}.html")
    st.download_button(
    label="Download I(q) data as JSON",
    data=json.dumps(st.session_state.get("iq_raw_data"), indent=4,default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
    file_name=f"IQ_peak_evolution_data_{st.session_state.get('samplename')}.json",
    mime="application/json",
    key="download_iq_data"
)