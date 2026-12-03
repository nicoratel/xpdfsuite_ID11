"""Onglet « Configure Experiment » (framewise) : fichiers, paramètres de traitement, sélection des frames."""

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
    """Paramètres de l'expérience, produits par l'onglet Configure et lus par les autres."""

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
    bad_ref_factor: float | None = None  # None = filtrage des mauvaises refs désactivé
    frame_group: slice | tuple | None = None  # saisie manuelle des frames à traiter (None = tous)
    pixel_binning: int = 1  # binning b x b des pixels de chaque image (1 = aucun)


_SLICE_RE = re.compile(r"\[?\s*(-?\d*)\s*:\s*(-?\d*)\s*(?::\s*(-?\d*))?\s*\]?")


def _parse_frame_group(text):
    """
    Syntaxe Python -> slice ou tuple de frames ; vide -> None. Lève ValueError/SyntaxError si invalide.
      '[0:6]', '0:6', '[:6]', '[2:]', '[0:10:2]', '[-3:]'  -> slice (résolue plus tard avec nb_images)
      '[0, 2, 5]', '(0, 2, 5)', '3'                        -> tuple d'indices
    """
    text = (text or "").strip()
    if not text:
        return None
    m = _SLICE_RE.fullmatch(text)
    if m:
        if text.startswith("[") != text.endswith("]"):
            raise ValueError("crochets non appariés")
        start, stop, step = (int(x) if x else None for x in m.groups())
        if step == 0:
            raise ValueError("pas nul")
        return slice(start, stop, step)
    value = ast.literal_eval(text)
    if isinstance(value, int) and not isinstance(value, bool):
        value = (value,)
    if (not isinstance(value, (list, tuple)) or not value
            or any(not isinstance(i, int) or isinstance(i, bool) for i in value)):
        raise ValueError("liste d'entiers attendue")
    return tuple(value)


def resolve_frame_group(frame_group, nb_images):
    """Convertit la saisie (slice ou tuple) en liste d'indices de frames valides (0-based)."""
    if isinstance(frame_group, slice):
        frames = list(range(nb_images))[frame_group]
    else:
        frames = list(frame_group)
        out = [f for f in frames if f < 0 or f >= nb_images]
        if out:
            raise ValueError(f"frame_group : indices {out} hors limites (0 à {nb_images - 1}).")
    if not frames:
        raise ValueError(f"frame_group ne sélectionne aucune frame (nombre d'images : {nb_images}).")
    return frames


def build_frame_groups(cfg: ExperimentConfig, nb_images: int) -> list[list[int]]:
    """Groupes de frames (0-based) à traiter : saisie manuelle (1 frame par groupe), sinon groupes de
    `frame_binning` frames dont les débuts sont espacés de `frame_step`."""
    if cfg.frame_group is not None:
        frames = resolve_frame_group(cfg.frame_group, nb_images)
        st.info(f"Frame group manuel : {len(frames)} frame(s) traitée(s) "
                f"individuellement (1 courbe par frame) : {frames}")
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
    """'5' pour une frame, '10-14' pour un groupe de frames moyennées."""
    if len(frame_group) == 1:
        return str(frame_group[0])
    return f"{frame_group[0]}-{frame_group[-1]}"


def render() -> ExperimentConfig:
    st.markdown("## ⚙️ Configuration de l'expérience")
    c1, c2 = st.columns([6, 1],vertical_alignment="bottom")
    c1.text_input("Dossier de travail", key="data_root")
    with c2.popover("Parcourir…", width='stretch'):
        folder_browser()

    col_files, col_params = st.columns(2)

    with col_files:
        st.markdown("### 📂 Téléverser les fichiers")
        poni_file = st.file_uploader(
                    "Fichier poni pour la calibration de l'instrument (obligatoire)",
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
                    "Fichier de masque (optionnel)",
                    type=['edf'],
                    key="mask file",
                )

        mask_path = None

        if mask_file is not None:
            # On crée un fichier temporaire sur le disque dur
            with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp_file:
                tmp_file.write(mask_file.getvalue()) # On y écrit les octets du fichier téléchargé
                mask_path = tmp_file.name # On récupère le chemin absolu (ex: /tmp/tmp_xyz.edf)

        
        dark_file = st.file_uploader(
                    "Fichier dark (optionnel)",
                    type=['edf'],
                    key="dark file",
                )
        dark = None
        if dark_file is not None:
            # On crée un fichier temporaire sur le disque dur
            with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp_file:
                tmp_file.write(dark_file.getvalue()) # On y écrit les octets du fichier téléchargé
                dark = tmp_file.name # On récupère le chemin absolu (ex: /tmp/tmp_xyz.edf)

        flat_file = st.file_uploader(
                    "Fichier flat (optionnel)",
                    type=['edf'],
                    key="flat file",
                )
        flat = None
        if flat_file is not None:
            # On crée un fichier temporaire sur le disque dur
            with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp_file:
                tmp_file.write(flat_file.getvalue()) # On y écrit les octets du fichier téléchargé
                flat = tmp_file.name # On récupère le chemin absolu (ex: /tmp/tmp_xyz.edf)

        spline_file = st.file_uploader(
                    "Fichier spline (optionnel)",
                    type=['spline'],
                    key="spline file",
                )
        spline = None
        if spline_file is not None:
            # On crée un fichier temporaire sur le disque dur
            with tempfile.NamedTemporaryFile(delete=False, suffix=".spline") as tmp_file:
                tmp_file.write(spline_file.getvalue()) # On y écrit les octets du fichier téléchargé
                spline = tmp_file.name # On récupère le chemin absolu (ex: /tmp/tmp_xyz.spline)
    with col_params:
        st.markdown("### ⚙️ Paramètres de traitement")
    # champs pour la longueur d'onde
        polarization = st.number_input(
                "Facteur de polarisation",
                value=0.99,
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                format="%.2f",
                help="entrer le facteur de polarisation."
            )
        frame_binning = st.number_input(
            "Regroupement d'images consécutives (binning)",
            value=1,
            min_value=1,
            step=1,
            help="nb de frames consécutives moyennées dans une série")
        st.session_state["frame_binning"] = frame_binning if frame_binning is not None else 1
        
        frame_step = st.number_input(
                "Décalage entre les frames (None = pas de moyenne inter-séries)",
                value=None,
                step=1,
                help="décalage (en frames) (skip frames- permet de gagner du temps de traitement))")
        
        st.session_state["frame_step"] = frame_step if frame_step is not None else 1

        pixel_binning = st.number_input(
            "Binning des pixels (b × b)",
            value=1,
            min_value=1,
            step=1,
            help="Binning b×b des pixels de chaque image (1 = aucun) : l'image, le masque, le dark et "
                 "le flat sont moyennés par blocs de b×b. Réduit le temps d'intégration d'un facteur ~b² "
                 "au prix de la résolution en q. Incompatible avec un fichier spline.")
        pixel_binning = int(pixel_binning)
        if pixel_binning > 1 and spline is not None:
            st.warning("Le binning des pixels est incompatible avec un fichier spline : "
                       "il est ignoré (binning = 1). Retirer la spline pour l'utiliser.")
            pixel_binning = 1
        st.session_state["pixel_binning"] = pixel_binning

        frame_group = None
        frame_group_txt = st.text_input(
            "Frame group (saisie manuelle, optionnel)",
            value="",
            placeholder="ex : [0:6]  ou  [0, 2, 5]",
            help="Vide (None) = tous les groupes définis par binning/décalage. Sinon, seules ces frames "
                 "sont traitées, une courbe par frame (binning et décalage ignorés). Syntaxe Python, "
                 "indices 0-based : [0:6] = frames 0 à 5 (borne de fin exclue), [2:], [:6], [0:10:2], "
                 "ou une liste/tuple : [0, 2, 5].")
        try:
            frame_group = _parse_frame_group(frame_group_txt)
        except (ValueError, SyntaxError):
            st.error("Frame group invalide : utiliser une slice Python ([0:6], [2:], [0:10:2]) "
                     "ou une liste d'entiers ([0, 2, 5]).")

        position_tol = st.number_input(
            "Tolérance de position pour apparier échantillon/référence (mm)",
            value=0.05,
            min_value=0.0,
            step=0.01,
            format="%.3f",
            help="Tolérance (en mm, 0.05 mm = 50 µm) sur les positions des moteurs difftz, samty et samtz "
                 "pour apparier chaque image de l'échantillon avec l'image de référence correspondante.")

       

        root = st.session_state["data_root"]
        if os.path.isdir(root):
            save_config(data_root=root)
            files = list_files(root)
        else:
            st.error("Dossier introuvable")
            files = []
    col_sample, col_ref = st.columns(2)

    # ========== SAMPLE COLUMN ==========
    with col_sample:
        st.markdown("### 🔵 Echantillon")

        st.markdown("#### Téléverser les données de diffraction")


        #if st.button("Parcourir sample data..."):
        #    st.session_state["sample_path"] = pick_file()
        #sample_file = st.session_state.get("sample_path")
        sample_file = file_picker("Fichier de données de l'échantillon", "sample", files, root)

        

        entry_sample = st.number_input(
                    "Valeur d'entrée dans le fichiers de données de l'échantillon",
                    value=0,
                    min_value=0,
                    step=1,
                    help="For h5 files, the entry number corresponds to the dataset index (starting from 0). For EDF files, the entry number is always 0.",
                )

    # ========== REFERENCE COLUMN ==========
    with col_ref:
        st.markdown("### 🔴 Reference")

        # --- 1. Upload files ---
        st.markdown("#### Téléverser les fichiers")

        
        #if st.button("Parcourir reference data..."):
        #    st.session_state["ref_path"] = pick_file()
        #ref_file = st.session_state.get("ref_path")
        ref_file = file_picker("Fichier de données de référence", "ref", files, root)

        entry_ref = st.number_input(
                    "Valeur d'entrée dans le fichier de données de référence",
                    value=0,
                    min_value=0,
                    step=1,
                    help="For h5 files, the entry number corresponds to the dataset index (starting from 0). For EDF files, the entry number is always 0.",
                )

    # Filtrage des mauvaises références
    st.markdown("### 🔴 Filtrage des références")
    bad_ref_factor = None   # None = filtrage désactivé
    filter_bad_refs = st.checkbox(
        "Filtrer les mauvaises références",
        value=True,
        help="Les frames de référence nettement moins intenses que la médiane sont remplacées "
             "par la moyenne des bonnes références.")
    if filter_bad_refs:
        bad_ref_factor = st.number_input(
            "Seuil d'intensité d'une mauvaise référence (x bonne réf.)",
            value=0.80, min_value=0.01, max_value=0.99, step=0.01, format="%.2f",
            help="Une ref est mauvaise si son intensité moyenne est inférieure à ce facteur x l'intensité "
                 "d'une bonne ref (0.8 par défaut).")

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