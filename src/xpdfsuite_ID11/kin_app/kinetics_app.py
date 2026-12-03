"""App Streamlit : extraction des PDF d'une cinétique complète (lost-flow + stop-flow).

Lancement :  streamlit run kinetics_app.py
"""

from __future__ import annotations

import traceback
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import kinetics_core as _kc
from file_picker import path_input
from ref_filter import get_ref_correction, render_report
from kinetics_core import (
    Params,
    bgscale_job,
    build_export,
    build_jobs,
    compute_bgscale,
    discover_files,
    process_job,
    sort_results,
    zip_results,
)

st.set_page_config(page_title="Cinétique complète → PDF", layout="wide")
st.title("🧪 Extraction PDF d'une cinétique complète")
st.caption(f"Version : app v5 · core {getattr(_kc, '__version__', 'ANCIENNE VERSION')} "
           f"· chargé depuis `{_kc.__file__}`")
if getattr(_kc, "__version__", None) != "v5":
    st.error("kinetics_core.py est une ancienne version : remplace le fichier indiqué ci-dessus "
             "puis redémarre Streamlit (Ctrl+C puis relance).")

# ------------------------------------------------------------------ 1. Dossier
st.header("1. Données")
folder = path_input("Dossier de la cinétique", key="kin_folder", kind="dir")

c1, c2, c3 = st.columns(3)
with c1:
    poni_file = path_input("Fichier PONI", key="kin_poni", kind="file",
                           exts=[".poni"], start=folder or None)
    mask_file = path_input("Masque (optionnel)", key="kin_mask", kind="file",
                           exts=[".edf", ".tif", ".tiff", ".npy", ".h5", ".cbf"], start=folder or None)
with c2:
    dark = path_input("Dark (optionnel)", key="kin_dark", kind="file", start=folder or None)
    flat = path_input("Flat (optionnel)", key="kin_flat", kind="file", start=folder or None)
with c3:
    spline = path_input("Spline (optionnel)", key="kin_spline", kind="file",
                        exts=[".spline"], start=folder or None)
    polarization = st.number_input("Polarisation", value=0.99, step=0.01)
    pixel_binning = st.number_input("Pixel binning", value=1, min_value=1, step=1)

composition = st.text_input("Composition chimique", value="Au", key="kin_composition")

with st.expander("Paramètres d'extraction (valeurs imposées pour toute la cinétique)"):
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        rmin = st.number_input("rmin (Å)", value=0.0, step=0.1)
        rmax = st.number_input("rmax (Å)", value=50.0, step=0.1)
        rstep = st.number_input("rstep (Å)", value=0.01, step=0.001, format="%.3f")
    with e2:
        qmin = st.number_input("qmin (Å⁻¹)", value=0.5, step=0.01)
        qmax = st.number_input("qmax (Å⁻¹)", value=20.0, step=0.01)
    with e3:
        qmaxinst = st.number_input("qmaxinst (Å⁻¹)", value=20.0, step=0.01)
        rpoly = st.number_input("rpoly", value=0.9, step=0.01)
        lorch = st.checkbox("Lorch (auto-bgscale)", value=True)
    with e4:
        r_peak = st.number_input("r du 1er pic (Å) pour auto-bgscale", value=2.8, step=0.1)
        position_tol = st.number_input("Tolérance position sample/ref (mm)", value=0.05, step=0.01)
        bad_ref_factor = st.number_input("Seuil mauvaise réf. (facteur)", value=0.8, step=0.05)
with st.expander("Lost-flow : conversion position → temps"):
    l1, l2, l3, l4 = st.columns(4)
    y0 = l1.number_input("position0 y0 (mm)", value=-8.42, step=0.01)
    z0 = l2.number_input("position0 z0 (mm)", value=-21.29, step=0.01)
    z_motor = l3.text_input("Moteur z", value="difftz")
    y_motor = l4.text_input("Moteur y", value="samty")


def make_params() -> Params:
    return Params(
        poni_file=poni_file, mask_file=mask_file or None, dark=dark or None, flat=flat or None,
        spline=spline or None, polarization=polarization, pixel_binning=int(pixel_binning),
        composition=composition, rmin=rmin, rmax=rmax, rstep=rstep, qmin=qmin, qmax=qmax,
        qmaxinst=qmaxinst, rpoly=rpoly, lorch=lorch, r_peak=r_peak,
        position0=(y0, z0), z_motor=z_motor, y_motor=y_motor,
        position_tol=position_tol, bad_ref_factor=bad_ref_factor or None,
    )


# ------------------------------------------------------------------ 2. Scan du dossier
if st.button("📂 Scanner le dossier"):
    try:
        files = discover_files(folder)
        st.session_state["kin_jobs"] = build_jobs(files)
        st.session_state["kin_warnings"] = files.warnings
        st.session_state["kin_ref_files"] = files.refs  # Sauvegarder tous les fichiers de référence
        st.session_state.pop("kin_results", None)
    except Exception as exc:
        st.error(str(exc))

jobs = st.session_state.get("kin_jobs")
if jobs:
    for w in st.session_state.get("kin_warnings", []):
        st.warning(w)
    st.dataframe(
        [{
            "type": j.kind,
            "échantillon": j.sample_file.name,
            "référence": j.ref_file.name if j.ref_file else "—",
            "origine des temps (fin du scan_z, stop-flow)": j.scan_file.name if j.scan_file else "—",
        } for j in jobs],
        use_container_width=True, hide_index=True,
    )

    # Affichage du rapport de correction des références (trier tous les fichiers de référence)
    ref_files = st.session_state.get("kin_ref_files", {})
    if ref_files:
        st.header("1b. Références")
        for z, ref_file in sorted(ref_files.items()):
            st.subheader(f"Référence R_scan_z{z}")
            ref_correction = get_ref_correction(str(ref_file), mask_file, bad_ref_factor)
            render_report(ref_correction)

    # -------------------------------------------------------------- 3. bgscale
    st.header("2. bgscale")
    last = bgscale_job(jobs)
    st.caption(f"Calculé sur la dernière frame de : `{last.sample_file.name}`")

    if st.button("🔄 Calculer le bgscale optimal"):
        if not poni_file:
            st.error("Fichier PONI requis.")
        else:
            with st.spinner("Calcul du bgscale optimal..."):
                try:
                    bg, h, r_found = compute_bgscale(last, make_params())
                    st.session_state["kin_bgscale"] = float(bg)
                    st.success(f"bgscale = {bg:.4f} (pic G(r) = {h:.3f} à r = {r_found:.2f} Å)")
                except Exception as exc:
                    st.error(f"Échec : {exc}")
                    st.code(traceback.format_exc(), language="text")  # trace complète
                    traceback.print_exc()

    st.session_state.setdefault("kin_bgscale", 1.0)
    bgscale = st.number_input("bgscale utilisé pour toute la cinétique", step=0.01, key="kin_bgscale",
                              help="Modifiable à la main si besoin.")

    # ---------------------------------------------------------- 4. Extraction
    st.header("3. Extraction")
    if st.button("▶️ Extraire toute la cinétique", type="primary"):
        if not poni_file:
            st.error("Fichier PONI requis.")
        else:
            p = make_params()
            results = []
            bar = st.progress(0.0, text="Démarrage...")
            try:
                for k, job in enumerate(jobs):
                    def cb(done, total, name, k=k):
                        bar.progress((k + done / total) / len(jobs),
                                     text=f"{name} : frame {done}/{total} (fichier {k + 1}/{len(jobs)})")
                    results += process_job(job, p, bgscale, cb)
                bar.empty()
                st.session_state["kin_results"] = sort_results(results)
                st.session_state["kin_export_params"] = (p, bgscale)
                st.success(f"{len(results)} PDF extraites.")
            except Exception as exc:
                bar.empty()
                st.exception(exc)
                traceback.print_exc()

# ------------------------------------------------------------------ 5. Résultats / export
results = st.session_state.get("kin_results")
if results:
    p, bg_used = st.session_state["kin_export_params"]

    st.header("4. Résultats")
    o1, o2 = st.columns(2)
    normalize = o1.checkbox("Normaliser G/Gmax (affichage)", value=True)
    offset = o2.number_input("Décalage vertical entre courbes", value=0.02, step=0.01)

    n = len(results)
    palette = px.colors.sample_colorscale("Bluered", [i / max(n - 1, 1) for i in range(n)])
    fig = go.Figure()
    for i, r in enumerate(results):
        y = r.G / r.G.max() if normalize else r.G
        label = f"t={r.time:.2f}s" if r.time is not None else "t=NA"
        fig.add_trace(go.Scatter(x=r.r, y=y + i * offset, mode="lines", name=f"{label} ({r.source.stem} f{r.frame})",
                                 line=dict(color=palette[i], width=2)))
    fig.update_layout(xaxis_title="r (Å)", yaxis_title="G(r)", height=650)
    st.plotly_chart(fig, use_container_width=True)

    st.header("5. Export")
    ext = st.selectbox("Extension", ["gr","dat"], key="kin_ext")
    files = build_export(results, p, bg_used, ext)
    st.caption(f"{len(files) - 1} fichiers + index.csv — ex. : `{next(iter(files))}`")

    first_folder = Path(st.session_state.get("kin_folder") or ".")
    st.download_button(
        "⬇️ Télécharger le ZIP",
        data=zip_results(results, p, bg_used, ext),
        file_name=f"PDFs_{first_folder.name}.zip",
        mime="application/zip",
    )

    out_dir = st.text_input("…ou écrire directement dans un dossier", value=str(first_folder / "pdf_export"))
    if st.button("💾 Écrire les fichiers"):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (out / name).write_text(content, encoding="utf-8")
        st.success(f"{len(files)} fichiers écrits dans {out}")