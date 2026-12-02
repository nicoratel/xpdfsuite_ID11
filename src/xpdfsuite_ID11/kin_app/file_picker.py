"""Sélecteurs de fichiers / dossiers pour Streamlit.
 
path_input(label, key, kind="dir" | "file", exts=[".poni"], start=None)
    - champ texte éditable (valeur dans st.session_state[key])
    - 🗂️ : navigateur intégré à l'app -> parcourt le disque de la machine qui exécute Streamlit
           (serveur compris)
    - upload=True : zone « Téléverser depuis mon PC » (le fichier est copié sur le serveur,
           dans un dossier temporaire, et son chemin est mis dans le champ)
    - native=True : 📂 boîte de dialogue native (tkinter), pour une app lancée en local uniquement
"""
 
from __future__ import annotations
 
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence
 
import streamlit as st
 
_MAX_ITEMS = 200
 
_TK_SCRIPT = """
import sys, tkinter as tk
from tkinter import filedialog
kind, initial, exts = sys.argv[1], sys.argv[2], sys.argv[3]
root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
if kind == "dir":
    p = filedialog.askdirectory(initialdir=initial or None, title="Choisir un dossier")
else:
    types = [("Fichiers", " ".join("*" + e for e in exts.split(",") if e))] if exts else []
    types.append(("Tous", "*.*"))
    p = filedialog.askopenfilename(initialdir=initial or None, filetypes=types, title="Choisir un fichier")
print(p or "")
"""
 
 
def _start_dir(key: str, start: Optional[str]) -> Path:
    cur = st.session_state.get(key) or ""
    if cur:
        p = Path(cur).expanduser()
        if p.is_dir():
            return p
        if p.parent.is_dir():
            return p.parent
    if start and Path(start).expanduser().is_dir():
        return Path(start).expanduser()
    return Path.home()
 
 
# ------------------------------------------------------------------ callbacks
def _native_dialog(key: str, kind: str, exts: Sequence[str], start: Optional[str]) -> None:
    try:
        out = subprocess.run(
            [sys.executable, "-c", _TK_SCRIPT, kind, str(_start_dir(key, start)), ",".join(exts)],
            capture_output=True, text=True, timeout=600,
        )
        if out.returncode != 0:
            raise RuntimeError(out.stderr.strip().splitlines()[-1] if out.stderr.strip() else "échec tkinter")
        chosen = out.stdout.strip()
        if chosen:
            st.session_state[key] = chosen
        st.session_state.pop(f"{key}__err", None)
    except Exception as exc:  # pas d'écran, tkinter absent...
        st.session_state[f"{key}__err"] = f"Dialogue natif indisponible ({exc}) : utilise 🗂️ ou saisis le chemin."
        st.session_state[f"{key}__open"] = True
 
 
def _toggle_browser(key: str, start: Optional[str]) -> None:
    opened = not st.session_state.get(f"{key}__open", False)
    st.session_state[f"{key}__open"] = opened
    if opened:
        st.session_state[f"{key}__cwd"] = str(_start_dir(key, start))
 
 
def _cd(key: str, path: str) -> None:
    st.session_state[f"{key}__cwd"] = path
 
 
_UPLOAD_DIR: Optional[Path] = None
 
 
def _save_upload(f) -> str:
    """Écrit un fichier téléversé sur le disque du serveur et renvoie son chemin."""
    global _UPLOAD_DIR
    data = f.getvalue()
    if _UPLOAD_DIR is None:
        _UPLOAD_DIR = Path(tempfile.mkdtemp(prefix="kinetics_uploads_"))
    d = _UPLOAD_DIR / hashlib.md5(data).hexdigest()[:10]
    d.mkdir(exist_ok=True)
    out = d / Path(f.name).name
    if not out.exists():
        out.write_bytes(data)
    return str(out)
 
 
def _on_upload(key: str) -> None:
    f = st.session_state.get(f"{key}__upl")
    if f is not None:
        st.session_state[key] = _save_upload(f)
 
 
def _pick(key: str, path: str) -> None:
    st.session_state[key] = path
    st.session_state[f"{key}__open"] = False
 
 
# ------------------------------------------------------------------ widget
def path_input(label: str, key: str, kind: str = "dir", exts: Sequence[str] = (),
               start: Optional[str] = None, help: Optional[str] = None,
               upload: bool = False, native: bool = False) -> str:
    """Champ chemin + boutons de navigation. Retourne la valeur courante (str, '' si vide)."""
    exts = [e.lower() for e in exts]
    st.session_state.setdefault(key, "")
 
    st.markdown(f"**{label}**" if kind == "dir" else label)
    widths = [12, 1, 1] if native else [12, 1]
    cols = st.columns(widths)
    cols[0].text_input(label, key=key, label_visibility="collapsed", help=help)
    cols[1].button("🗂️", key=f"{key}__btn", help="Parcourir le disque du serveur",
                   on_click=_toggle_browser, args=(key, start))
    if native:
        cols[2].button("📂", key=f"{key}__nat", help="Parcourir (dialogue du système, app locale)",
                       on_click=_native_dialog, args=(key, kind, exts, start))
 
    if err := st.session_state.get(f"{key}__err"):
        st.caption(f"⚠️ {err}")
 
    if upload and kind == "file":
        with st.expander("📤 Téléverser depuis mon PC"):
            st.file_uploader(label, key=f"{key}__upl", label_visibility="collapsed",
                             type=[e.lstrip(".") for e in exts] or None,
                             on_change=_on_upload, args=(key,))
 
    if st.session_state.get(f"{key}__open"):
        _browser(key, kind, exts, start)
 
    val = str(st.session_state.get(key, "") or "").strip()
    if val:
        p = Path(val).expanduser()
        ok = p.is_dir() if kind == "dir" else p.is_file()
        if not ok:
            st.caption("❌ Chemin introuvable (sur le serveur)")
    return val
 
 
def _browser(key: str, kind: str, exts: Sequence[str], start: Optional[str]) -> None:
    cwd = Path(st.session_state.get(f"{key}__cwd") or _start_dir(key, start))
    if not cwd.is_dir():
        cwd = Path.home()
 
    with st.container(border=True):
        st.caption(f"📍 `{cwd}`")
        nav1, nav2, nav3 = st.columns(3)
        nav1.button("⬆️ Dossier parent", key=f"{key}__up", on_click=_cd, args=(key, str(cwd.parent)))
        nav2.button("🏠 Home", key=f"{key}__home", on_click=_cd, args=(key, str(Path.home())))
        if kind == "dir":
            nav3.button("✅ Choisir ce dossier", key=f"{key}__sel", type="primary",
                        on_click=_pick, args=(key, str(cwd)))
 
        try:
            entries = sorted(cwd.iterdir(), key=lambda e: e.name.lower())
        except PermissionError:
            st.error("Accès refusé.")
            return
 
        dirs = [e for e in entries if e.is_dir() and not e.name.startswith(".")]
        files = [e for e in entries if e.is_file() and not e.name.startswith(".")
                 and (not exts or e.suffix.lower() in exts)] if kind == "file" else []
 
        if len(dirs) + len(files) > _MAX_ITEMS:
            st.caption(f"Affichage limité aux {_MAX_ITEMS} premiers éléments.")
        for i, d in enumerate((dirs + files)[:_MAX_ITEMS]):
            if d.is_dir():
                st.button(f"📁 {d.name}", key=f"{key}__d{i}", on_click=_cd, args=(key, str(d)),
                          use_container_width=True)
            else:
                st.button(f"📄 {d.name}", key=f"{key}__f{i}", on_click=_pick, args=(key, str(d)),
                          use_container_width=True)
        if not dirs and not files:
            st.caption("(vide)" if kind == "dir" else f"(aucun fichier {', '.join(exts) or ''})")
 