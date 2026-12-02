"""Extraction des PDF G(r) d'une cinétique complète (lost-flow + stop-flow) et export .txt/.dat.

Organisation attendue des données (un seul dossier = une cinétique) :
    *_scan_z1*, *_scan_z2*   : manips lost-flow (1 ou 2)
    *_sf_0i*                 : manips stop-flow (i = indice de l'expérience)
    *_R_scan_z1*, *_R_scan_z2* : références

Associations :
    lost-flow z1  -> ref R_scan_z1      lost-flow z2 -> ref R_scan_z2
    stop-flow     -> ref R_scan_z2 (sinon R_scan_z1), temps calculé par rapport au scan_z2 (sinon scan_z1)

Utilisable tel quel dans un notebook :
    from kinetics_core import Params, run_kinetics, zip_results
    p = Params(poni_file="...", mask_file="...")
    results, bgscale = run_kinetics("/data/ma_cinetique", p)
    Path("pdfs.zip").write_bytes(zip_results(results, p, bgscale))
"""

from __future__ import annotations

__version__ = "v5"

import contextlib
import csv
import hashlib
import io
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from xpdfsuite_ID11 import extract_xpdf, ID11Data, XRDProcessor
from xpdfsuite_ID11.pdf_extraction import auto_bgscale
from xpdfsuite_ID11.utilities_process import (
    compute_reaction_time_stop_flow,
    convert_position_to_time,
    extract_number_of_images,
    get_ref_frame_group,
    match_frames_by_motor_positions,
    prepare_bad_reference_correction,
    print_bad_reference_report,
    ref_frame_arg,
    replace_bad_reference_frames,
)

# ----------------------------------------------------------------------------------------
# Fichiers téléversés (st.file_uploader) -> chemins sur disque
# ----------------------------------------------------------------------------------------

_UPLOAD_DIR: Optional[Path] = None


def _materialize(val):
    """Si `val` est un fichier téléversé Streamlit (UploadedFile), l'écrit dans un dossier
    temporaire et renvoie son chemin ; str/Path/None sont renvoyés tels quels.
    Le nom d'origine est conservé (utile pour les extensions : .edf, .poni...)."""
    global _UPLOAD_DIR
    if val is None or isinstance(val, (str, Path)):
        return val
    if hasattr(val, "getvalue") and hasattr(val, "name"):
        data = val.getvalue()
        if _UPLOAD_DIR is None:
            _UPLOAD_DIR = Path(tempfile.mkdtemp(prefix="kinetics_uploads_"))
        d = _UPLOAD_DIR / hashlib.md5(data).hexdigest()[:10]
        d.mkdir(exist_ok=True)
        out = d / Path(val.name).name
        if not out.exists():
            out.write_bytes(data)
        return str(out)
    return val


# ----------------------------------------------------------------------------------------
# Paramètres
# ----------------------------------------------------------------------------------------


@dataclass
class Params:
    poni_file: str
    mask_file: Optional[str] = None
    dark: Optional[str] = None
    flat: Optional[str] = None
    spline: Optional[str] = None
    polarization: float = 0.99
    pixel_binning: int = 1

    composition: str = "Au"

    # Paramètres d'extraction imposés pour toute la cinétique
    rmin: float = 0.0
    rmax: float = 50.0
    rstep: float = 0.01
    qmin: float = 0.5
    qmax: float = 20.0
    qmaxinst: float = 20.0
    rpoly: float = 0.9
    lorch: bool = True            # utilisé uniquement pour auto_bgscale (comme dans l'app actuelle)

    # Recherche automatique du bgscale (1er pic de G(r))
    r_peak: float = 2.8

    # Lost-flow : conversion position -> temps (position0 = (y0, z0) fin du mélangeur)
    position0: tuple = (-8.42, -21.29)
    z_motor: str = "difftz"
    y_motor: str = "samty"

    # Appariement sample/ref
    position_tol: float = 0.05
    bad_ref_factor: Optional[float] = 0.8

    def __post_init__(self):
        for name in ("poni_file", "mask_file", "dark", "flat", "spline"):
            setattr(self, name, _materialize(getattr(self, name)))


# ----------------------------------------------------------------------------------------
# Découverte des fichiers
# ----------------------------------------------------------------------------------------

_RE_REF = re.compile(r"_R_scan_z(\d+)", re.I)
_RE_SF = re.compile(r"_sf_?(\d+)", re.I)
_RE_LOST = re.compile(r"_scan_z(\d+)", re.I)
_EXTS = {".h5", ".hdf5", ".nxs"}


@dataclass
class KineticsFiles:
    lost: list = field(default_factory=list)   # [(z, Path)] triés
    stop: list = field(default_factory=list)   # [(i, Path)] triés par indice
    refs: dict = field(default_factory=dict)   # {z: Path}
    warnings: list = field(default_factory=list)


def discover_files(folder) -> KineticsFiles:
    """Classe les fichiers HDF5 d'un dossier (recherche récursive, pour couvrir aussi
    l'organisation ESRF un-dossier-par-scan). L'ordre des tests évite qu'un '*_R_scan_z1*'
    soit pris pour un lost-flow."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Dossier introuvable : {folder}")

    out = KineticsFiles()
    for f in sorted(folder.rglob("*")):
        if f.suffix.lower() not in _EXTS or not f.is_file():
            continue
        name = f.stem
        if m := _RE_REF.search(name):
            z = int(m.group(1))
            if z in out.refs:
                out.warnings.append(f"Plusieurs références R_scan_z{z} : {out.refs[z].name} conservée, {f.name} ignorée.")
            else:
                out.refs[z] = f
        elif m := _RE_SF.search(name):
            out.stop.append((int(m.group(1)), f))
        elif m := _RE_LOST.search(name):
            out.lost.append((int(m.group(1)), f))

    out.lost.sort(key=lambda t: (t[0], t[1].name))
    out.stop.sort(key=lambda t: (t[0], t[1].name))

    if not out.lost and not out.stop:
        out.warnings.append("Aucun fichier lost-flow / stop-flow reconnu dans ce dossier.")
    if not out.refs:
        out.warnings.append("Aucune référence (*_R_scan_z1* / *_R_scan_z2*) trouvée : extraction sans soustraction de ref.")
    return out


@dataclass
class Job:
    kind: str                      # 'lost_flow' | 'stop_flow'
    sample_file: Path
    ref_file: Optional[Path]
    scan_file: Optional[Path] = None   # stop-flow : scan_z2 (ou z1) servant de référence de temps
    z: Optional[int] = None


def _pick_ref(refs: dict, preferred: tuple, warnings: list, who: str) -> Optional[Path]:
    for z in preferred:
        if z in refs:
            return refs[z]
    if refs:
        z, f = next(iter(sorted(refs.items())))
        warnings.append(f"{who} : pas de ref R_scan_z{preferred[0]}, utilisation de {f.name}.")
        return f
    return None


def build_jobs(files: KineticsFiles) -> list[Job]:
    """Un Job par fichier : lost-flow d'abord (z1 puis z2), puis stop-flow dans l'ordre des indices."""
    jobs: list[Job] = []
    for z, f in files.lost:
        ref = _pick_ref(files.refs, (z,), files.warnings, f.name)
        jobs.append(Job("lost_flow", f, ref, None, z))

    scan_candidates = {z: f for z, f in files.lost}
    scan_for_time = scan_candidates.get(2) or scan_candidates.get(1)
    if files.stop and scan_for_time is None:
        files.warnings.append("Stop-flow présent mais aucun scan_z1/scan_z2 trouvé : temps de réaction impossible.")
    for _, f in files.stop:
        ref = _pick_ref(files.refs, (2, 1), files.warnings, f.name)
        jobs.append(Job("stop_flow", f, ref, scan_for_time, None))
    return jobs


# ----------------------------------------------------------------------------------------
# Outils internes
# ----------------------------------------------------------------------------------------


@contextlib.contextmanager
def _step(name: str):
    """Ajoute le nom de l'étape au message d'erreur (la trace d'origine reste chaînée)."""
    try:
        yield
    except Exception as exc:
        raise RuntimeError(f"[étape « {name} »] {type(exc).__name__}: {exc}") from exc


def _check_paths(p: "Params", job: "Job") -> None:
    """Vérifie que chaque chemin est un str/Path existant (et pas, par ex., un UploadedFile)."""
    items = [("poni_file", p.poni_file), ("mask_file", p.mask_file), ("dark", p.dark),
             ("flat", p.flat), ("spline", p.spline), ("fichier échantillon", job.sample_file),
             ("fichier référence", job.ref_file), ("fichier origine des temps", job.scan_file)]
    for name, val in items:
        if val is None:
            continue
        if not isinstance(val, (str, Path)):
            raise TypeError(f"{name} est de type {type(val).__name__} ({val!r}) : un chemin texte est attendu.")
        if not Path(val).expanduser().exists():
            raise FileNotFoundError(f"{name} introuvable : {val}")


def _first_entry(file) -> str:
    d = ID11Data(str(file))
    try:
        return d.entries[0]
    finally:
        d.close()


def _make_processor(file, frame, p: Params, entry, *, light: bool = False):
    kw = dict(frame=frame, poni_file=p.poni_file, mask=p.mask_file,
              polarization_factor=p.polarization, entry=entry)
    if not light:
        kw.update(dark=p.dark, flat=p.flat, spline=p.spline, binning=p.pixel_binning)
    return XRDProcessor(str(file), **kw)


def _close(*procs):
    for pr in procs:
        try:
            if pr is not None:
                pr.close()
        except Exception:
            pass


def _prepare_refs(job: Job, p: Params, entry_sample, entry_ref):
    """Appariement des frames sample/ref par position moteur + détection des mauvaises refs."""
    if job.ref_file is None:
        return {}, None, []
    matches, unmatched = match_frames_by_motor_positions(
        str(job.sample_file), str(job.ref_file), tol=p.position_tol,
        entry_sample=entry_sample, entry_ref=entry_ref)
    ref_map = {m["sample_frame"]: m["ref_frame"] for m in matches}
    correction = None
    if p.bad_ref_factor:
        correction = prepare_bad_reference_correction(
            str(job.ref_file), entry_ref=entry_ref, mask_file=p.mask_file, factor=p.bad_ref_factor)
        if correction is not None:
            print_bad_reference_report(correction, ref_map)
    return ref_map, correction, [u["sample_frame"] for u in unmatched]


def _ref_processor(ref_file, frame, ref_map, correction, p: Params, entry_ref):
    group_ref = get_ref_frame_group([frame], ref_map, correction)
    rp = _make_processor(ref_file, ref_frame_arg(group_ref), p, entry_ref)
    replace_bad_reference_frames(rp, group_ref, correction)
    return rp


def _lost_flow_time(proc, frame: int, p: Params) -> float:
    """Temps de réaction d'une frame lost-flow, à partir des positions moteur."""
    scanned = proc.scanned_motors

    def val(motor):
        if motor in scanned:
            return float(np.asarray(scanned[motor])[frame])
        return float(proc.positions["positioners"][motor])

    pos = np.array([val(p.z_motor), val(p.y_motor)])  # [z, y], cf. convert_position_to_time
    with contextlib.redirect_stdout(io.StringIO()):   # la fonction est très bavarde
        return float(convert_position_to_time(pos, position0=list(p.position0)))


def _stop_flow_times(job: Job, p: Params, entry) -> Optional[list]:
    if job.scan_file is None:
        return None
    sf = _make_processor(job.sample_file, 0, p, entry, light=True)
    sc = _make_processor(job.scan_file, 0, p, _first_entry(job.scan_file), light=True)
    try:
        return list(compute_reaction_time_stop_flow(sf, sc))
    finally:
        _close(sf, sc)


# ----------------------------------------------------------------------------------------
# bgscale
# ----------------------------------------------------------------------------------------


def compute_bgscale(job: Job, p: Params):
    """bgscale optimal sur la DERNIÈRE frame du fichier `job` (référence appariée par position).

    Retourne (bgscale, hauteur_pic, r_pic).
    """
    if job.ref_file is None:
        raise ValueError("Une référence est nécessaire pour calculer le bgscale.")
    _check_paths(p, job)
    with _step("lecture des entries / nombre de frames"):
        entry = _first_entry(job.sample_file)
        entry_ref = _first_entry(job.ref_file)
        last = extract_number_of_images(str(job.sample_file), entry, p.poni_file) - 1
    with _step("appariement des références / mauvaises refs"):
        ref_map, correction, _ = _prepare_refs(job, p, entry, entry_ref)
    sp = rp = None
    try:
        with _step(f"XRDProcessor échantillon ({job.sample_file.name}, frame {last})"):
            sp = _make_processor(job.sample_file, last, p, entry)
        with _step(f"XRDProcessor référence ({job.ref_file.name})"):
            rp = _ref_processor(job.ref_file, last, ref_map, correction, p, entry_ref)
        with _step("intégration azimutale"):
            q, I = sp.integrate()
            qref, Iref = rp.integrate()
            Iref = np.interp(q, qref, Iref)
        with _step("auto_bgscale"):
            return auto_bgscale(q, I, Iref, p.composition, qmin=p.qmin, qmax=p.qmax,
                                qmaxinst=p.qmaxinst, rpoly=p.rpoly, Lorch=p.lorch, r_peak=p.r_peak)
    finally:
        _close(sp, rp)


def bgscale_job(jobs: list[Job]) -> Job:
    """Job servant au calcul du bgscale : dernier stop-flow, à défaut dernier lost-flow."""
    stops = [j for j in jobs if j.kind == "stop_flow"]
    if stops:
        return stops[-1]
    if jobs:
        return jobs[-1]
    raise ValueError("Aucun fichier à traiter.")


# ----------------------------------------------------------------------------------------
# Extraction
# ----------------------------------------------------------------------------------------


@dataclass
class PDFResult:
    source: Path
    kind: str
    frame: int
    time: Optional[float]
    r: np.ndarray
    G: np.ndarray


ProgressCB = Callable[[int, int, str], None]


def process_job(job: Job, p: Params, bgscale: float, progress: Optional[ProgressCB] = None) -> list[PDFResult]:
    """Extrait G(r) pour chaque frame du fichier (1 courbe par frame)."""
    _check_paths(p, job)
    name = job.sample_file.name
    with _step(f"{name} : lecture des entries / nombre de frames"):
        entry = _first_entry(job.sample_file)
        entry_ref = _first_entry(job.ref_file) if job.ref_file is not None else None
        nb = extract_number_of_images(str(job.sample_file), entry, p.poni_file)
    with _step(f"{name} : appariement des références / mauvaises refs"):
        ref_map, correction, _ = _prepare_refs(job, p, entry, entry_ref)
    with _step(f"{name} : temps de réaction"):
        times = _stop_flow_times(job, p, entry) if job.kind == "stop_flow" else None

    results = []
    for frame in range(nb):
        sp = rp = None
        try:
            with _step(f"{name} frame {frame} : XRDProcessor échantillon/référence"):
                sp = _make_processor(job.sample_file, frame, p, entry)
                rp = (_ref_processor(job.ref_file, frame, ref_map, correction, p, entry_ref)
                      if job.ref_file is not None else None)
            with _step(f"{name} frame {frame} : calcul du temps"):
                if job.kind == "stop_flow":
                    t = float(times[frame]) if times is not None else None
                else:
                    t = _lost_flow_time(sp, frame, p)

            with _step(f"{name} frame {frame} : extract_xpdf"):
                r, G = extract_xpdf(
                    sp, ref_processor=rp, composition=p.composition,
                    rmin=p.rmin, rmax=p.rmax, rstep=p.rstep,
                    interactive=False, plot=False,
                    bgscale=bgscale, qmin=p.qmin, qmax=p.qmax,
                    qmaxinst=p.qmaxinst, rpoly=p.rpoly)
        finally:
            _close(sp, rp)

        results.append(PDFResult(job.sample_file, job.kind, frame, t, np.asarray(r), np.asarray(G)))
        if progress:
            progress(frame + 1, nb, job.sample_file.name)
    return results


def run_kinetics(folder, p: Params, bgscale: Optional[float] = None,
                 progress: Optional[ProgressCB] = None):
    """Pipeline complet (pratique en notebook). Retourne (results triés par temps, bgscale)."""
    files = discover_files(folder)
    jobs = build_jobs(files)
    for w in files.warnings:
        print("[warning]", w)
    if bgscale is None:
        bgscale, h, r_found = compute_bgscale(bgscale_job(jobs), p)
        print(f"bgscale = {bgscale:.4f} (pic G(r) = {h:.3f} à r = {r_found:.2f} Å)")
    results = []
    for job in jobs:
        results += process_job(job, p, bgscale, progress)
    return sort_results(results), bgscale


def sort_results(results: list[PDFResult]) -> list[PDFResult]:
    return sorted(results, key=lambda x: (x.time is None, x.time if x.time is not None else 0.0))


# ----------------------------------------------------------------------------------------
# Export .dat / .txt
# ----------------------------------------------------------------------------------------


def _safe(s) -> str:
    return re.sub(r"[^\w.\-+]+", "_", str(s)).strip("_")


def result_filename(res: PDFResult, ext: str = "dat") -> str:
    t = f"t{res.time:.2f}s" if res.time is not None else "tNA"
    return f"{_safe(res.source.stem)}_f{res.frame:03d}_{t}.{ext}"



def format_dat(res: PDFResult, p: Params, bgscale: float) -> str:
    """Écrit un fichier G(r) au format standard xpdfsuite .gr."""

    buf = io.StringIO()

    # Configuration xpdfsuite
    buf.write("[DEFAULT]\n\n")
    buf.write("version = xpdfsuite 1.0\n\n")

    buf.write("#input and output specifications\n")
    buf.write("dataformat = q_A\n")
    buf.write("outputtype = gr\n\n")

    buf.write("#PDF calculation setup\n")
    buf.write("mode = xrays\n")
    buf.write(f"composition = {p.composition}\n")
    buf.write(f"bgscale = {bgscale:.5f}\n")
    buf.write(f"rpoly = {p.rpoly:.2f}\n")
    buf.write(f"qmaxinst = {p.qmaxinst:.2f}\n")
    buf.write(f"qmin = {p.qmin:.2f}\n")
    buf.write(f"qmax = {p.qmax:.2f}\n")
    buf.write(f"rmin = {p.rmin:.2f}\n")
    buf.write(f"rmax = {p.rmax:.2f}\n")
    buf.write(f"rstep = {p.rstep:.2f}\n\n")

    # Fin du header et début des données
    buf.write("# End of config --------------------------------------------------------------\n")
    buf.write("#### start data\n\n")
    buf.write("#S 1\n")
    buf.write("#L r(Å)  G(r)(Å^{-2})\n")

    np.savetxt(
        buf,
        np.column_stack([res.r, res.G]),
        fmt=["%.6f", "%.8f"],
    )

    return buf.getvalue()



def build_export(results: list[PDFResult], p: Params, bgscale: float, ext: str = "dat") -> dict[str, str]:
    files = {result_filename(r, ext): format_dat(r, p, bgscale) for r in results}
    idx = io.StringIO()
    w = csv.writer(idx)
    w.writerow(["file", "source", "type", "frame", "time_s"])
    for r in results:
        w.writerow([result_filename(r, ext), r.source.name, r.kind, r.frame,
                    "" if r.time is None else f"{r.time:.4f}"])
    files["index.csv"] = idx.getvalue()
    return files


def zip_results(results, p: Params, bgscale: float, ext: str = "dat") -> bytes:
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in build_export(results, p, bgscale, ext).items():
            zf.writestr(name, content)
    return mem.getvalue()