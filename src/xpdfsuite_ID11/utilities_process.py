from matplotlib import pyplot as plt
from xpdfsuite_ID11 import extract_xpdf,XRDProcessor,ID11Data
import os
import numpy as np
import fabio
from scipy.spatial import cKDTree
from xpdfsuite_ID11.peakfit import fit_peak_pseudovoigt
from pathlib import Path
import hashlib

def extract_number_of_images(file,entry,poni_file):
    
    eiger = XRDProcessor(file, entry=entry, poni_file=poni_file)
    
    return eiger.nb_frames


def _resolve_entry_name(data, entry):
    """
    Convertit un identifiant d'entry (None, int ou str) vers la clé d'entry réelle
    utilisée par `ID11Data.entries`, selon la même convention que `XRDProcessor`
    (un entier `i` correspond à l'entry `'{i+1}.1'`).

    Renvoie None si `entry` est None (pas de restriction d'entry).
    """
    if entry is None:
        return None
    if isinstance(entry, (int, np.integer)):
        entry_name = f'{int(entry) + 1}.1'
    else:
        entry_name = entry
    if entry_name not in data.entries:
        raise ValueError(f"Entrée '{entry_name}' inconnue. Entrées disponibles : {data.entries}")
    return entry_name


def _get_motor_position_table(data, motor_names):
    """
    Construit, pour chaque frame de chaque entry d'un objet ID11Data, le vecteur de
    position des moteurs demandés (moteur scanné -> une valeur par frame, moteur fixe
    -> valeur de positionneur répétée sur toutes les frames de l'entry).

    Parameters
    ----------
    data : ID11Data
        Objet déjà ouvert sur le fichier HDF5 à analyser.
    motor_names : sequence of str
        Noms des moteurs à récupérer (ex: 'difftz', 'samty', 'samtz').

    Returns
    -------
    positions : ndarray, shape (N, len(motor_names))
        Position des moteurs pour chaque frame (toutes entries concaténées).
    frame_info : list of tuple (entry, frame_index_in_entry, global_index)
        Permet de retrouver, pour chaque ligne de `positions`, l'entry et l'indice
        de frame d'origine.
    """
    rows = []
    frame_info = []
    global_idx = 0
    for entry in data.entries:
        nb = data.nb_frames[entry]
        meas = data.positions[entry]['measurement']
        pos = data.positions[entry]['positioners']
        cols = []
        for name in motor_names:
            if name in meas:
                values = np.asarray(meas[name], dtype=float)
                if values.shape[0] != nb:
                    raise ValueError(
                        f"Le moteur '{name}' de l'entry {entry} a {values.shape[0]} points, "
                        f"alors que {nb} frames sont attendues.")
            elif name in pos:
                values = np.full(nb, float(pos[name]))
            else:
                raise KeyError(f"Moteur '{name}' introuvable (measurement/positioners) dans l'entry {entry}.")
            cols.append(values)
        rows.append(np.column_stack(cols))
        for i in range(nb):
            frame_info.append((entry, i, global_idx))
            global_idx += 1
    positions = np.vstack(rows)
    return positions, frame_info


def match_frames_by_motor_positions(file, ref_file, motor_names=('difftz', 'samty'), tol=0.05,
                                     entry_sample=0, entry_ref=0):
    """
    Apparie les frames du fichier échantillon `file` avec celles du fichier de référence
    `ref_file` en comparant les positions des moteurs `motor_names` lues dans les
    métadonnées HDF5 (measurement si le moteur est scanné, positioners s'il est fixe).

    Deux frames sont considérées comme correspondantes si l'écart sur CHAQUE moteur est
    inférieur ou égal à `tol`.

    Parameters
    ----------
    file : str
        Chemin du fichier HDF5 échantillon.
    ref_file : str
        Chemin du fichier HDF5 de référence.
    motor_names : sequence of str
        Noms des moteurs à comparer (défaut : difftz, samty, samtz).
    tol : float
        Tolérance (mm) sur chaque moteur pour considérer deux positions comme identiques
        (défaut 0.05 mm = 50 µm).
    entry_sample : str, optional
        Limiter la recherche à une seule entry du fichier échantillon. Par défaut, toutes
        les entries du fichier sont utilisées. Accepte aussi un entier (index 0-based,
        converti en entry '{i+1}.1', comme pour `XRDProcessor`).
    entry_ref : str, optional
        Limiter la recherche à une seule entry du fichier de référence (idem `entry_sample`).

    Returns
    -------
    matches : list of dict
        Une entrée par frame de `file` ayant trouvé une correspondance dans `ref_file`,
        avec les clés : 'sample_entry', 'sample_frame', 'sample_global_index',
        'ref_entry', 'ref_frame', 'ref_global_index', 'distance' (écart euclidien, mm).
    unmatched : list of dict
        Frames de `file` n'ayant trouvé aucune correspondance dans `ref_file` à la
        tolérance donnée (clés : 'sample_entry', 'sample_frame', 'sample_global_index').
    """
    sample_data = ID11Data(file)
    ref_data = ID11Data(ref_file)
    try:
        entry_sample_name = _resolve_entry_name(sample_data, entry_sample)
        entry_ref_name = _resolve_entry_name(ref_data, entry_ref)
        if entry_sample_name is not None:
            sample_data.entries = [entry_sample_name]
        if entry_ref_name is not None:
            ref_data.entries = [entry_ref_name]
        sample_positions, sample_info = _get_motor_position_table(sample_data, motor_names)
        ref_positions, ref_info = _get_motor_position_table(ref_data, motor_names)
    finally:
        sample_data.close()
        ref_data.close()

    tree = cKDTree(ref_positions)
    # borne large (sphère englobant le pavé de tolérance par axe), puis vérification stricte par axe
    max_dist = tol * np.sqrt(len(motor_names))
    distances, indices = tree.query(sample_positions, distance_upper_bound=max_dist)

    matches = []
    unmatched = []
    for (sample_entry, sample_frame, sample_global), dist, ref_idx in zip(sample_info, distances, indices):
        if np.isfinite(dist) and ref_idx < len(ref_info):
            ref_entry, ref_frame, ref_global = ref_info[ref_idx]
            delta = np.abs(sample_positions[sample_global] - ref_positions[ref_global])
            if np.all(delta <= tol):
                matches.append({
                    'sample_entry': sample_entry,
                    'sample_frame': sample_frame,
                    'sample_global_index': sample_global,
                    'ref_entry': ref_entry,
                    'ref_frame': ref_frame,
                    'ref_global_index': ref_global,
                    'distance': float(dist),
                })
                continue
        unmatched.append({
            'sample_entry': sample_entry,
            'sample_frame': sample_frame,
            'sample_global_index': sample_global,
        })

    return matches, unmatched





def _frame_mean_intensities(dataset, mask=None):
    """Intensité moyenne (pixels non masqués) de chaque frame d'un dataset (N, H, W)."""
    valid = ~mask if mask is not None else None
    out = np.empty(dataset.shape[0], dtype=float)
    for i in range(dataset.shape[0]):
        img = np.asarray(dataset[i], dtype=np.float64)
        out[i] = img[valid].mean() if valid is not None else img.mean()
    return out


def detect_bad_references(intensities, factor=0.8):
    """
    Classe les frames de référence en bonnes / mauvaises (mauvaise ref = intensité plus faible).

    Le niveau "bonne ref" est la médiane des intensités (robuste tant que les mauvaises refs
    sont minoritaires), recalculée une seconde fois après exclusion des mauvaises refs
    détectées. Une ref est mauvaise si son intensité < factor * niveau_bonne_ref.

    Returns
    -------
    bad : ndarray of bool, True pour les mauvaises refs
    ref_level : float, intensité moyenne d'une bonne ref
    """
    intensities = np.asarray(intensities, dtype=float)
    level = np.median(intensities)
    bad = intensities < factor * level
    if bad.any() and (~bad).any():
        level = np.median(intensities[~bad])
        bad = intensities < factor * level
    ref_level = float(intensities[~bad].mean())
    return bad, ref_level


def prepare_bad_reference_correction(ref_file, entry_ref=None, mask_file=None, factor=0.8):
    """
    Détecte les mauvaises références (bulle d'air) de `ref_file` et calcule l'image moyenne
    des bonnes références, qui servira à les remplacer.

    Returns
    -------
    None si l'entry est 'mean' (non géré), sinon un dict :
        'bad'           : set des indices (dans l'entry) de frames de ref mauvaises
        'good_mean_img' : image moyenne des bonnes refs (None tant que get_good_mean_img n'a pas été appelée)
        'intensities'   : intensité moyenne de chaque frame de ref
        'ref_level'     : intensité moyenne d'une bonne ref
        'factor'        : seuil utilisé
    """
    if isinstance(entry_ref, str) and entry_ref == 'mean':
        print("Warning: détection des mauvaises refs non gérée pour entry_ref='mean' (ignorée).")
        return None

    mask = fabio.open(mask_file).data.astype(bool) if mask_file is not None else None
    ref_data = ID11Data(ref_file)
    try:
        entry_name = _resolve_entry_name(ref_data, entry_ref) or ref_data.entries[0]
        dataset = ref_data.data[entry_name]
        intensities = _frame_mean_intensities(dataset, mask)
        bad, ref_level = detect_bad_references(intensities, factor)

    finally:
        ref_data.close()

    return {'bad': set(np.flatnonzero(bad).tolist()),
            'good_mean_img': None,   # calculée à la demande par get_good_mean_img
            'intensities': intensities,
            'ref_level': ref_level,
            'factor': factor,
            'entry': entry_name}





def get_ref_frame_group(frame_group, ref_frame_map, correction):
    """
    Indices de frames de ref associés à un groupe de frames sample.

    Une ref absente (frame sample sans correspondance par position) vaut None si la
    correction des refs est active (elle sera remplacée par la moyenne des bonnes refs) ;
    sinon on garde le comportement historique (même indice de frame que le sample).
    """
    if correction is None:
        return [ref_frame_map.get(f, f) for f in frame_group]
    return [ref_frame_map.get(f) for f in frame_group]


def ref_frame_arg(frame_group_ref):
    """Argument `frame=` de XRDProcessor pour la ref (les None sont ignorés ; [0] par défaut :
    l'image sera de toute façon remplacée par replace_bad_reference_frames)."""
    valid = [f for f in frame_group_ref if f is not None] or [0]
    return valid[0] if len(valid) == 1 else valid





def _array_signature(array):
    """Signature stable d'un tableau pour identifier les paramètres de traitement."""
    if array is None:
        return None

    array = np.ascontiguousarray(array)
    digest = hashlib.blake2b(array.view(np.uint8), digest_size=8).hexdigest()
    return array.shape, str(array.dtype), digest


def _processor_signature(processor):
    """
    Identifie les paramètres qui influencent l'image produite par XRDProcessor.
    Permet de ne pas réutiliser une moyenne calculée avec un autre binning
    ou d'autres corrections.
    """
    full = processor._full

    return (
        processor.filename,
        processor.entry_str,
        processor.poni_file,
        processor.binning,
        processor.normalize,
        processor.integrated,
        processor.dose_ref,
        processor.polarization_factor,
        getattr(processor, "spline", None),
        _array_signature(full.get("mask")),
        _array_signature(full.get("dark")),
        _array_signature(full.get("flat")),
    )


def _make_reference_processor_like(processor, frame):
    """
    Reconstruit un XRDProcessor avec exactement les paramètres de traitement
    du processeur de référence courant, mais pour une ou plusieurs autres frames.
    """
    return XRDProcessor(
        processor.filename,
        entry=processor.entry_str,
        frame=frame,
        poni_file=processor.poni_file,
        mask=processor._full["mask"],
        dark=processor._full["dark"],
        flat=processor._full["flat"],
        spline=getattr(processor, "spline", None),
        polarization_factor=processor.polarization_factor,
        normalize=processor.normalize,
        integrated=processor.integrated,
        dose_ref=processor.dose_ref,
        binning=processor.binning,
    )


def get_good_mean_img(correction, ref_processor):
    """
    Calcule la moyenne des bonnes références avec les mêmes traitements
    que le XRDProcessor courant : normalisation, pixels invalides et binning.

    Le résultat est mis en cache dans correction, avec une clé dépendant
    des paramètres de traitement.
    """
    good_idx = [
        i for i in range(ref_processor.nb_frames_entry)
        if i not in correction["bad"]
    ]

    if not good_idx:
        raise ValueError(
            "Toutes les images de référence sont considérées comme mauvaises."
        )

    signature = _processor_signature(ref_processor)

    cache = correction.setdefault("processed_good_mean_cache", {})

    if signature not in cache:
        mean_processor = _make_reference_processor_like(
            ref_processor, good_idx
        )

        try:
            good_mean_img = mean_processor.img.copy()
            good_mean_mask = mean_processor.mask.copy()
        finally:
            mean_processor.close()

        cache[signature] = (good_mean_img, good_mean_mask)

    return cache[signature]


def replace_bad_reference_frames(ref_processor, frame_group_ref, correction):
    """
    Remplace les références mauvaises ou absentes par la moyenne des bonnes
    références, toutes traitées avec les paramètres du XRDProcessor courant.

    Les images sont normalisées et binnées avant leur moyenne.
    Le masque est également actualisé.
    """
    if correction is None:
        return []

    replaced = [
        f for f in frame_group_ref
        if f is None or f in correction["bad"]
    ]

    if not replaced:
        return []

    good_mean_img, good_mean_mask = get_good_mean_img(
        correction, ref_processor
    )

    # Accumulateurs pour la moyenne du groupe, pixel par pixel.
    shape = ref_processor.img.shape
    total = np.zeros(shape, dtype=np.float64)
    count = np.zeros(shape, dtype=np.int32)

    for frame in frame_group_ref:

        if frame is None or frame in correction["bad"]:
            img = good_mean_img
            mask = good_mean_mask

        else:
            # Recharge cette frame avec les mêmes paramètres que le processeur
            # courant : normalisation, binning, masque, etc.
            frame_processor = _make_reference_processor_like(
                ref_processor, frame
            )

            try:
                img = frame_processor.img.copy()
                mask = frame_processor.mask.copy()
            finally:
                frame_processor.close()

        valid = ~mask & np.isfinite(img)

        total += np.where(valid, img, 0.0)
        count += valid

    # Moyenne en ignorant les pixels masqués ou invalides.
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_img = total / count

    invalid = count == 0
    mean_img[invalid] = 0.0

    ref_processor.img = mean_img
    ref_processor.mask = invalid

    return replaced


def print_bad_reference_report(correction, ref_frame_map=None):
    """Résumé en sortie standard du tri bonnes / mauvaises références."""
    intensities = correction['intensities']
    bad = sorted(correction['bad'])
    ref_level = correction['ref_level']
    n = len(intensities)
    print(f"[Refs] entry {correction['entry']} : {n} frames, intensité moyenne d'une bonne ref = {ref_level:.4g}, "
          f"seuil = {correction['factor']:.2f} x ({correction['factor'] * ref_level:.4g}).")
    if not bad:
        print("[Refs] Aucune mauvaise référence détectée.")
        return
    print(f"[Refs] {len(bad)}/{n} mauvaises refs (frames {bad}) -> remplacées par la moyenne de {n - len(bad)} bonnes refs.")
    for i in bad:
        line = f"[Refs]   ref frame {i}: intensité {intensities[i]:.4g} (x{intensities[i] / ref_level:.2f})"
        if ref_frame_map is not None:
            affected = sorted(sf for sf, rf in ref_frame_map.items() if rf == i)
            if affected:
                line += f", utilisée par les frames sample {affected}"
        print(line)


def process_lost_flow(file,
                      ref_file=None,
                      poni_file=None,
                      mask_file=None,
                      polarization = 0.99,
                      plot=True,
                      rmin = 0,
                      rmax = 50,
                      rstep = 0.01,
                      bgscale=1,
                      qmin=0.5,
                      qmax=24,
                      qmaxinst=None,
                      rpoly=0.9,
                      frame_step=None,
                      nb_repeats=None,
                      frame_binning=1,
                      pixel_binning=1,
                      entry_sample=None,
                      entry_ref=None,
                      #motor_names=('difftz', 'samty', 'samtz'),
                      motor_names=('difftz', 'samty'),
                      position_tol=0.05,
                      bad_ref_factor=0.8):
    """
    Process a series of images from a lost-flow experiment, extracting the PDF for each frame.
    
    Parameters
    ----------
    file : str
        Path to the sample HDF5 file.
    ref_file : str
        Path to the reference HDF5 file.
    poni_file : str
        Path to the pyFAI calibration file.
    mask_file : str
        Path to the pixel mask file.
    polarization : float
        Polarization factor for the detector.  
    plot : bool
        Whether to plot the PDFs for each frame.
    rmin : float
        Minimum r value for PDF extraction.
    rmax : float
        Maximum r value for PDF extraction.
    rstep : float
        Step size for r values in PDF extraction.
    bgscale : float
        Background scaling factor for PDF extraction.
    qmin : float
        Minimum q value for PDF extraction.
    qmax : float
        Maximum q value for PDF extraction.
    qmaxinst : float
        Maximum q value for polynomial fitting.
    rpoly : float
        Radius for polynomial fitting.
    frame_binning : int
        Number of consecutive frames to average together for PDF extraction.
    frame_step : int
        Step size between consecutive frames in a series. 
        e.g., if frame_binning=2 and frame_step=4, the first series will be frames 0-1, the second series will be frames 4-5, etc.
    nb_repeats : int
        Number of repeats to average together. (None means all repeats that fit in the number of images will be used.)
    motor_names : sequence of str
        Noms des moteurs utilisés pour apparier les frames de `file` avec celles de `ref_file`
        (défaut : difftz, samty, samtz). Ignoré si `ref_file` est None.
    position_tol : float
        Tolérance (mm) sur chaque moteur pour considérer deux positions comme identiques
        lors de l'appariement sample/ref (défaut 0.05 mm = 50 µm).
    bad_ref_factor : float or None
        Une frame de ref est jugée mauvaise si son intensité moyenne est inférieure à
        `bad_ref_factor` x l'intensité d'une bonne ref (médiane). Les mauvaises refs sont
        remplacées par l'image moyenne des bonnes refs. None désactive la correction.
        Défaut 0.8.

    Returns
    -------
    pdf_files : list of str
        List of paths to the output PDF files for each frame.
    res : dict
        Dictionary containing the extracted r and G values for each frame, along with the scanned motor positions
        res[index]['positions'] = {motor_name: motor_value}
        res[index]['r'] = r_values
        res[index]['G'] = G_values
    """
    if entry_sample is None:
        eiger = ID11Data(file)
        entry_sample = eiger.entries[0]

    nb_images = extract_number_of_images(file, entry_sample,poni_file)
    nb_images_ref = nb_images # here we assume the reference file has the same number of images as the sample file. If not, you can modify this to extract the number of images from the reference file as well.
    pdf_files = []
    if nb_images != nb_images_ref:
        raise ValueError("The number of images in the sample and reference files do not match.")

    # Appariement des frames de `file` avec celles de `ref_file` par position moteur
    # (difftz/samty/samtz), à la place de l'hypothèse "même indice de frame".
    ref_frame_map = {}
    if ref_file is not None:
        matches, unmatched = match_frames_by_motor_positions(
            file, ref_file, motor_names=motor_names, tol=position_tol,
            entry_sample=entry_sample, entry_ref=entry_ref)
        ref_frame_map = {m['sample_frame']: m['ref_frame'] for m in matches}
        if unmatched:
            missing = [u['sample_frame'] for u in unmatched]
            print(f"Warning: no reference frame found within position_tol={position_tol} mm for sample frames "
                  f"{missing}; "
                  + ("the mean of the good references will be used instead." if bad_ref_factor is not None
                     else "falling back to the same frame index in ref_file for those."))

    # Tri bonnes / mauvaises refs (bulle d'air) et image moyenne des bonnes refs
    ref_correction = None
    if ref_file is not None and bad_ref_factor is not None:
        ref_correction = prepare_bad_reference_correction(
            ref_file, entry_ref=entry_ref, mask_file=mask_file, factor=bad_ref_factor)
        if ref_correction is not None:
            print_bad_reference_report(ref_correction, ref_frame_map)

    # Paramètres (à ajouter à la signature de la fonction)
    # frame_binning : nb de frames consécutives moyennées dans une série
    # frame_step    : décalage (en frames) entre deux répétitions de la série (None = pas de moyenne inter-séries)
    # nb_repeats    : nb de séries à moyenner (None = toutes celles qui rentrent dans nb_images)

    if frame_step is None:
        # Comportement actuel : groupes consécutifs uniquement
        nb_bins = nb_images // frame_binning
        if nb_bins == 0:
            raise ValueError(f"frame_binning={frame_binning} is larger than the number of images ({nb_images}).")
        if nb_images % frame_binning != 0:
            print(f"Warning: {nb_images} images is not a multiple of frame_binning={frame_binning}; "
                f"the last {nb_images % frame_binning} image(s) will be discarded.")
        nb_repeats_eff = 1
        series_len = nb_images
    else:
        if frame_step < frame_binning:
            raise ValueError(f"frame_step={frame_step} must be >= frame_binning={frame_binning}.")
        series_len = frame_step
        max_repeats = nb_images // frame_step
        nb_repeats_eff = max_repeats if nb_repeats is None else nb_repeats
        if nb_repeats_eff < 1 or nb_repeats_eff > max_repeats:
            raise ValueError(f"nb_repeats={nb_repeats} invalid: {nb_images} images with "
                            f"frame_step={frame_step} allow at most {max_repeats} repeats.")
        if frame_step % frame_binning != 0:
            print(f"Warning: frame_step={frame_step} is not a multiple of frame_binning={frame_binning}; "
                f"the last {frame_step % frame_binning} frame(s) of each series will be discarded.")
        if nb_images % frame_step != 0 and nb_repeats is None:
            print(f"Warning: {nb_images % frame_step} trailing image(s) do not form a complete series and will be discarded.")
        nb_bins = frame_step // frame_binning

    if plot:
        plt.figure()

    res = {}
    for bin_idx in range(nb_bins):
        base = bin_idx * frame_binning
        step = frame_step if frame_step is not None else 0
        frame_group = [
            base + k + r * step
            for r in range(nb_repeats_eff)
            for k in range(frame_binning)
        ]
        frame_arg = frame_group[0] if len(frame_group) == 1 else frame_group
        res[str(frame_group)] = {}
        print(f"Processing frame group: {frame_group}")
        sample_processor = XRDProcessor(file, frame=frame_arg, poni_file=poni_file,
                                        mask=mask_file, polarization_factor=polarization, entry=entry_sample, binning=pixel_binning)
        if ref_file is not None:
            frame_group_ref = get_ref_frame_group(frame_group, ref_frame_map, ref_correction)
            frame_arg_ref = ref_frame_arg(frame_group_ref)
            ref_processor = XRDProcessor(ref_file, frame=frame_arg_ref, poni_file=poni_file, mask=mask_file, polarization_factor=polarization, entry=entry_ref,binning=pixel_binning)
            # Remplacement des refs mauvaises ou absentes (None) par l'image moyenne des bonnes refs
            replaced = replace_bad_reference_frames(ref_processor, frame_group_ref, ref_correction)
            if replaced:
                print(f"  -> ref {['absente' if f is None else f for f in replaced]} remplacée(s) par la ref moyenne.")
        else:
            ref_processor = None

        # Extract PDF from sample and reference data
        if len(frame_group) == 1:
            frame_str = str(frame_group[0])
        else:
            frame_str = f"{frame_group[0]}-{frame_group[-1]}"
        outputfile = f'{os.path.dirname(file)}/{os.path.basename(file).split(".")[0]}_frames={frame_str}.gr'
        position ={}
        position = {}

        # Moteur scanné : une position par frame
        position['difftz'] = sample_processor.scanned_motors['difftz'][bin_idx]

        # Moteur fixe : position constante pour l'entry
        position['samty'] = sample_processor.positions['positioners']['samty']

        res[str(frame_group)]['position'] = position

        res[str(frame_group)]['position'] = position
        
        r, G = extract_xpdf(sample_processor,
                            ref_processor=ref_processor,
                            composition='Au',
                            rmin=rmin,
                            rmax=rmax,
                            rstep=rstep,
                            outputfile=outputfile,
                            interactive=False,
                            plot=False,
                            bgscale=bgscale,
                            qmin=qmin,
                            qmax=qmax,
                            qmaxinst=qmaxinst,
                            rpoly=rpoly)
        res[str(frame_group)]['r'] = r
        res[str(frame_group)]['G'] = G
        pdf_files.append(outputfile)
        if plot:
            plt.plot(r, G/G.max(), label=f'Frame {frame_str}')
    if plot:
        plt.xlabel('r (Å)')
        plt.ylabel('G(r)')
        plt.legend()
    return pdf_files, res

def convert_position_to_time(position, position0=[-8.42,-21.29], tol=3, debit=10, thickness = 1.01, largeur_canal = 2, canal_length=30, volume_coude=9.96, volume_triangle=2):
    """
    Convertit la position dans la puce en temps de réaction.
    Temps de réaction (s) au point `position`, depuis la fin du mélangeur.

    t= volume/debit, avec volume cumulé depuis la fin du mélangeur jusqu'à la position `position`.
    l'utilisation du volume plutot que de la surface permet de prendre en compte les variations de section du canal.
    La cellule est dans le plan (y,z), et les canaux sont placés verticalement. Chaque canal correspond donc à une valeur de y quasi stationnaire, ajusté par le paramètre tol
   
    Parameters
    ----------  
    position, position0 : (x, z) en mm (position0 = fin du mélangeur)
    thickness : épaisseur du canal (mm)
    largeur_canal : largeur du canal (mm)
    canal_length : longueur du canal (mm)    
    volume_coude : volume du coude (µL)
    debit: débit en µL/s
    """
    print("position reçue :", position)
    z, y = position # z et y sont inversés par rapport à la convention de la puce (y vertical, z horizontal)
    print(f"y = {y}, z = {z}")
    #y,z = position
    y0,z0 = position0

    delta_y = np.abs(y-y0) # permet de savoir si on est dans le canal primaire ou secondaire
    
    
    if delta_y < tol:
        delta_z = np.abs(z-z0)    
        # canal primaire
        if delta_z < 2:
            # section triangulaire
            alpha = np.arctan(1/2) # angle sommet triangle
            volume = 1.01*delta_z*0.5*delta_z*np.tan(alpha) # volume du triangle (mm^3)
        else:
            # canal primaire, après le triangle le mélangeur
            volume = volume_triangle + (delta_z-2)*thickness*largeur_canal # volume du triangle + volume du coude + volume du canal primaire (mm^3)
            
        
    else:
        # canal secondaire
        z0_new = z0 + canal_length # on se place à l'entrée du coude # faux -> le z0 doit correspondra au 1er point du scan
        print('z0 modified to', z0_new, 'z=', z)
        delta_z = np.abs(z-z0_new)
        print('delta_z = ', delta_z)
        volume_deja_parcouru = volume_triangle + thickness*largeur_canal*(canal_length+2*2) + volume_coude 
        volume = volume_deja_parcouru + delta_z*largeur_canal*thickness# volume du triangle + volume du coude + volume du canal secondaire (mm^3)
        print('Volume du canal primaire = ', volume_deja_parcouru, 'mm^3')
        print('VOlume parcouru depuis le début', volume, 'mm^3')

    return volume / debit

def monitor_pdf_peaks_lost_flow(file,
                      ref_file=None,
                      poni_file=None,
                      mask_file=None,
                      polarization = 0.99,
                      rmin = 0,
                      rmax = 50,
                      rstep = 0.01,
                      bgscale=1,
                      qmin=0.5,
                      qmax=24,
                      qmaxinst=None,
                      rpoly=0.9,
                      frame_step=None,
                      nb_repeats=None,
                      frame_binning=1,
                      entry_sample=None,
                      entry_ref=None,
                      peak_positions=[2.3,2.9],
                      fit_window=0.4,
                      plot=True,
                      position0=[0,0], x_coude=31, volume_coude=None, z_retour=1, debit=8.0,section=2.0, long_tri=0.0, volume_tri=None, section_tri=0.5*5**(1/2), tol=1e-1, bad_ref_factor=0.8):

    """
    Monitor the evolution of specific PDF peaks over a series of images from a lost-flow experiment.

    Parameters
    ----------
    file : str
        Path to the sample HDF5 file.
    ref_file : str
        Path to the reference HDF5 file.
    poni_file : str         
        Path to the pyFAI calibration file.
    mask_file : str
        Path to the pixel mask file.
    polarization : float
        Polarization factor for the detector.
    plot : bool
        Whether to plot the peak evolution for each frame.
    rmin : float
        Minimum r value for PDF extraction.
    rmax : float
        Maximum r value for PDF extraction.
    rstep : float
        Step size for the r values in the PDF.
    bgscale : float
        Scale factor for the background.
    qmin : float
        Minimum q value for PDF extraction.
    qmax : float
        Maximum q value for PDF extraction.
    qmaxinst : float
        Maximum instrumental q value for PDF extraction.
    rpoly : float
        Polynomial degree for the background fitting.
    frame_binning : int
        Number of consecutive frames to average together for PDF extraction.
    frame_step : int
        Step size between consecutive frames in a series. 
        e.g., if frame_binning=2 and frame_step=4, the first series will be frames 0-1, the second series will be frames 4-5, etc.
    nb_repeats : int
        Number of repeats to average together. (None means all repeats that fit in the number of images will be used.)
    entry_sample : str
        The entry in the sample HDF5 file to process. If None, the first entry will be used.
    entry_ref : str
        The entry in the reference HDF5 file to process. If None, the first entry will be used.
    peak_positions : list of float  
        List of approximate peak positions (in r) to monitor. 
    
    Returns
    -------
    peak_evolution : dict
        Dictionary containing the fitted peak parameters for each frame and each monitored peak.
        peak_evolution[frame_group][peak_position] = {'amplitude': ..., 'center': ..., 'fwhm': ..., 'eta': ..., 'bkg': ..., 'area': ...}
    """

    pdf_files, res = process_lost_flow(file,
                                       ref_file=ref_file,
                                       poni_file=poni_file,
                                       mask_file=mask_file,
                                       polarization=polarization,
                                       rmin=rmin,
                                       rmax=rmax,
                                       rstep=rstep,
                                       bgscale=bgscale,
                                       qmin=qmin,
                                       qmax=qmax,
                                       qmaxinst=qmaxinst,
                                       rpoly=rpoly,
                                       frame_step=frame_step,
                                       nb_repeats=nb_repeats,
                                       frame_binning=frame_binning,
                                       entry_sample=entry_sample,
                                       entry_ref=entry_ref,
                                       plot=False,
                                       bad_ref_factor=bad_ref_factor,
                                       )

    scanned_motors = res[list(res.keys())[0]]['position']  # Assuming all frame groups have the same scanned motors
    print(f"Scanned motors: {scanned_motors}")
    # il va falloir relier les positions (z,y) au temps de réaction, d'une façon ou d'une autre...
    for frame_group, data in res.items():
        positions = data['position']
        position = [positions['samty'], positions['difftz']]

        time_value = convert_position_to_time(
            position,
            position0=position0,
            debit=debit,
            tol=tol
        )

        print(
            f"Frames {frame_group:15s} | "
            f"samty = {position[0]:8.3f} | "
            f"difftz = {position[1]:8.3f} | "
            f"time = {time_value:8.3f} s"
        )
    
    # convert_position_to_time() est une fonction qui fait ça, mais il faut lui passer les positions (z,y) et les paramètres du canal microfluidique.
    
    
    
    reaction_time = {}
    for frame_group, data in res.items():
        positions = data['position']

        # convert_position_to_time attend (y, z)
        position = [
            positions['samty'],
            positions['difftz']
        ]

        reaction_time[frame_group] = convert_position_to_time(
            position,
            position0=position0,
            debit=debit,
            tol=tol
        )

    peak_evolution = {}
    for frame_group, data in res.items():
        r = res[frame_group]['r']
        G = res[frame_group]['G']
        # reaction_time has the same length as the list of frame_groups, so we can use it to label the x-axis in the plot
        time_value = reaction_time[frame_group]
        peak_evolution[time_value] = {}
        for peak_pos in peak_positions:
            print(f"Fitting peak at {peak_pos} Å for frame group {frame_group} (time={time_value})")
            try:
                popt, pcov, area = fit_peak_pseudovoigt(r, G, position=peak_pos, window=fit_window, plot=False)
                peak_evolution[time_value][peak_pos] = {
                    'amplitude': popt[0],
                    'center': popt[1],
                    'fwhm': popt[2],
                    'eta': popt[3],
                    'bkg': popt[4],
                    'area': area
                }
            except Exception as e:
                print(f"Peak fitting failed for frame group {frame_group} at peak position {peak_pos}: {e}")
                peak_evolution[time_value][peak_pos] = None

    if plot:
        fig, ax = plt.subplots(2,2, figsize=(12, 8),dpi=200)
        for peak_pos in peak_positions:
            times = []
            amplitudes = []
            area = []
            fwhm = []
            center = []
            for time_value in sorted(peak_evolution.keys()):
                if peak_evolution[time_value][peak_pos] is not None:
                    times.append(time_value)
                    amplitudes.append(peak_evolution[time_value][peak_pos]['amplitude'])
                    area.append(peak_evolution[time_value][peak_pos]['area'])
                    fwhm.append(peak_evolution[time_value][peak_pos]['fwhm'])
                    center.append(peak_evolution[time_value][peak_pos]['center'])

            ax[0,0].plot(times, amplitudes, marker='o', label=f'Peak at {peak_pos} Å')
            ax[0,1].plot(times, area, marker='o', label=f'Peak at {peak_pos} Å')
            ax[1,0].plot(times, fwhm, marker='o', label=f'Peak at {peak_pos} Å')
            ax[1,1].plot(times, center, marker='o', label=f'Peak at {peak_pos} Å')
        ax[0,0].set_xlabel('Reaction Time (s)')  # Adjust the unit based on your experimental setup
        ax[0,0].set_ylabel('Peak Amplitude')
        ax[0,0].set_title('Evolution of PDF Peaks Over Time')
        ax[0,0].legend()
        ax[0,0].grid()
        ax[0,1].set_xlabel('Reaction Time (s)')  # Adjust the unit based on your experimental setup
        ax[0,1].set_ylabel('Peak Area')
        ax[0,1].set_title('Evolution of PDF Peaks Over Time')
        ax[0,1].legend()
        ax[0,1].grid()
        ax[1,0].set_xlabel('Reaction Time (s)')  # Adjust the unit based on your experimental setup
        ax[1,0].set_ylabel('Peak FWHM')
        ax[1,0].set_title('Evolution of PDF Peaks Over Time')
        ax[1,0].legend()
        ax[1,0].grid()
        ax[1,1].set_xlabel('Reaction Time (s)')  # Adjust the unit based on your experimental setup
        ax[1,1].set_ylabel('Peak Center')
        ax[1,1].set_title('Evolution of PDF Peaks Over Time')
        ax[1,1].legend()
        ax[1,1].grid()
        plt.show()

    return peak_evolution



def process_stop_flow(file,
                      ref_file=None,
                      poni_file=None,
                      mask_file=None,
                      polarization = 0.99,
                      plot=True,
                      rmin = 0,
                      rmax = 50,
                      rstep = 0.01,
                      bgscale=1,
                      qmin=0.5,
                      qmax=24,
                      qmaxinst=None,
                      rpoly=0.9,
                      entry_sample=None,
                      entry_ref=None,
                      motor_names=('difftz', 'samty'),
                      position_tol=0.05,
                      pixel_binning=1
                      ):
    """
    Process a single image from a stop-flow experiment, extracting the PDF.
    
    Parameters
    ----------
    file : str
        Path to the sample HDF5 file.
    ref_file : str
        Path to the reference HDF5 file.
    poni_file : str
        Path to the pyFAI calibration file.
    mask_file : str
        Path to the pixel mask file.
    polarization : float
        Polarization factor for the detector.  
    plot : bool
        Whether to plot the PDF.
    rmin : float
        Minimum r value for PDF extraction.
    rmax : float
        Maximum r value for PDF extraction.
    rstep : float
        Step size for r values in PDF extraction.
    bgscale : float
        Background scaling factor for PDF extraction.
    qmin : float
        Minimum q value for PDF extraction.
    qmax : float
        Maximum q value for PDF extraction.
    qmaxinst : float
        Maximum q value for polynomial fitting.
    rpoly : float
        Radius for polynomial fitting.
    entry_sample : str
        The entry in the sample HDF5 file to process. If None, the first entry will be used.
    entry_ref : str
        The entry in the reference HDF5 file to process. If None, the first entry will be used.
    motor_names : sequence of str
        Noms des moteurs utilisés pour apparier les frames de `file` avec celles de `ref_file`
        (défaut : difftz, samty, samtz). Ignoré si `ref_file` est None.
    position_tol : float
        Tolérance (mm) sur chaque moteur pour considérer deux positions comme identiques
        lors de l'appariement sample/ref (défaut 0.05 mm = 50 µm).
    
    Returns
    -------
    pdf_files : list of str
            List of paths to the output PDF files for each frame.
        res : dict
            Dictionary containing the extracted r and G values for each frame, along with the scanned motor positions
            res[index]['positions'] = {motor_name: motor_value}
            res[index]['r'] = r_values
            res[index]['G'] = G_values
    """
    if entry_sample is None:
        eiger = ID11Data(file)
        entry_sample = eiger.entries[0]
    
 
    nb_images = extract_number_of_images(file, entry_sample,poni_file)
    nb_images_ref = nb_images # here we assume the reference file has the same number of images as the sample file. If not, you can modify this to extract the number of images from the reference file as well.
    pdf_files = []
    if nb_images != nb_images_ref:
        raise ValueError("The number of images in the sample and reference files do not match.")

    # Appariement des frames de `file` avec celles de `ref_file` par position moteur
    # (difftz/samty/samtz), à la place de l'hypothèse "même indice de frame".
    ref_frame_map = {}
    if ref_file is not None:
        matches, unmatched = match_frames_by_motor_positions(
            file, ref_file, motor_names=motor_names, tol=position_tol,
            entry_sample=entry_sample, entry_ref=entry_ref)
        ref_frame_map = {m['sample_frame']: m['ref_frame'] for m in matches}
        if unmatched:
            missing = [u['sample_frame'] for u in unmatched]
            print(f"Warning: no reference frame found within position_tol={position_tol} mm for sample frames "
                  f"{missing}; falling back to the same frame index in ref_file for those.")

    # Paramètres (à ajouter à la signature de la fonction)
    # frame_binning : nb de frames consécutives moyennées dans une série
    # frame_step    : décalage (en frames) entre deux répétitions de la série (None = pas de moyenne inter-séries)
    # nb_repeats    : nb de séries à moyenner (None = toutes celles qui rentrent dans nb_images)

    

    if plot:
        plt.figure()

    res = {}
    for bin_idx in range(nb_images):
        
        res[str(bin_idx)] = {}
        print(f"Processing frame group: {bin_idx}")
        frame_arg = bin_idx
        sample_processor = XRDProcessor(file, frame=frame_arg, poni_file=poni_file,
                                        mask=mask_file, polarization_factor=polarization, entry=entry_sample,binning=pixel_binning)

        path_sf = Path(file)

        # Extraction du préfixe du sample
        sample_name = path_sf.stem.split("_sf")[0]
        try: 
            # Reconstruction du chemin
            filez2 = (
                path_sf.parent.parent
                / f"{sample_name}_scan_z2"
                / f"{sample_name}_scan_z2.h5"
            )

            processor_scansz2 = XRDProcessor(filez2, poni_file=poni_file, mask=mask_file, polarization_factor=polarization, entry=entry_sample)
        except:
            filez2 = (
                            path_sf.parent.parent
                            / f"{sample_name}_scan_z1"
                            / f"{sample_name}_scan_z1.h5"
                        )
            
            processor_scansz2 = XRDProcessor(filez2, poni_file=poni_file, mask=mask_file, polarization_factor=polarization, entry=entry_sample)

        
        if ref_file is not None:
            frame_arg_ref = ref_frame_map.get(bin_idx, bin_idx)
            ref_processor = XRDProcessor(ref_file, frame=frame_arg_ref, poni_file=poni_file, mask=mask_file, polarization_factor=polarization, entry=entry_ref,binning=pixel_binning)
        else:
            ref_processor = None
        frame_group = [bin_idx] 
        # Extract PDF from sample and reference data
        if len(frame_group) == 1:
            frame_str = str(frame_group[0])
        else:
            frame_str = f"{frame_group[0]}-{frame_group[-1]}"
        outputfile = f'{os.path.dirname(file)}/{os.path.basename(file).split(".")[0]}_frames={frame_str}.gr'
        timedict={}

        reaction_time =compute_reaction_time_stop_flow(sample_processor, processor_scansz2)
        for i, frame in enumerate(frame_group):
            timedict[str(frame)] = reaction_time[i]

        res[str(bin_idx)]['reaction_time'] = timedict
        
        r, G = extract_xpdf(sample_processor,
                            ref_processor=ref_processor,
                            composition='Au',
                            rmin=rmin,
                            rmax=rmax,
                            rstep=rstep,
                            outputfile=outputfile,
                            interactive=False,
                            plot=False,
                            bgscale=bgscale,
                            qmin=qmin,
                            qmax=qmax,
                            qmaxinst=qmaxinst,
                            rpoly=rpoly)
        res[str(bin_idx)]['r'] = r
        res[str(bin_idx)]['G'] = G
        pdf_files.append(outputfile)
        if plot:
            plt.plot(r, G, label=f'Frame {frame_str}')
    if plot:
        plt.xlabel('r (Å)')
        plt.ylabel('G(r)')
        plt.legend()
    return pdf_files, res

def compute_reaction_time_stop_flow(processor,processor_scansz2, t0=14.11142):
    """
    Compute the reaction time for a stop-flow experiment based on the scanned motor positions.

    Parameters
    ----------
    processor : XRDProcessor
        The XRDProcessor object containing the scanned motor positions.
    processor_scansz2 : XRDProcessor
        utilisé pour récupérer l'epoch de fin d'acquisition du dernier scan, pour pouvoir calculer le temps de réaction à partir de l'epoch de début d'acquisition du scan.
    t0 : float
        Le temps initial à ajouter au temps de réaction calculé (correspond au temps de parcours total lost flow)

    Returns
    -------
    reaction_time : dict
        Dictionary containing the reaction time for each frame group.
        reaction_time[frame_group] = time_value
    """
    time_travel = processor.times.get('epoch')[0] - processor_scansz2.times.get('epoch')[-1]
    #print("Time travel (s) :", time_travel)


    epoch_trig_array = processor.times.get('epoch')
    if epoch_trig_array is None:
        raise ValueError("The 'epoch' motor is not found in the processor's times.")
    else: 
        reaction_time = [0] * len(epoch_trig_array)
        for i, epoch_trig in enumerate(epoch_trig_array):
            # Assuming the first frame corresponds to time zero
            time_value = epoch_trig - epoch_trig_array[0]
            reaction_time[i] = time_value  + time_travel + t0  # Adjusting with t0 to set the initial time  
    return reaction_time


def monitor_pdf_peaks_stop_flow(file,
                                #filez2, # fichier du scan de référence pour récupérer l'epoch de fin d'acquisition du dernier scan, pour pouvoir calculer le temps de réaction à partir de l'epoch de début d'acquisition du scan.
                      ref_file=None,
                      poni_file=None,
                      mask_file=None,
                      polarization = 0.99,
                      rmin = 0,
                      rmax = 50,
                      rstep = 0.01,
                      bgscale=1,
                      qmin=0.5,
                      qmax=24,
                      qmaxinst=None,
                      rpoly=0.9,                      
                      entry_sample=None,
                      entry_ref=None,
                      peak_positions=[2.3,2.9],
                      fit_window=0.4,
                      plot=True,
                      pixel_binning=1):

    """
    Monitor the evolution of specific PDF peaks over a series of images from a lost-flow experiment.

    Parameters
    ----------
    file : str
        Path to the sample HDF5 file.
    ref_file : str
        Path to the reference HDF5 file.
    poni_file : str         
        Path to the pyFAI calibration file.
    mask_file : str
        Path to the pixel mask file.
    polarization : float
        Polarization factor for the detector.
    plot : bool
        Whether to plot the peak evolution for each frame.
    rmin : float
        Minimum r value for PDF extraction.
    rmax : float
        Maximum r value for PDF extraction.
    rstep : float
        Step size for the r values in the PDF.
    bgscale : float
        Scale factor for the background.
    qmin : float
        Minimum q value for PDF extraction.
    qmax : float
        Maximum q value for PDF extraction.
    qmaxinst : float
        Maximum instrumental q value for PDF extraction.
    rpoly : float
        Polynomial degree for the background fitting.
    entry_sample : str
        The entry in the sample HDF5 file to process. If None, the first entry will be used.
    entry_ref : str
        The entry in the reference HDF5 file to process. If None, the first entry will be used.
    peak_positions : list of float  
        List of approximate peak positions (in r) to monitor. 
    
    Returns
    -------
    peak_evolution : dict
        Dictionary containing the fitted peak parameters for each frame and each monitored peak.
        peak_evolution[frame_group][peak_position] = {'amplitude': ..., 'center': ..., 'fwhm': ..., 'eta': ..., 'bkg': ..., 'area': ...}
    """

    pdf_files, res = process_stop_flow(file,
                                       ref_file=ref_file,
                                       poni_file=poni_file,
                                       mask_file=mask_file,
                                       polarization=polarization,
                                       rmin=rmin,
                                       rmax=rmax,
                                       rstep=rstep,
                                       bgscale=bgscale,
                                       qmin=qmin,
                                       qmax=qmax,
                                       qmaxinst=qmaxinst,
                                       rpoly=rpoly,                                       
                                       entry_sample=entry_sample,
                                       entry_ref=entry_ref,
                                       plot=False)

    processor = XRDProcessor(file, frame=0, poni_file=poni_file,
                                        mask=mask_file, polarization_factor=polarization, entry=entry_sample,binning=pixel_binning)

    path_sf = Path(file)

    # Extraction du préfixe du sample
    sample_name = path_sf.stem.split("_sf")[0]

    # Reconstruction du chemin
    try: 
        filez2 = (
            path_sf.parent.parent
            / f"{sample_name}_scan_z2"
            / f"{sample_name}_scan_z2.h5"
        )
        
        processor_scanz2 = XRDProcessor(filez2, frame=0, poni_file=poni_file,
                                                mask=mask_file, polarization_factor=polarization, entry=entry_sample)
    except: 
            filez2 = (
                path_sf.parent.parent
                / f"{sample_name}_scan_z1"
                / f"{sample_name}_scan_z1.h5"
            )
            
            processor_scanz2 = XRDProcessor(filez2, frame=0, poni_file=poni_file,
                                                    mask=mask_file, polarization_factor=polarization, entry=entry_sample)
    
    reaction_time = compute_reaction_time_stop_flow(processor, processor_scanz2) # ndarray of corresponding reaction time for each frame

    peak_evolution = {}
    i=0
    for frame_group, data in res.items():
        r = res[frame_group]['r']
        G = res[frame_group]['G']
        # reaction_time has the same length as the list of frame_groups, so we can use it to label the x-axis in the plot
        time_value = reaction_time[i]
        i+=1
        peak_evolution[time_value] = {}
        for peak_pos in peak_positions:
            print(f"Fitting peak at {peak_pos} Å for frame group {frame_group} (time={time_value})")
            try:
                popt, pcov, area = fit_peak_pseudovoigt(r, G, position=peak_pos, window=fit_window, plot=False)
                peak_evolution[time_value][peak_pos] = {
                    'amplitude': popt[0],
                    'center': popt[1],
                    'fwhm': popt[2],
                    'eta': popt[3],
                    'bkg': popt[4],
                    'area': area
                }
            except Exception as e:
                print(f"Peak fitting failed for frame group {frame_group} at peak position {peak_pos}: {e}")
                peak_evolution[time_value][peak_pos] = None

    if plot:
        fig, ax = plt.subplots(2,2, figsize=(12, 8),dpi=200)
        for peak_pos in peak_positions:
            times = []
            amplitudes = []
            area = []
            fwhm = []
            center = []
            for time_value in sorted(peak_evolution.keys()):
                if peak_evolution[time_value][peak_pos] is not None:
                    times.append(time_value)
                    amplitudes.append(peak_evolution[time_value][peak_pos]['amplitude'])
                    area.append(peak_evolution[time_value][peak_pos]['area'])
                    fwhm.append(peak_evolution[time_value][peak_pos]['fwhm'])
                    center.append(peak_evolution[time_value][peak_pos]['center'])

            ax[0,0].plot(times, amplitudes, marker='o', label=f'Peak at {peak_pos} Å')
            ax[0,1].plot(times, area, marker='o', label=f'Peak at {peak_pos} Å')
            ax[1,0].plot(times, fwhm, marker='o', label=f'Peak at {peak_pos} Å')
            ax[1,1].plot(times, center, marker='o', label=f'Peak at {peak_pos} Å')
        ax[0,0].set_xlabel('Reaction Time (s)')  # Adjust the unit based on your experimental setup
        ax[0,0].set_ylabel('Peak Amplitude')
        ax[0,0].set_title('Evolution of PDF Peaks Over Time')
        ax[0,0].legend()
        ax[0,0].grid()
        ax[0,1].set_xlabel('Reaction Time (s)')  # Adjust the unit based on your experimental setup
        ax[0,1].set_ylabel('Peak Area')
        ax[0,1].set_title('Evolution of PDF Peaks Over Time')
        ax[0,1].legend()
        ax[0,1].grid()
        ax[1,0].set_xlabel('Reaction Time (s)')  # Adjust the unit based on your experimental setup
        ax[1,0].set_ylabel('Peak FWHM')
        ax[1,0].set_title('Evolution of PDF Peaks Over Time')
        ax[1,0].legend()
        ax[1,0].grid()
        ax[1,1].set_xlabel('Reaction Time (s)')  # Adjust the unit based on your experimental setup
        ax[1,1].set_ylabel('Peak Center')
        ax[1,1].set_title('Evolution of PDF Peaks Over Time')
        ax[1,1].legend()
        ax[1,1].grid()
        plt.show()

    return peak_evolution