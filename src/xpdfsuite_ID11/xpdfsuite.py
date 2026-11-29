from .id11data import ID11Data
from .pdf_extraction import compute_xPDF
from pyFAI import load
from pyFAI.detectors import Detector
import fabio
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
import warnings
import numpy as np
from .id11data import ID11Data

def _mask_as_array(mask):
    """Return a boolean ndarray from a mask that may be a file path or already an ndarray."""
    if mask is None:
        return None
    if isinstance(mask, np.ndarray):
        return mask.astype(bool)
    
    return fabio.open(mask).data.astype(bool)


def _bin_image(img, binning, mask=None):
    """Binning (b x b) par moyenne. Les lignes/colonnes en trop en fin d'image
    sont recadrées (l'origine du détecteur est conservée, donc la géométrie aussi).

    Si `mask` est donné (bool, True = masqué), la moyenne se fait sur les pixels
    valides ; un pixel binné n'est masqué que si tous ses sous-pixels le sont.
    Renvoie (img_binnée, mask_binné) (mask_binné = None si mask=None)."""
    b = int(binning)
    if b == 1:
        return img, mask
    H, W = img.shape
    h, w = H // b, W // b
    a = np.asarray(img, dtype=np.float64)[:h*b, :w*b].reshape(h, b, w, b)
    if mask is None:
        return a.mean(axis=(1, 3)), None
    valid = ~np.asarray(mask, dtype=bool)[:h*b, :w*b].reshape(h, b, w, b)
    n = valid.sum(axis=(1, 3))
    s = np.where(valid, a, 0.0).sum(axis=(1, 3))
    with np.errstate(invalid='ignore', divide='ignore'):
        out = s / n
    out[n == 0] = 0.0
    return out, (n == 0)




class XRDProcessor(ID11Data):
    def __init__(self,
                 image_file,
                 entry=None,
                 frame='mean',
                 poni_file=None,
                 mask=None,
                 dark=None,
                 flat=None,
                 spline=None,
                 polarization_factor=0.99,
                 normalize=True,
                 integrated=False,
                 dose_ref=1e6,
                 binning=1,
                 verbose=False):
        """
        Initialise un processeur de données de diffraction X.

        Charge l'image, identifie la géométrie du détecteur depuis le fichier PONI,
        applique éventuellement la soustraction du courant d'obscurité et la
        correction de champ plat pendant l'intégration azimutale, et détecte
        automatiquement le centre du faisceau via des contours iso-intensité.

        Parameters
        ----------
        image_file : str
            Path to the diffraction data file (h5, hdf5, nxs, tif, tiff).
        entry : str or 'mean', optional
            Sélectionne l'entry (scan) du fichier à utiliser. Deux options :

            - une entry unique : ``None`` (défaut, utilise la première entry
              disponible, ``self.entries[0]``) ou une entry précise, ex.
              ``'2.1'``. Les frames de cette seule entry sont utilisées.
            - ``'mean'`` : cas d'un même scan répété sur toutes les entries
              du fichier (ex. 10 entries x 200 positions). Toutes les entries
              doivent avoir le même nombre de frames ; elles sont alors
              moyennées position par position -> on obtient un scan "virtuel"
              avec le même nombre de frames que chaque entry individuelle,
              chaque frame étant la moyenne des répétitions à cette position.
              Si les entries n'ont pas toutes le même nombre de frames, une
              ``ValueError`` explicite est levée.

            Dans les deux cas, ``self.entry_str`` donne la représentation en
            chaîne de caractères de la sélection (l'entry choisie, ou
            ``'mean'``). ``self.data`` est mis à jour pour pointer vers le
            tableau 3D (N frames, H, W) effectivement utilisé — la moyenne
            des entries dans le cas ``'mean'`` (chargée en mémoire), ou le
            dataset (lazy) de l'entry choisie sinon.
        frame : 'mean', int, or list/tuple/array of int, optional
            Sélectionne la ou les frame(s) au sein des données choisies par
            ``entry`` (mêmes règles qu'auparavant) : 'mean' pour la moyenne,
            un entier pour une frame précise, une liste d'entiers pour la
            moyenne d'un sous-ensemble de frames.
        poni_file : str, optional
            Path to the pyFAI geometric calibration file (.poni).
            Required for X-ray data.
        mask : str, optional
            Path to a fabio mask file (EDF or similar). Convention:
            0 = valid pixel, 1 = masked pixel.
        dark : str or ndarray, optional
            Dark current image, either as a file path (loaded with fabio)
            or a numpy array. Default is ``None``.
        flat : str or ndarray, optional
            Flat-field image, either as a file path or a numpy array.
            Default is ``None``.
        spline : str, optional
            Path to a spline file for spline correction.
        normalize : bool, optional
            Si ``True`` (défaut), chaque frame est normalisée par la dose incidente
            (sonde pico4) avant d'être moyennée : ``frame * dose_ref / dose_i``.
            Les pixels invalides de l'Eiger (valeur max du dtype) sont masqués.
            Voir :class:`ID11Data` pour le détail.
        integrated : bool, optional
            ``True`` si pico4 est déjà intégré sur l'exposition (dose = pico4),
            ``False`` (défaut) si c'est un courant moyen (dose = pico4 * t).
        dose_ref : float, optional
            Constante d'échelle de la normalisation (défaut 1e6, ordre de grandeur
            de pico4). Elle ne change pas les rapports entre frames mais doit être
            identique pour comparer ou soustraire des fichiers entre eux
            (échantillon / référence) ; la référence créée par
            :meth:`extract_xpdf` hérite de celle de l'échantillon. ``None`` : dose
            moyenne du fichier (dépend du fichier, à éviter pour comparer).
        binning : int, optional
            Binning b x b des pixels (défaut 1 = aucun). L'image, le masque, le
            dark et le flat sont moyennés par blocs de b x b, et la géométrie
            pyFAI est adaptée (taille de pixel x b). Les lignes/colonnes en trop
            sont recadrées en fin d'image. Réduit le temps d'intégration d'un
            facteur ~b², au prix de la résolution en q ; ne réduit pas le bruit
            statistique de I(q) (l'intégration moyenne déjà ces pixels).
            Le détecteur pyFAI est remplacé par un détecteur à pixels réguliers
            (pixel x b) ; incompatible avec ``spline``.
        verbose : bool, optional
            If ``True``, print metadata and detector info. Default is ``False``.
        """
        if int(binning) < 1:
            raise ValueError("binning doit être un entier >= 1")
        if int(binning) > 1 and spline is not None:
            raise ValueError("binning > 1 est incompatible avec une correction de spline "
                             "(la spline est définie à la résolution native du détecteur).")
        super().__init__(image_file, verbose=verbose, normalize=normalize,
                         integrated=integrated, dose_ref=dose_ref)
        # héritage de ID11Data pour charger self.data ({entry: h5py.Dataset}),
        # et les métadonnées (self.positions, self.scanned_motors, self.times,
        # self.epoch, self.nb_frames, self.entries, ...), toutes indexées par entry.

        self.filename = image_file

        # ---- sélection de l'entry : entry unique, ou moyenne de toutes les entries ----
    
        is_mean_entry = isinstance(entry, str) and entry == 'mean'

        # dict brut {entry: h5py.Dataset} hérité de ID11Data, gardé accessible même
        # après que self.data soit remplacé ci-dessous par le tableau de frames choisi.
        self.entries_data = self.data

        if is_mean_entry:
            # même scan répété sur toutes les entries (ex: 10 entries x 200 positions).
            # Toutes les entries doivent avoir le même nombre de frames pour pouvoir
            # être moyennées position par position.
            nb_frames_per_entry = {e: self.nb_frames[e] for e in self.entries}
            unique_counts = set(nb_frames_per_entry.values())
            if len(unique_counts) != 1:
                raise ValueError(
                    "entry='mean' nécessite que toutes les entries aient le même nombre de frames "
                    f"pour être moyennées position par position. Nombres de frames trouvés : {nb_frames_per_entry}."
                )
            # moyenne position par position des frames NORMALISÉES (dose propre à chaque
            # frame de chaque entry), en ignorant les pixels invalides (NaN)
            n_pos = unique_counts.copy().pop()
            first = self.entries_data[self.entries[0]]
            self.data = np.empty((n_pos,) + tuple(first.shape[1:]), dtype=np.float32)
            for pos in range(n_pos):
                self.data[pos] = self._nanmean(
                    lambda k: self._load_frame(self.entries[k], pos), range(len(self.entries)))[0]
            # self.data : (n_frames, H, W) normalisé, remplace le dict hérité
            self.entry = list(self.entries)
            self.entry_str = 'mean'
            if verbose:
                print(f"entry='mean' : moyenne de {len(self.entries)} entries "
                      f"({unique_counts.pop()} frames chacune) -> {self.data.shape[0]} frames moyennées.")

        elif isinstance(entry, int):
            self.entry_str = f'{entry+1}.1'  # convertit un index entier en entry '1.1', '2.1', ...
            if self.entry_str not in self.entries:
                raise ValueError(f"Entrée '{self.entry_str}' inconnue. Entrées disponibles : {self.entries}")
            chosen_entry = self.entry_str
            self.data = self.entries_data[chosen_entry]
            self.entry = chosen_entry
        else:
            chosen_entry = entry if entry is not None else self.entries[0] # fallback sur la première entry si None
            if chosen_entry not in self.entries:
                raise ValueError(f"Entrée '{chosen_entry}' inconnue. Entrées disponibles : {self.entries}")
            self.data = self.entries_data[chosen_entry]  # h5py.Dataset, reste lazy ; remplace le dict hérité
            self.entry = chosen_entry
            self.entry_str = chosen_entry

        nb_frames_total = self.data.shape[0]
        self.nb_frames_entry = nb_frames_total # number of frames in the selected entry or mean of entries

        #self.data = self.data[self.entry_str] if not is_mean_entry else self.data  # h5py.Dataset ou ndarray selon le cas

        # ---- sélection de la frame au sein des données choisies ----
        if isinstance(frame, str) and frame == 'mean':
            indices = range(nb_frames_total)
        elif isinstance(frame, (int, np.integer)):
            if frame < 0 or frame >= nb_frames_total:
                raise ValueError(f"Frame index {frame} is out of bounds for {nb_frames_total} frames.")
            indices = [int(frame)]
        elif isinstance(frame, (list, tuple, np.ndarray)):
            frames = np.asarray(frame, dtype=int)
            if frames.size == 0:
                raise ValueError("Frame list is empty.")
            if frames.min() < 0 or frames.max() >= nb_frames_total:
                raise ValueError(f"Frame indices {frames.tolist()} out of bounds for {nb_frames_total} frames.")
            indices = frames.tolist()
        else:
            raise ValueError(f"Invalid frame specification: {frame}. Expected 'mean', an integer or a list of integers.")

        if is_mean_entry:
            getter = lambda i: self.data[i]                    # déjà normalisé (float32, NaN)
        else:
            getter = lambda i: self._load_frame(chosen_entry, i)  # normalisation à la volée
        img, count = self._nanmean(getter, indices)
        invalid = count == 0                      # pixel invalide dans toutes les frames retenues
        self.img = np.where(invalid, 0.0, img)

        self.poni_file = poni_file
        # masque utilisateur (chemin fabio ou ndarray ; 1 = masqué) + pixels invalides
        user_mask = _mask_as_array(mask) if mask is not None else np.zeros(self.img.shape, dtype=bool)
        if user_mask.shape != self.img.shape:
            raise ValueError(f"Le masque {user_mask.shape} n'a pas la même forme que l'image {self.img.shape}.")
        self.mask = user_mask | invalid

        # load poni file if provided, and prepare pyFAI integrator
        if poni_file is not None:
            self.ai = load(poni_file)
            self.use_pyfai = True

            # ---- Correction de spline (distorsion géométrique) ----
            self.spline = spline
            if self.spline is not None:
                self.ai.detector.splinefile = self.spline
                if verbose:
                    print(f"  ✓ Spline appliquée au détecteur : '{self.spline}'")

        else:
            raise ValueError(
                "A PONI file is required for X-ray data. "
                "Please provide poni_file= when creating the processor."
            )

        # Load dark and flat correction images
        if dark is not None:
            if isinstance(dark, np.ndarray):
                self.dark, nframes_dark = dark, 1
            else:
                self.dark_img = fabio.open(dark)
                self.dark = self.dark_img.data
                nframes_dark = int(self.dark_img.header.get('nframes', 1))
            print(f"Dark image loaded: {dark if not isinstance(dark, np.ndarray) else 'array'} with {nframes_dark} frame(s).")
            diff = self.img - self.dark / nframes_dark
            print("Dark subtraction: min:", diff.min(), "  pixels négatifs:", (diff < 0).sum(), "/", diff.size)
        else:
            self.dark = None
        if flat is not None:
            if isinstance(flat, np.ndarray):
                self.flat = flat
            else:
                self.flat_img = fabio.open(flat)
                self.flat = self.flat_img.data
        else:
            self.flat = None
        self.polarization_factor = polarization_factor

        # ---- binning (img, mask, dark, flat, géométrie pyFAI) ----
        self.binning = int(binning)
        # versions pleine résolution, conservées pour construire le processeur de référence
        self._full = dict(mask=user_mask, dark=self.dark, flat=self.flat)
        if self.binning > 1:
            b = self.binning
            self.img, self.mask = _bin_image(self.img, b, mask=self.mask)
            if self.dark is not None:
                self.dark = _bin_image(self.dark, b)[0]
            if self.flat is not None:
                self.flat = _bin_image(self.flat, b)[0]
            # Détecteur régulier neuf à la bonne taille (pixel x b, forme de l'image binnée).
            # On ne passe pas par `detector.binning` : un détecteur à coins de pixels stockés
            # (NeXus, personnalisé) garde ses coins à pleine résolution et pyFAI plante
            # (« operands could not be broadcast together »). Hypothèse : pixels réguliers.
            old_det = self.ai.detector
            self.ai.detector = Detector(pixel1=old_det.pixel1 * b, pixel2=old_det.pixel2 * b,
                                        max_shape=self.img.shape, orientation=old_det.orientation)
            self.ai.reset()
            if verbose:
                print(f"Binning {b}x{b} : image {self.img.shape}, "
                      f"pixel {self.ai.detector.pixel1*1e6:.0f} x {self.ai.detector.pixel2*1e6:.0f} µm")

        # assign metadata for the selected entry (or mean of entries)
        if is_mean_entry:
            temp_entry = self.entries[0] # if mean, we assume that metadata are the same for all entries, so we can take the first one
            self.positions = self.positions[temp_entry]
            self.scanned_motors = self.scanned_motors[temp_entry]
            self.times = self.times[temp_entry]
            self.epoch = self.epoch[temp_entry]
            self.nb_frames = self.nb_frames[temp_entry]
        else:
            self.positions = self.positions[self.entry]
            self.scanned_motors = self.scanned_motors[self.entry]
            self.times = self.times[self.entry]
            self.epoch = self.epoch[self.entry]
            self.nb_frames = self.nb_frames[self.entry]
            self.samplename = self.samplename[self.entry]
            self.command = self.command[self.entry]
        self.filename = image_file

    # ------------------------------------------------------------------
    # Lecture normalisée des frames
    # ------------------------------------------------------------------
    def _load_frame(self, entry, i):
        """Frame `i` de `entry` en float32 : pixels invalides (Eiger : valeur max du
        dtype) -> NaN, puis normalisation par la dose (facteur dose_ref / dose_i,
        1 si normalize=False ou pico4 indisponible)."""
        raw = self.entries_data[entry][i]
        out = raw.astype(np.float32)
        if raw.dtype.kind in 'ui':
            out[raw == np.iinfo(raw.dtype).max] = np.nan
        out *= np.float32(self.get_scale(entry, i))
        return out

    @staticmethod
    def _nanmean(getter, indices):
        """Moyenne de `getter(i)` pour i dans `indices`, en ignorant les NaN.
        Renvoie (moyenne float64, nb de valeurs valides par pixel)."""
        total = count = None
        for i in indices:
            f = getter(i)
            ok = np.isfinite(f)
            if total is None:
                total = np.zeros(f.shape, dtype=np.float64)
                count = np.zeros(f.shape, dtype=np.int32)
            total += np.where(ok, f, 0.0)
            count += ok
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = total / count
        return mean, count

    def integrate(self, npt=2500, plot=False):
        """
        Azimuthally integrate the SAED pattern to a 1D I(q) profile.

        Beam centre recalibration is always performed with
        :func:`recalibrate_from_isocurve` using ``self.center`` as the
        initial estimate.  If *center* is provided it overwrites
        ``self.center`` and is used directly without re-running isocurve.

        Parameters
        ----------
        npt : int, optional
            Number of points in the output q profile. Default is 2500.
        polarization_factor : float, optional
            Polarization factor for the integration. Default is 0.99.
        plot : bool, optional
            If ``True``, display the integrated I(q) pattern. Default is ``False``.

        Returns
        -------
        q : ndarray
            Scattering vector in Å⁻¹.
        I : ndarray
            Azimuthally averaged intensity.
        """
        
        if self.use_pyfai:
            q, I = self.ai.integrate1d(
                self.img, npt, mask=self.mask, unit="q_A^-1",
                polarization_factor=self.polarization_factor,
                dark=self.dark, flat=self.flat,
            )
        else:
            pass

        if plot:
            plt.figure()
            plt.plot(q, I)
            plt.xlabel('q (Å$^{-1}$)')
            plt.ylabel('Intensity (a.u.)')
            #plt.title('Azimuthally Integrated SAED Pattern')
            plt.grid()
            plt.show()
        
        return q, I
    
    def plot(self,vmin=-4, vmax=0,cmap='jet',display_mask=False):
        plt.figure()
        if display_mask:
            
            # Create a copy of the image for display
            img_display = self.img.copy() / np.max(self.img)
            # Set masked pixels to NaN to display them in white
            img_display[self.mask.astype(bool)] = np.nan
            plt.imshow(img_display, cmap=cmap, norm=LogNorm(vmin=10**(vmin), vmax=10**(vmax)))
            # Set NaN color to white
            current_cmap = plt.get_cmap(cmap).copy()
            current_cmap.set_bad(color='white')
            plt.imshow(img_display, cmap=current_cmap, norm=LogNorm(vmin=10**(vmin), vmax=10**(vmax)))
            plt.plot(self.center[0], self.center[1], 'k+', markersize=8)
        else:            
            plt.imshow(self.img/np.max(self.img), cmap=cmap, norm=LogNorm(vmin=10**(vmin), vmax=10**(vmax)))
        

    def extract_xpdf(self,
                     ref_diffraction_image=None,
                     ref_poni_file=None,
                     composition='Au',
                     rmin=0.1,
                     rmax=50.0,
                     rstep=0.01,
                     outputfile=None,
                     interactive=True,
                     plot=False,
                     bgscale=1,
                     qmin=1.5,
                     qmax=24,
                     qmaxinst=24,
                     rpoly=1.4):
        """
        Extract the xPDF from the diffraction data (convenience wrapper).

        Creates a :class:`XRDProcessor` for the reference image if provided
        (assumed in identical experimetnal conditions), then calls :func:`extract_xpdf` with the appropriate arguments.

        Parameters
        ----------
        ref_diffraction_image : str, optional
            Path to the reference (background) diffraction image.
        ref_poni_file : str, optional
            Path to a PONI file for the reference image if it differs from
            the sample.
        composition : str, optional
            Chemical formula of the sample (e.g. ``'Au'``, ``'SiO2'``).
            Default is ``'Au'``.
        rmin, rmax, rstep : float, optional
            Real-space range and step for G(r) in Å.
        outputfile : str, optional
            Path for the output ``.gr`` file. Auto-generated if ``None``.
        interactive : bool, optional
            If ``True`` (default), open the interactive slider GUI.
        plot : bool, optional
            If ``True``, display plots in non-interactive mode.
        bgscale : float, optional
            Background scaling factor. Default is 1.
        qmin, qmax, qmaxinst : float, optional
            Q-range limits in Å⁻¹ for PDF computation.
        rpoly : float, optional
            Polynomial background degree control (PDFgetX3 convention).

        Returns
        -------
        results : PDFResultsReference or tuple
            Interactive mode: :class:`PDFResultsReference` supporting
            ``r, g = results`` unpacking.
            Non-interactive mode: ``(r, G)`` tuple of ndarrays.
        """
        ref_processor = None
        if ref_diffraction_image is not None:
            ref_processor = XRDProcessor(
                ref_diffraction_image,
                poni_file=ref_poni_file if ref_poni_file is not None else self.poni_file,
                mask=self._full['mask'],      # versions pleine résolution : le binning
                dark=self._full['dark'],      # est ré-appliqué par le processeur de réf.
                flat=self._full['flat'],
                spline=self.spline,
                polarization_factor=self.polarization_factor,
                normalize=self.normalize,
                integrated=self.integrated,
                dose_ref=self.dose_ref,       # MÊME échelle que l'échantillon (sinon bgscale faussé)
                binning=self.binning,
                verbose=False,
            )

        return extract_xpdf(
            sample_processor=self,
            ref_processor=ref_processor,
            composition=composition,
            rmin=rmin,
            rmax=rmax,
            rstep=rstep,
            outputfile=outputfile,
            interactive=interactive,
            plot=plot,
            bgscale=bgscale,
            qmin=qmin,
            qmax=qmax,
            qmaxinst=qmaxinst,
            rpoly=rpoly,
        )



# ------------------
# Standalone xPDF extraction function
# ------------------
def extract_xpdf(sample_processor,
                 ref_processor=None,
                 composition='Au',
                 rmin=0.1,
                 rmax=50.0,
                 rstep=0.01,
                 outputfile=None,
                 interactive=True,
                 plot=False,
                 bgscale=1,
                 qmin=1.5,
                 qmax=24,
                 qmaxinst=24,
                 rpoly=1.4):
    """
    Extract the X-ray Pair Distribution Function (xPDF) from diffraction data.

    Integrates each :class:`XRDProcessor` to a 1D I(q) profile, then calls
    :func:`~xpdfsuite.pdf_extraction.compute_xPDF`. In interactive mode an
    ipywidgets GUI is shown; in non-interactive mode G(r) is computed once
    and saved to a ``.gr`` file.

    Parameters
    ----------
    sample_processor : XRDProcessor
        Processor loaded with the sample diffraction image.
        Set ``sample_processor.initial_center`` before calling if needed.
    ref_processor : XRDProcessor, optional
        Processor loaded with the background/reference image.
        If ``None``, no background subtraction is performed.
    composition : str, optional
        Chemical formula of the sample (e.g. ``'Au'``, ``'Fe2O3'``).
        Default is ``'Au'``.
    rmin, rmax, rstep : float, optional
        Real-space range and step for G(r) in Å.
        Defaults: 0.1, 50.0, 0.01.
    outputfile : str, optional
        Path for the output ``.gr`` file.
        Auto-generated from the sample filename if ``None``.
    interactive : bool, optional
        If ``True`` (default), open the interactive slider GUI via
        :class:`PDFInteractive`.
    plot : bool, optional
        If ``True``, display G(r) and F(Q) in non-interactive mode.
    bgscale : float, optional
        Background scaling factor applied to the reference. Default is 1.
    qmin, qmax, qmaxinst : float, optional
        Q-range limits in Å⁻¹ used for the Fourier transform and polynomial
        background fitting.
    rpoly : float, optional
        Polynomial degree control (PDFgetX3 convention). Default is 1.4.

    Returns
    -------
    results : PDFResultsReference or tuple
        Interactive mode: :class:`PDFResultsReference` — supports
        ``r, g = results`` unpacking after slider adjustment.
        Non-interactive mode: ``(r, G)`` tuple of ndarrays.

    Examples
    --------
    >>> sample = XRDProcessor('sample.h5', poni_file='calib.poni')
    >>> sample.initial_center = (335, 275)
    >>> ref = XRDProcessor('ref.h5', poni_file='calib.poni')
    >>> results = extract_xpdf(sample, ref, composition='Au', interactive=False)
    >>> r, G = results
    """
    if ref_processor is not None:
        if (sample_processor.normalize and ref_processor.normalize
                and sample_processor.dose_ref != ref_processor.dose_ref):
            warnings.warn(
                f"dose_ref différent entre échantillon ({sample_processor.dose_ref}) et "
                f"référence ({ref_processor.dose_ref}) : les intensités ne sont pas à la même "
                "échelle, la soustraction du fond sera faussée. Créer les deux XRDProcessor "
                "avec le même dose_ref=...")
        if sample_processor.binning != ref_processor.binning:
            warnings.warn(
                f"binning différent entre échantillon ({sample_processor.binning}) et "
                f"référence ({ref_processor.binning}) : les grilles en q peuvent différer.")
    # Integrate sample
    q_sample, intensity_sample = sample_processor.integrate(plot=False)
    if qmaxinst is None:
        qmaxinst = q_sample.max()
    # Integrate reference if provided
    if ref_processor is not None:
        q_ref, intensity_ref = ref_processor.integrate(plot=False)
    else:
        q_ref, intensity_ref = None, None


    # Generate output filename if not provided
    #if outputfile is None:
    #    outputfile = sample_processor.filename.split('.')[0] + f'_{sample_processor.samplename}_{sample_processor.frame}.gr'
    
    if interactive:
        # Création de l'objet PDFInteractive avec la nouvelle interface
        pdf_interactive = PDFInteractive(
            sample_processor,
            ref_processor=ref_processor,
            composition=composition,
            rmin=rmin,
            rmax=rmax,
            rstep=rstep,
            xray=False,
            outputfile=outputfile
        )
        # Si une méthode d'export existe, l'appeler ici
        if hasattr(pdf_interactive, 'save_results'):
            pdf_interactive.save_results(outputfile)
        pdf_interactive.show()
        # Store the interactive object for access to results
        sample_processor.pdf_interactive = pdf_interactive
        # Return a reference to the results that will be updated by sliders
        return PDFResultsReference(pdf_interactive)
    else:
        print('Compute PDF with given parameters')
        r, G = compute_xPDF(
            q_sample,
            intensity_sample,
            composition,
            Iref=intensity_ref if ref_processor is not None else None,
            bgscale=bgscale,
            qmin=qmin,
            qmax=qmax,
            qmaxinst=qmaxinst,
            rmin=rmin,
            rmax=rmax,
            rstep=rstep,
            rpoly=rpoly,
            Lorch=True,
            plot=plot)
        
        # Generate header for .gr file
        header = '[DEFAULT]\n\nversion = xpdfsuite 1.0\n\n'
        header += '#input and output specifications\n'
        header += 'dataformat = q_A \n'
        header += f'inputfile = {sample_processor.filename}\n'
        header += f'backgroundfile = {ref_processor.filename if ref_processor is not None else "None"}\n'
        header += 'outputtype = gr\n\n'
        header += '#PDF calculation setup\n'
        header += 'mode = xrays\n'
        try:
            header += f'wavelength = {sample_processor.ai.wavelength:.4f}\n'
        except:
            header += 'wavelength = unknown\n'
        header += 'twothetazero = 0\n'
        header += f'composition={composition} \n'
        header += f'bgscale = {bgscale:.2f} \n'
        header += f'rpoly = {rpoly:.2f} \n'
        header += f'qmaxinst = {qmaxinst:.2f}\n'
        header += f'qmin = {qmin:.2f} \n'
        header += f'qmax = {qmax:.2f}  \n'
        header += f'rmin = {rmin:.2f} \n'
        header += f'rmax = {rmax:.2f} \n'
        header += f'rstep = {rstep:.2f}\n\n'
        header += '# End of config --------------------------------------------------------------\n'
        header += '#### start data\n\n'
        header += '#S 1 \n'
        header += '#L r(Å)  G(Å$^{-2}$)\n'
        
        # Write output file
        if outputfile is not None:
            with open(outputfile, 'w') as f:
                f.write(header)
                for ri, Gi in zip(r, G):
                    f.write(f'{ri:.4f}  {Gi:.6f}\n')
        
            print(f'PDF saved to {outputfile}')
        sample_processor.close()
        if ref_processor is not None:
            ref_processor.close()
        return r, G


# ------------------
# Results Reference Class
# ------------------
class PDFResultsReference:
    """
    Proxy object providing access to the most recent PDF results from interactive mode.

    Wraps a :class:`PDFInteractive` instance and supports tuple unpacking
    (``r, g = reference``) so that the same syntax works whether the
    extraction is interactive or not. Values reflect the **last slider
    state** — call ``r, g = results`` after adjusting the sliders.
    """
    
    def __init__(self, pdf_interactive):
        """
        Parameters
        ----------
        pdf_interactive : PDFInteractive
            The interactive GUI object holding the computed results.
        """
        self._pdf_interactive = pdf_interactive
    
    def __iter__(self):
        """
        Support tuple unpacking: ``r, g = reference``.

        Returns the latest r and G arrays computed by the interactive GUI.
        Prints a warning if no computation has been performed yet.
        """
        if self._pdf_interactive.last_r is None or self._pdf_interactive.last_G is None:
            print("⚠️ Aucune valeur disponible. Ajustez les paramètres avec les sliders pour générer r et G.")
            return iter([None, None])
        return iter([self._pdf_interactive.last_r, self._pdf_interactive.last_G])
    
    def __repr__(self):
        """String representation showing r-range and number of points."""
        if self._pdf_interactive.last_r is None:
            return "PDFResultsReference(no data yet - adjust sliders to compute)"
        return f"PDFResultsReference(r: {len(self._pdf_interactive.last_r)} points, " \
               f"r_range=[{self._pdf_interactive.last_r.min():.2f}, {self._pdf_interactive.last_r.max():.2f}] Å)"
    
    @property
    def r(self):
        """ndarray : Real-space distance axis in Å from the last computation."""
        return self._pdf_interactive.last_r
    
    @property
    def g(self):
        """ndarray : G(r) values in Å⁻² from the last computation."""
        return self._pdf_interactive.last_G


# ------------------
# Interactive GUI Class
# ------------------
class PDFInteractive:
    """
    Jupyter widget GUI for interactive xPDF parameter optimisation.

    Displays ipywidgets sliders for ``bgscale``, ``qmin``, ``qmax``,
    ``qmaxinst``, and ``rpoly``, recomputing G(r) in real time.
    Results can be exported to a ``.gr`` file via the Save button.

    Intended to be created by :func:`extract_xpdf` — not directly by users.
    """

    def __init__(self,
                 sample_processor,
                 ref_processor=None,
                 composition='Au',
                 rmin=0,
                 rmax=50,
                 rstep=0.01,
                 xray: bool = False,
                 outputfile: str = './pdf_results.csv'):
        """
        Parameters
        ----------
        sample_processor : XRDProcessor
            Processor for the sample diffraction data.
        ref_processor : XRDProcessor, optional
            Processor for the background/reference image. Default is ``None``.
        composition : str, optional
            Chemical formula of the sample. Default is ``'Au'``.
        rmin, rmax, rstep : float, optional
            Real-space range and step for G(r) in Å.
        xray : bool, optional
            If ``True``, use X-ray scattering factors. Default is ``False``.
        outputfile : str, optional
            Default path for the Save button output. Default is
            ``'./pdf_results.csv'``.
        """
        import ipywidgets as widgets
        from IPython.display import display

        self.widgets = widgets
        self.display = display

        print('Slide cursors to ajdust parameters values. Click "Save" to export results.')

        # Stocker les processeurs pour accès ultérieur
        self.sample_processor = sample_processor
        self.ref_processor = ref_processor
        self.composition = composition

        # Intégration des données (sample et ref)
        q, Iexp = sample_processor.integrate(plot=False)
        if ref_processor is not None:
            _, Iref = ref_processor.integrate(plot=False)
        else:
            Iref = None

        # Métadonnées utiles
        self.wavelength = getattr(sample_processor, 'wavelength', None)
        self.camera = getattr(sample_processor, 'camera_title', None)
        self.sample_diffraction_image = getattr(sample_processor, 'dm4_file', None)
        self.ref_diffraction_image = getattr(ref_processor, 'dm4_file', None) if ref_processor is not None else None

        # PDF config
        self.xray = xray
        self.pdf_config = dict(
            q=q, Iexp=Iexp, Iref=Iref, composition=composition,
            rmin=rmin, rmax=rmax, rstep=rstep,
        )

        self.last_r = None
        self.last_G = None

        # Create parameter control sliders
        self.bgscale_slider = self.widgets.FloatSlider(
            value=1, min=0, max=2, step=0.01, 
            description="bgscale", readout_format=".2f"
        )
        self.qmin_slider = self.widgets.FloatSlider(
            value=1.5, min=np.min(q), max=min(24,np.max(q)), step=0.01,
            description="qmin", readout_format=".2f"
        )
        self.qmax_slider = self.widgets.FloatSlider(
            value=min(24,np.max(q)), min=np.min(q), max=np.max(q), step=0.01,
            description="qmax", readout_format=".2f"
        )
        self.qmaxinst_slider = self.widgets.FloatSlider(
            value=min(24,np.max(q)), min=np.min(q), max=np.max(q), step=0.01,
            description="qmaxinst", readout_format=".2f"
        )
        self.rpoly_slider = self.widgets.FloatSlider(
            value=1.4, min=0.1, max=2.5, step=0.01,
            description="rpoly", readout_format=".2f"
        )
        
        self.lorch_checkbox = self.widgets.Checkbox(
            value=True,
            description="apply Lorch window correction to eliminate termination ripples",
            indent=False)

        # Save button for exporting results
        self.save_button = self.widgets.Button(description="💾 Save", button_style="success")
        self.save_button.on_click(lambda b: self.save_results(b, outputfile))

        # Organize widgets in vje veux quelque xhiose de plus simple. Je vais me débrouillerertical layout
        self.sliders = self.widgets.VBox([
            self.bgscale_slider,
            self.qmin_slider,
            self.qmax_slider,
            self.qmaxinst_slider,
            self.rpoly_slider,
            self.lorch_checkbox,
            self.save_button])

        # Output area for plots
        self.plot_output = self.widgets.Output()

        # Link sliders to update function for real-time feedback
        self.widgets.interactive_output(self.update_plot, {
            "bgscale": self.bgscale_slider,
            "qmin": self.qmin_slider,
            "qmax": self.qmax_slider,
            "qmaxinst": self.qmaxinst_slider,
            "rpoly": self.rpoly_slider,
            "lorch": self.lorch_checkbox})

    def update_plot(self, bgscale, qmin, qmax, qmaxinst, rpoly, lorch):
        """
        Recompute G(r) and refresh the output plot.

        Called automatically by ``ipywidgets.interactive_output`` whenever
        a slider value changes. Stores the result in ``self.last_r`` and
        ``self.last_G``.

        Parameters
        ----------
        bgscale : float
            Background scaling factor.
        qmin, qmax, qmaxinst : float
            Q-range limits in Å⁻¹.
        rpoly : float
            Polynomial degree control parameter.
        lorch : bool
            Whether to apply the Lorch modification function.
        """
        with self.plot_output:
            self.plot_output.clear_output(wait=True)
            # Recompute PDF with new parameters
            r, G = compute_xPDF(
                **self.pdf_config,
                bgscale=bgscale, qmin=qmin, qmax=qmax,
                qmaxinst=qmaxinst, rpoly=rpoly, plot=True, Lorch=lorch)
            # Store results for potential saving
            self.last_r, self.last_G = r, G

    def save_results(self, b, outputfile='./pdf_results.gr'):
        """
        Save the last computed G(r) to a ``.gr`` text file.

        The file format is compatible with PDFgetX3 / PDFBatchAnalysis,
        with a structured header containing all computation parameters.

        Parameters
        ----------
        b : widget button event
            Unused; required by the ipywidgets callback signature.
        outputfile : str, optional
            Output file path. Default is ``'./pdf_results.gr'``.
        """
        if self.last_r is None or self.last_G is None:
            print("⚠️ Aucun résultat à sauvegarder (génère d'abord un plot).")
            return

        # make header similar to pdfgetx3 for further compatibility with PDFBatchANalayis
        # header should have same architecture as .gr files from pdfgetx3 for compatibility with PDFBatchAnalysis
        header  = '[DEFAULT]\n\nversion = xpdfsuite 1.0\n\n'
        header += '# input and output specifications\n'
        header +=f'camera = {self.camera} \n'
        header +=f'inputfile = {self.sample_diffraction_image}\n'
        header +=f'backgroundfile = {self.ref_diffraction_image}\n'
        header += 'outputtype = gr\n\n'
        header += '#PDF calculation setup\n'
        header += 'mode = xrays\n'        
        header +=f'wavelength = {self.sample_processor.ai.wavelength:.4f}\n'
        header += 'twothetazero = 0\n'        
        header +=f'composition={self.composition} \n'
        header +=f'bgscale = {1:.2f} \n'
        header +=f'rpoly = {1.4} \n'
        header +=f'qmaxinst = {self.qmaxinst_slider.value:.2f}\n'
        header +=f'qmin = {self.qmin_slider.value:.2f} \n'
        header +=f'qmax = {self.qmax_slider.value:.2f}  \n'
        header +=f'rmin = {0:.2f} \n'
        header +=f'rmax = {50:.2f} \n'
        header +=f'rstep = {0.01:.2f}\n\n'
        header += '# End of config --------------------------------------------------------------\n#### start data\n\n'
        header += '#S 1 \n'
        header += '#L r(Å)  G(Å$^{-2}$)'

        np.savetxt(outputfile, np.column_stack((self.last_r, self.last_G)),header=header,delimiter=' ',comments='')
        print(f'PDF saved to {outputfile}')
        

    def show(self):
        """
        Render and display the interactive GUI in a Jupyter notebook.

        Computes G(r) with the current slider values before displaying
        the interface, so that ``last_r`` and ``last_G`` are immediately
        available for tuple unpacking.
        """
        # Generate initial plot with default parameter values BEFORE displaying UI
        # This ensures last_r and last_G are immediately available for unpacking
        self.update_plot(
            self.bgscale_slider.value, self.qmin_slider.value,
            self.qmax_slider.value, self.qmaxinst_slider.value,
            self.rpoly_slider.value, self.lorch_checkbox.value
        )
        
        ui = self.widgets.HBox([self.sliders, self.plot_output])
        self.display(ui)