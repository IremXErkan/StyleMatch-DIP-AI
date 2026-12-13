"""Classical texture features that describe the pattern of a garment.

Four families of features are computed, all of them **only inside the garment
mask**:

* LBP    local binary pattern histograms (uniform patterns, radii 1, 2, 3)
* GLCM   gray-level co-occurrence statistics: contrast, homogeneity, energy,
         correlation (distances 1, 2, 4; angles 0, 45, 90, 135 degrees)
* Gabor  mean response amplitude of a 4 orientations x 3 frequencies bank
* FFT    strength, frequency and direction of the dominant spectral peaks,
         which separate periodic patterns (stripes, checks, dots) from the rest

``texture_features`` returns all of them as one fixed-length vector plus a
dict with the named parts, for any image size.

Preparation (shared by all families, see ``prepare_texture_crop``):

1. The image is reduced to one *texture channel*: the projection of each
   garment pixel's LAB color on the first principal component of the garment's
   LAB colors. A plain gray conversion loses patterns whose colors differ in
   hue but not in lightness (red on green); the principal axis is the color
   direction in which the garment varies most, so it keeps them. The sign is
   chosen so that the channel increases with lightness, which keeps LBP codes
   comparable between garments. The channel is centred on the garment mean, so
   the garment's own color does not enter the texture features (that is the
   job of ``stylematch.analysis.color``), but the pattern contrast does: a solid
   garment gives a flat channel instead of amplified sensor noise.
2. Every pixel outside the mask is set to the garment mean (0 after centring)
   **before** any resizing or filtering, so the background can never leak into
   a feature, whatever its color or texture.
3. The mask's bounding box is padded to a square (so the pattern is not
   stretched and directions are kept) and resized to ``CROP_SIZE`` x
   ``CROP_SIZE``. All frequencies are therefore relative to the garment size,
   which makes the features independent of the photo resolution and of the
   distance to the camera. Garment pixels that were blended with the outside
   during resizing are dropped from the mask.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, peak_local_max
from skimage.filters import gabor_kernel

# ---------------------------------------------------------------------------
# Parameters (each one is explained where it is used)
# ---------------------------------------------------------------------------

CROP_SIZE = 128
"""Side of the square garment crop. 128 px keeps the finest synthetic and real
patterns (stripe periods down to about 5 px after resizing) above the Nyquist
limit, gives a 64-bin radial frequency axis for the FFT, and keeps one garment
under about 20 ms."""

LBP_RADII = (1, 2, 3)
"""LBP radii in pixels, each with ``8 * r`` sampling points (Ojala et al. 2002):
radius 1 sees fabric grain and edges, radius 3 sees small motifs."""

GLCM_DISTANCES = (1, 2, 4)
GLCM_ANGLES_DEG = (0, 45, 90, 135)
GLCM_LEVELS = 32
"""The texture channel is quantised into 32 gray levels of 8 units each (8-bit
LAB scale) around the garment mean. A fixed bin width (instead of stretching
each garment to its own min-max) keeps a solid garment in one or two levels,
so its noise is not mistaken for texture; 32 levels still cover the full
range of a black-and-white stripe."""
GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation")

GABOR_FREQUENCIES = (0.0625, 0.125, 0.25)
"""Cycles per pixel in the 128 px crop, one octave apart: periods of 16, 8 and
4 px, i.e. about 1/8, 1/16 and 1/32 of the garment width. This spans the
stripe, check and dot sizes found on garments; coarser structure is left to
the FFT features. The bandwidth is one octave (the usual choice for a bank
with octave spacing, so neighbouring filters just overlap)."""
GABOR_ORIENTATIONS_DEG = (0, 45, 90, 135)
GABOR_BANDWIDTH = 1.0

FFT_MIN_RADIUS = 3
"""Frequencies below 3 cycles per crop (periods longer than a third of the
garment) are ignored: they describe the garment outline and shading, not the
pattern."""
FFT_N_PEAKS = 8
"""Number of spectral peaks examined; a check or dot lattice has at most a few
strong peaks in the half plane (fundamentals and the first diagonals)."""
FFT_PEAK_SHARE = 0.25
"""A peak counts as a *significant* direction when it holds at least 25% of
the power of the strongest peak."""
FFT_DIRECTION_TOL_DEG = 15.0
"""Two peaks within 15 degrees are the same direction (harmonics of one stripe
set lie on one line through the origin)."""
FFT_RADIAL_BANDS = ((3, 8), (8, 16), (16, 32), (32, 64))
"""Octave bands of radial frequency (cycles per crop) for the energy profile."""
FFT_ANGLE_BINS = 12


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------

def texture_channel(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Centred projection of LAB colors on their first principal axis, 0 outside the mask.

    See the module docstring for why the principal axis is used. Units are
    8-bit LAB units, so a black-to-white edge is about 255.
    """
    inside = mask > 0
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    pixels = lab[inside]
    mean = pixels.mean(axis=0)
    centred = pixels - mean
    cov = centred.T @ centred / max(1, len(centred) - 1)
    values, vectors = np.linalg.eigh(cov)
    axis = vectors[:, -1] if values[-1] > 1e-6 else np.array([1.0, 0.0, 0.0])
    if axis[0] < 0 or (axis[0] == 0 and axis.sum() < 0):
        axis = -axis
    channel = np.zeros(mask.shape, np.float32)
    channel[inside] = centred @ axis.astype(np.float32)
    return channel


def prepare_texture_crop(image_bgr: np.ndarray, mask: np.ndarray,
                         size: int = CROP_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """The garment's texture channel as a ``size`` x ``size`` crop, plus its mask.

    Returns ``(channel float32, mask bool)``; the channel is 0 outside the mask.
    """
    if mask.shape[:2] != image_bgr.shape[:2]:
        raise ValueError("mask and image must have the same height and width")
    if not np.any(mask > 0):
        raise ValueError("the garment mask is empty")
    channel = texture_channel(image_bgr, mask)
    m = (mask > 0).astype(np.float32)

    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = max(y1 - y0, x1 - x0)
    sq_c = np.zeros((side, side), np.float32)
    sq_m = np.zeros((side, side), np.float32)
    oy, ox = (side - (y1 - y0)) // 2, (side - (x1 - x0)) // 2
    sq_c[oy:oy + y1 - y0, ox:ox + x1 - x0] = channel[y0:y1, x0:x1]
    sq_m[oy:oy + y1 - y0, ox:ox + x1 - x0] = m[y0:y1, x0:x1]

    interp = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    crop = cv2.resize(sq_c, (size, size), interpolation=interp)
    crop_m = cv2.resize(sq_m, (size, size), interpolation=interp)
    keep = crop_m > 0.999                   # only pixels made of garment alone
    if keep.sum() < 0.05 * size * size:     # very thin garment: be less strict
        keep = crop_m > 0.5
    crop[~keep] = 0.0
    return crop, keep


def _to_uint8(channel: np.ndarray) -> np.ndarray:
    """Channel (centred, 8-bit LAB units) shifted to 0..255 and rounded.

    Integer values make LBP well defined on flat areas (equal neighbours
    compare as equal instead of by rounding noise).
    """
    return np.clip(np.round(channel + 128.0), 0, 255).astype(np.uint8)


def _erode(mask: np.ndarray, radius: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    eroded = cv2.erode(mask.astype(np.uint8), k) > 0
    return eroded if eroded.sum() >= 50 else mask


# ---------------------------------------------------------------------------
# LBP
# ---------------------------------------------------------------------------

def lbp_histograms(channel: np.ndarray, mask: np.ndarray,
                   radii: tuple[int, ...] = LBP_RADII) -> dict[int, np.ndarray]:
    """Normalised uniform-LBP histograms, one per radius, over the garment.

    Uses ``P = 8 r`` neighbours and the rotation-invariant uniform mapping
    (``method="uniform"``), which gives ``P + 2`` bins: ``P + 1`` uniform codes
    (edges, corners, spots, flat areas at every angle) and one bin for all
    non-uniform codes. Rotation invariance matters because a garment can be
    photographed at any angle. Only pixels whose whole circle of neighbours
    lies inside the mask (the mask eroded by ``r``) are counted.

    Known limitation: LBP compares signs only, not the size of the difference,
    so on plain fabric it encodes sensor noise. On the synthetic solid
    garments (noise sigma 3) about half of the pixels fall in the
    non-uniform bin. The other feature families separate solid garments
    clearly, so this is left as is for now and should be checked again on
    real photos and on Fashionpedia.
    """
    img = _to_uint8(channel)
    out = {}
    for r in radii:
        p = 8 * r
        codes = local_binary_pattern(img, p, r, method="uniform")
        inside = _erode(mask, r)
        hist = np.bincount(codes[inside].astype(np.int64), minlength=p + 2)[:p + 2]
        out[r] = (hist / max(1, hist.sum())).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# GLCM
# ---------------------------------------------------------------------------

def glcm_properties(channel: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """GLCM properties per distance and angle, from pixel pairs inside the mask.

    Pixels outside the mask get an extra gray level 0 which is removed from
    the co-occurrence matrix before normalising, so only pairs with both
    pixels on the garment are counted. The matrix is symmetric (a pair and its
    reverse count the same, the standard choice for texture). Returns
    ``{prop: array (len(GLCM_DISTANCES), len(GLCM_ANGLES_DEG))}``.
    """
    bin_width = 256.0 / GLCM_LEVELS
    q = np.clip(np.floor(_to_uint8(channel) / bin_width), 0, GLCM_LEVELS - 1).astype(np.uint8) + 1
    q[~mask] = 0
    angles = [np.deg2rad(a) for a in GLCM_ANGLES_DEG]
    glcm = graycomatrix(q, GLCM_DISTANCES, angles, levels=GLCM_LEVELS + 1,
                        symmetric=True, normed=False).astype(np.float64)
    glcm = glcm[1:, 1:]
    totals = glcm.sum(axis=(0, 1), keepdims=True)
    glcm = np.divide(glcm, totals, out=np.zeros_like(glcm), where=totals > 0)
    return {p: np.nan_to_num(graycoprops(glcm, p), nan=1.0) for p in GLCM_PROPS}


def glcm_features(channel: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean and range over the four angles of each property at each distance.

    Following Haralick, the angle mean is a rotation-invariant summary and the
    range (max - min) measures how directional the texture is (high for
    stripes, near 0 for dots and solid). Order: for each property, for each
    distance, ``[mean, range]`` - 4 x 3 x 2 = 24 values.
    """
    props = glcm_properties(channel, mask)
    feats = []
    for p in GLCM_PROPS:
        for d in range(len(GLCM_DISTANCES)):
            row = props[p][d]
            feats += [row.mean(), row.max() - row.min()]
    return np.array(feats, np.float32)


# ---------------------------------------------------------------------------
# Gabor
# ---------------------------------------------------------------------------

def gabor_responses(channel: np.ndarray, mask: np.ndarray | None = None,
                    ) -> dict[tuple[float, int], np.ndarray]:
    """Amplitude images of the Gabor bank, ``{(frequency, orientation_deg): amplitude}``.

    Complex kernels from ``skimage.filters.gabor_kernel`` with a one-octave
    bandwidth; the amplitude ``|real + i imag|`` responds to the pattern
    regardless of its phase (where exactly the stripes fall). The image is
    zero-padded, and since the channel is 0 outside the mask the filters only
    see garment pixels.
    """
    out = {}
    for f in GABOR_FREQUENCIES:
        for o in GABOR_ORIENTATIONS_DEG:
            k = gabor_kernel(f, theta=np.deg2rad(o), bandwidth=GABOR_BANDWIDTH)
            re = cv2.filter2D(channel, cv2.CV_32F, np.real(k).astype(np.float32),
                              borderType=cv2.BORDER_CONSTANT)
            im = cv2.filter2D(channel, cv2.CV_32F, np.imag(k).astype(np.float32),
                              borderType=cv2.BORDER_CONSTANT)
            amp = np.sqrt(re ** 2 + im ** 2)
            if mask is not None:
                amp[~mask] = 0.0
            out[(f, o)] = amp
    return out


def gabor_features(channel: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean amplitude inside the mask per filter, rotation-normalised, plus anisotropy.

    * 12 values ``log(1 + mean amplitude)``, frequency-major. The orientation
      axis is rolled so that the orientation with the largest total response
      comes first: a striped shirt photographed at 0 or 90 degrees then gives
      the same vector. The log compresses the large range between solid and
      high-contrast garments.
    * 3 values, one per frequency: ``(max - min) / (max + min)`` over the
      orientations, near 1 for stripes (one direction), lower for checks and
      near 0 for dots and solid garments.
    """
    resp = gabor_responses(channel, mask)
    energy = np.array([[resp[(f, o)][mask].mean() for o in GABOR_ORIENTATIONS_DEG]
                       for f in GABOR_FREQUENCIES], np.float64)
    shift = int(np.argmax(energy.sum(axis=0)))
    rolled = np.roll(energy, -shift, axis=1)
    aniso = (energy.max(1) - energy.min(1)) / np.maximum(energy.max(1) + energy.min(1), 1e-9)
    return np.concatenate([np.log1p(rolled).ravel(), aniso]).astype(np.float32)


# ---------------------------------------------------------------------------
# FFT
# ---------------------------------------------------------------------------

def power_spectrum(channel: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Centred power spectrum of the garment, normalised per garment pixel.

    By Parseval's theorem the values then sum to the mean squared (windowed)
    channel value, so the total is a variance in 8-bit LAB units squared.

    The channel is multiplied by a soft version of the mask (the mask blurred
    with a Gaussian of sigma 2 px, kept at 0 outside) so the garment outline
    does not add sharp-edge leakage across the spectrum. Index ``[N/2, N/2]``
    is the zero frequency.
    """
    m = mask.astype(np.float32)
    window = cv2.GaussianBlur(m, (0, 0), 2.0) * m
    spec = np.fft.fftshift(np.fft.fft2(channel * window))
    norm = channel.size * max(1.0, float((window ** 2).sum()))
    return (np.abs(spec) ** 2 / norm).astype(np.float64)


@dataclass
class SpectralPeak:
    strength: float        # share of the total (non-DC) power in the 3x3 neighbourhood
    frequency: float       # cycles per pixel of the crop
    direction: float       # degrees in [0, 180): direction of the intensity variation


def _half_plane(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    ky, kx = yy - c, xx - c
    radius = np.hypot(kx, ky)
    keep = ((ky > 0) | ((ky == 0) & (kx > 0))) & (radius >= FFT_MIN_RADIUS) & (radius <= c)
    return keep, radius, np.degrees(np.arctan2(ky, kx)) % 180.0


def spectral_peaks(power: np.ndarray) -> tuple[list[SpectralPeak], float]:
    """The strongest peaks of the spectrum and the total pattern power.

    Only the upper half plane is searched (the spectrum of a real image is
    point-symmetric) and only between ``FFT_MIN_RADIUS`` and Nyquist. A peak's
    strength is the power in its 3x3 neighbourhood (a peak spreads a little
    because the garment is not a whole number of periods) divided by the total
    power in the same region. Returns ``(peaks strongest first, total power)``.
    """
    n = power.shape[0]
    keep, radius, angle = _half_plane(n)
    p = np.where(keep, power, 0.0)
    total = float(p.sum())
    if total <= 0:
        return [], 0.0
    coords = peak_local_max(p, min_distance=2, num_peaks=FFT_N_PEAKS, exclude_border=False)
    padded = np.pad(p, 1)
    peaks = []
    for y, x in coords:
        if p[y, x] <= 0:
            continue
        strength = float(padded[y:y + 3, x:x + 3].sum()) / total
        peaks.append(SpectralPeak(strength, float(radius[y, x] / n), float(angle[y, x])))
    peaks.sort(key=lambda pk: -pk.strength)
    return peaks, total


def _angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def fft_features(channel: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Periodicity features from the power spectrum (12 values) and a readable summary.

    Stripes put most of their power in a few peaks on one line through the
    origin (the fundamental and its harmonics), checks on two perpendicular
    lines, dot lattices on two or more lines; solid, floral and printed
    garments spread their power. The values are:

    0   ``log10`` of the total pattern power per pixel (overall contrast)
    1   strength of the strongest peak (share of the total power)
    2   summed strength of the ``FFT_N_PEAKS`` strongest peaks
    3   frequency of the strongest peak (cycles per pixel of the crop)
    4   strength of the strongest peak in a *different* direction
        (more than ``FFT_DIRECTION_TOL_DEG`` away), 0 if there is none
    5   angle between those two directions (0-90 degrees): about 90 for a
        check, 60 or 90 for a dot lattice
    6   number of distinct directions among the significant peaks
    7-10  share of the power in each radial band of ``FFT_RADIAL_BANDS``
    11  orientation concentration: power in the strongest of
        ``FFT_ANGLE_BINS`` angular sectors divided by the mean sector power
        (1 = isotropic, up to 12 = a single direction)

    The absolute direction of the strongest peak depends on how the garment
    was photographed, so it is not part of the vector; it is returned in the
    summary dict with the peaks themselves.
    """
    power = power_spectrum(channel, mask)
    peaks, total = spectral_peaks(power)
    n = power.shape[0]
    keep, radius, angle = _half_plane(n)

    feats = np.zeros(12, np.float32)
    feats[0] = np.log10(1e-6 + total)
    summary = {"peaks": peaks, "direction": None, "frequency": None}
    if peaks:
        top = peaks[0]
        feats[1] = top.strength
        feats[2] = sum(pk.strength for pk in peaks)
        feats[3] = top.frequency
        other = next((pk for pk in peaks[1:]
                      if _angle_diff(pk.direction, top.direction) > FFT_DIRECTION_TOL_DEG), None)
        if other is not None:
            feats[4] = other.strength
            feats[5] = _angle_diff(other.direction, top.direction)
        directions: list[float] = []
        for pk in peaks:
            if pk.strength >= FFT_PEAK_SHARE * top.strength and all(
                    _angle_diff(pk.direction, d) > FFT_DIRECTION_TOL_DEG for d in directions):
                directions.append(pk.direction)
        feats[6] = len(directions)
        summary.update(direction=top.direction, frequency=top.frequency)
    if total > 0:
        p = np.where(keep, power, 0.0)
        for i, (lo, hi) in enumerate(FFT_RADIAL_BANDS):
            feats[7 + i] = p[(radius >= lo) & (radius < hi)].sum() / total
        sector = np.minimum((angle / (180.0 / FFT_ANGLE_BINS)).astype(int), FFT_ANGLE_BINS - 1)
        sectors = np.bincount(sector[keep], weights=p[keep], minlength=FFT_ANGLE_BINS)
        feats[11] = sectors.max() / max(sectors.mean(), 1e-12)
    return feats, summary


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------

FFT_NAMES = ("log_power", "peak1_strength", "peaks_strength", "peak1_frequency",
             "peak2_strength", "peak_angle", "n_directions",
             "band_3_8", "band_8_16", "band_16_32", "band_32_64", "orientation_concentration")


def feature_names() -> list[str]:
    """Names of the entries of ``TextureFeatures.vector``, in order."""
    names = []
    for r in LBP_RADII:
        names += [f"lbp_r{r}_{i}" for i in range(8 * r + 2)]
    for p in GLCM_PROPS:
        for d in GLCM_DISTANCES:
            names += [f"glcm_{p}_d{d}_mean", f"glcm_{p}_d{d}_range"]
    for f in GABOR_FREQUENCIES:
        names += [f"gabor_f{f:g}_o{i}" for i in range(len(GABOR_ORIENTATIONS_DEG))]
    names += [f"gabor_f{f:g}_anisotropy" for f in GABOR_FREQUENCIES]
    names += [f"fft_{n}" for n in FFT_NAMES]
    return names


FEATURE_LENGTH = len(feature_names())


@dataclass
class TextureFeatures:
    vector: np.ndarray                          # float32, length FEATURE_LENGTH
    parts: dict[str, np.ndarray]                # "lbp", "glcm", "gabor", "fft"
    names: list[str] = field(default_factory=feature_names)
    fft_summary: dict = field(default_factory=dict)   # peaks, dominant direction/frequency


def texture_features(image_bgr: np.ndarray, mask: np.ndarray | None = None,
                     seg_method: str = "grabcut") -> TextureFeatures:
    """All texture features of the garment in ``image_bgr``.

    ``mask`` is a garment mask (255 or True = garment) as returned by
    ``stylematch.preprocessing.segmentation``; without one the image is
    segmented with ``seg_method``. Works on any image size: the garment is
    cropped and resized to ``CROP_SIZE`` first (see the module docstring).

    The vector has ``FEATURE_LENGTH`` entries in the order of
    ``feature_names()``: LBP (10 + 18 + 26), GLCM (24), Gabor (15), FFT (12).
    """
    if mask is None:
        from stylematch.preprocessing.segmentation import segment
        mask = segment(image_bgr, seg_method)
    channel, m = prepare_texture_crop(image_bgr, mask)
    lbp = np.concatenate(list(lbp_histograms(channel, m).values()))
    glcm = glcm_features(channel, m)
    gabor = gabor_features(channel, m)
    fft, summary = fft_features(channel, m)
    parts = {"lbp": lbp, "glcm": glcm, "gabor": gabor, "fft": fft}
    vector = np.concatenate(list(parts.values())).astype(np.float32)
    return TextureFeatures(vector, parts, feature_names(), summary)
