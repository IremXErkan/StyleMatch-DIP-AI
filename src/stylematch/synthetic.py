"""Synthetic garments with known ground truth, for tests, experiments and demos.

The garments are flat T-shirt-like polygons on a plain background, so the true
mask and the true colors are known exactly. A little Gaussian noise can be added
so the color clusters are not perfectly flat, as in real fabric photos.
"""

from __future__ import annotations

import cv2
import numpy as np

_SHIRT_POLYGON = np.array([[60, 30], [140, 30], [180, 70], [155, 90], [145, 80],
                           [145, 175], [55, 175], [55, 80], [45, 90], [20, 70]])

# Garment colors in BGR. The names are what ``name_color`` returns for them.
SOLID_COLORS = {
    "red": (40, 40, 200),
    "navy": (90, 40, 25),
    "black": (25, 25, 25),
    "white": (245, 245, 245),
    "beige": (160, 200, 225),
    "green": (60, 140, 50),
}
BLUE = (160, 90, 40)
BACKGROUND = (215, 215, 215)


def make_shirt(color_bgr=(40, 40, 200), bg_bgr=(235, 235, 235), size=200):
    """A T-shirt-like polygon on a plain background, plus its true mask."""
    img = np.full((size, size, 3), bg_bgr, np.uint8)
    pts = (_SHIRT_POLYGON * (size / 200)).astype(np.int32)
    mask = np.zeros((size, size), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    img[mask > 0] = color_bgr
    return img, mask


def make_striped_shirt(color_bgr=BLUE, stripe_bgr=(240, 240, 240),
                       bg_bgr=BACKGROUND, size=200, period=24, stripe_width=8):
    """Horizontal stripes: ``stripe_width`` rows of ``stripe_bgr`` every ``period`` rows."""
    img, mask = make_shirt(color_bgr, bg_bgr, size)
    rows = (np.arange(size) % period) < stripe_width
    stripes = np.zeros_like(mask, dtype=bool)
    stripes[rows] = True
    img[stripes & (mask > 0)] = stripe_bgr
    return img, mask


def make_two_tone_shirt(top_bgr, bottom_bgr, bg_bgr=BACKGROUND, size=200, split=0.55):
    """Upper part in ``top_bgr``, lower part in ``bottom_bgr``."""
    img, mask = make_shirt(top_bgr, bg_bgr, size)
    lower = np.zeros_like(mask, dtype=bool)
    lower[int(size * split):] = True
    img[lower & (mask > 0)] = bottom_bgr
    return img, mask


def add_fabric_noise(image_bgr: np.ndarray, sigma: float = 3.0, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, sigma, image_bgr.shape)
    return np.clip(image_bgr.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def make_background(kind: str, size: int | tuple[int, int] = 200, seed: int = 0) -> np.ndarray:
    """A plain or lightly textured background image (BGR) of the given kind.

    ``size`` is an int (square) or ``(height, width)``.

    ``gray``    neutral wall, the only kind that is a fair "gray card"
    ``beige``   warm off-white wall or bed sheet
    ``wood``    warm brown floor with a soft grain
    ``fabric``  saturated teal fabric with a fine weave
    """
    if kind not in BACKGROUND_COLORS:
        raise ValueError(f"Unknown background '{kind}', choose from {list(BACKGROUND_COLORS)}")
    h, w = (size, size) if isinstance(size, int) else size
    base = np.array(BACKGROUND_COLORS[kind], np.float32)
    img = np.ones((h, w, 3), np.float32) * base
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "wood":
        rng = np.random.default_rng(seed)
        phase = rng.uniform(0, 2 * np.pi)
        grain = 0.12 * np.sin(xx / h * 40 + 3 * np.sin(yy / h * 5 + phase))
        img *= (1.0 + grain)[..., None]
    elif kind == "fabric":
        weave = np.where((xx.astype(int) // 2 + yy.astype(int) // 2) % 2 == 0, 1.05, 0.95)
        img *= weave[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


BACKGROUND_COLORS = {
    "gray": BACKGROUND,
    "beige": (185, 215, 232),
    "wood": (60, 105, 160),
    "fabric": (150, 128, 0),
}

PAPER_BGR = (245, 245, 245)     # white printer paper, before any lighting change


def scene_shape(size: int) -> tuple[int, int]:
    """Synthetic scenes are 3:4 landscape: the garment fills the left square."""
    return size, round(size * 4 / 3)


def paper_patch_mask(height: int, width: int, angle: float = 4.0) -> np.ndarray:
    """Mask of the white paper sheet in the bottom-right corner of a scene.

    An A4-like rectangle (aspect 1:1.41), slightly rotated as a real sheet would
    be, covering about 8% of the image and never touching the garment.
    """
    pw = 0.21 * width
    ph = pw * 1.41
    center = (width - 0.12 * width, height - 0.06 * height - ph / 2)
    box = cv2.boxPoints((center, (pw, ph), angle)).astype(np.int32)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [box], 255)
    return mask


def add_paper_patch(image_bgr: np.ndarray, color_bgr=PAPER_BGR,
                    angle: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Paint the paper sheet onto ``image_bgr``; returns ``(image, patch_mask)``."""
    out = image_bgr.copy()
    mask = paper_patch_mask(*image_bgr.shape[:2], angle=angle)
    out[mask > 0] = color_bgr
    return out, mask


def _base_garments(size: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    base: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, bgr in SOLID_COLORS.items():
        base[f"solid_{name}"] = make_shirt(bgr, BACKGROUND, size)
    base["striped_blue"] = make_striped_shirt(BLUE, (240, 240, 240), size=size)
    base["striped_black"] = make_striped_shirt(SOLID_COLORS["black"], (240, 240, 240),
                                               size=size)
    base["two_tone_red_navy"] = make_two_tone_shirt(SOLID_COLORS["red"],
                                                    SOLID_COLORS["navy"], size=size)
    base["two_tone_beige_green"] = make_two_tone_shirt(SOLID_COLORS["beige"],
                                                       SOLID_COLORS["green"], size=size)
    return base


GARMENT_NAMES = tuple(_base_garments(20))


def synthetic_garments(size: int = 240, noise_sigma: float = 0.0, seed: int = 42,
                       backgrounds: tuple[str, ...] = ("gray",),
                       garments: tuple[str, ...] | None = None,
                       paper: bool = False,
                       ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The standard synthetic set: six solid colors, two striped, two two-tone.

    Each scene is ``scene_shape(size)`` (3:4 landscape) with the garment in the
    left ``size`` x ``size`` square, so there is room for a sheet of paper.
    Every garment is placed on every background in ``backgrounds``; with
    ``paper`` a white sheet is put in the bottom-right corner of the background
    first, so later lighting changes affect it exactly like the garment.
    Item ids are ``<garment>__<background>``; ``garments`` optionally restricts
    the set. Returns ``{item_id: (image_bgr, true_garment_mask)}`` in a fixed
    order and is deterministic for a given ``seed``.
    """
    base = _base_garments(size)
    if garments is not None:
        base = {k: v for k, v in base.items() if k in garments}
    h, w = scene_shape(size)

    items: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for b_idx, kind in enumerate(backgrounds):
        bg = make_background(kind, (h, w), seed + b_idx)
        if paper:
            bg, _ = add_paper_patch(bg)
        for name, (img, mask) in base.items():
            scene, full_mask = bg.copy(), np.zeros((h, w), np.uint8)
            full_mask[:, :size] = mask
            scene[full_mask > 0] = img[mask > 0]
            items[f"{name}__{kind}"] = (scene, full_mask)
    if noise_sigma > 0:
        items = {key: (add_fabric_noise(img, noise_sigma, seed + i), mask)
                 for i, (key, (img, mask)) in enumerate(items.items())}
    return items


def split_item_id(item_id: str) -> tuple[str, str]:
    """``"striped_blue__wood"`` -> ``("striped_blue", "wood")``."""
    garment, _, background = item_id.partition("__")
    return garment, background or "unknown"


# ---------------------------------------------------------------------------
# Pattern classes (texture features)
# ---------------------------------------------------------------------------

PATTERN_CLASSES = ("solid", "striped", "checked", "dotted", "floral", "printed")


def _random_color(rng: np.random.Generator) -> np.ndarray:
    """A random fabric color (BGR) with moderate saturation and value."""
    hsv = np.array([[[rng.integers(0, 180), rng.integers(40, 230), rng.integers(50, 245)]]],
                   np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def _lab_distance(a: np.ndarray, b: np.ndarray) -> float:
    lab = cv2.cvtColor(np.array([[a, b]], np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.linalg.norm(lab[0, 0] - lab[0, 1]))


def _distinct_colors(rng: np.random.Generator, n: int, min_distance: float = 45.0,
                     ) -> list[np.ndarray]:
    """``n`` random colors that differ pairwise by at least ``min_distance`` (8-bit LAB).

    The minimum distance keeps the pattern visible; it can be a difference in
    lightness or in chroma only.
    """
    colors: list[np.ndarray] = []
    while len(colors) < n:
        c = _random_color(rng)
        if all(_lab_distance(c, o) >= min_distance for o in colors):
            colors.append(c)
    return colors


def _rotated_coords(size: int, angle_deg: float, rng: np.random.Generator):
    """Pixel coordinates rotated by ``angle_deg`` with a random offset."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    t = np.deg2rad(angle_deg)
    u = xx * np.cos(t) + yy * np.sin(t) + rng.uniform(0, size)
    v = -xx * np.sin(t) + yy * np.cos(t) + rng.uniform(0, size)
    return u, v


def _paint(img: np.ndarray, where: np.ndarray, color: np.ndarray) -> None:
    img[where] = color


def make_pattern(kind: str, size: int = 240, seed: int | np.random.Generator = 0,
                 ) -> np.ndarray:
    """A ``size`` x ``size`` BGR fabric swatch of one of ``PATTERN_CLASSES``.

    Colors, scales, rotations and positions are random but fully determined by
    ``seed``. Scales are relative to ``size`` so the pattern looks the same at
    any resolution.

    ``solid``    one color
    ``striped``  parallel stripes, period 4-12% of the size, any angle,
                 sometimes a thin third-color stripe
    ``checked``  gingham or plaid: two perpendicular stripe sets, where they
                 cross the colors mix (or a darker third tone is used)
    ``dotted``   polka dots on a square or staggered lattice, any angle
    ``floral``   small flowers (petals around a center) and leaves at random
                 positions, so there is no strict period
    ``printed``  one to four large graphic shapes (circles, boxes, triangles,
                 bars) on a plain ground, as on a printed T-shirt
    """
    if kind not in PATTERN_CLASSES:
        raise ValueError(f"Unknown pattern '{kind}', choose from {list(PATTERN_CLASSES)}")
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32)

    if kind == "solid":
        img[:] = _random_color(rng)

    elif kind == "striped":
        base, stripe, accent = _distinct_colors(rng, 3)
        period = size * rng.uniform(0.04, 0.12)
        width = period * rng.uniform(0.3, 0.6)
        u, _ = _rotated_coords(size, rng.uniform(0, 180), rng)
        phase = np.mod(u, period)
        img[:] = base
        _paint(img, phase < width, stripe)
        if rng.random() < 0.3:
            thin = max(1.0, 0.12 * period)
            _paint(img, (phase >= width + 0.2 * period) & (phase < width + 0.2 * period + thin),
                   accent)

    elif kind == "checked":
        base, c1, c2 = _distinct_colors(rng, 3)
        period = size * rng.uniform(0.06, 0.16)
        width = period * rng.uniform(0.35, 0.55)
        u, v = _rotated_coords(size, rng.uniform(0, 90), rng)
        su, sv = np.mod(u, period) < width, np.mod(v, period) < width
        img[:] = base
        if rng.random() < 0.5:          # gingham: crossings are a blend of both stripes
            _paint(img, su ^ sv, 0.5 * (base + c1))
            _paint(img, su & sv, c1)
        else:                           # plaid: two stripe colors, crossings a third tone
            _paint(img, su, c1)
            _paint(img, sv, c2)
            _paint(img, su & sv, 0.5 * (c1 + c2) * 0.7)

    elif kind == "dotted":
        base, dot = _distinct_colors(rng, 2)
        period = size * rng.uniform(0.06, 0.14)
        radius = period * rng.uniform(0.15, 0.32)
        u, v = _rotated_coords(size, rng.uniform(0, 90), rng)
        if rng.random() < 0.5:          # staggered (half-drop) lattice
            row = np.floor(v / period)
            u = u + 0.5 * period * np.mod(row, 2)
        du = np.mod(u, period) - period / 2
        dv = np.mod(v, period) - period / 2
        img[:] = base
        _paint(img, du ** 2 + dv ** 2 < radius ** 2, dot)

    elif kind == "floral":
        base, petal, center, leaf = _distinct_colors(rng, 4, min_distance=35.0)
        img[:] = base
        canvas = img.copy()
        n = int(rng.integers(14, 28))
        for _ in range(n):
            cx, cy = rng.uniform(0, size, 2)
            r = size * rng.uniform(0.03, 0.07)
            rot = rng.uniform(0, 360)
            if rng.random() < 0.6:
                for k in range(2):
                    a = rot + 140 + 80 * k
                    lx = cx + 1.6 * r * np.cos(np.deg2rad(a))
                    ly = cy + 1.6 * r * np.sin(np.deg2rad(a))
                    cv2.ellipse(canvas, (int(lx), int(ly)), (int(r), max(1, int(0.45 * r))),
                                a, 0, 360, leaf.tolist(), -1, cv2.LINE_AA)
            n_petals = int(rng.integers(5, 8))
            for k in range(n_petals):
                a = rot + 360 * k / n_petals
                px = cx + 0.7 * r * np.cos(np.deg2rad(a))
                py = cy + 0.7 * r * np.sin(np.deg2rad(a))
                cv2.ellipse(canvas, (int(px), int(py)), (int(0.75 * r), max(1, int(0.4 * r))),
                            a, 0, 360, petal.tolist(), -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(cx), int(cy)), max(1, int(0.35 * r)), center.tolist(), -1,
                       cv2.LINE_AA)
        img = canvas

    elif kind == "printed":
        colors = _distinct_colors(rng, 4, min_distance=40.0)
        img[:] = colors[0]
        canvas = img.copy()
        for _ in range(int(rng.integers(1, 5))):
            color = colors[int(rng.integers(1, 4))].tolist()
            cx, cy = rng.uniform(0.2 * size, 0.8 * size, 2)
            s = size * rng.uniform(0.12, 0.3)
            shape = rng.integers(0, 4)
            if shape == 0:
                cv2.circle(canvas, (int(cx), int(cy)), int(s), color, -1, cv2.LINE_AA)
            elif shape == 1:
                box = cv2.boxPoints(((cx, cy), (2 * s, s * rng.uniform(0.5, 1.5)),
                                     rng.uniform(0, 90)))
                cv2.fillPoly(canvas, [box.astype(np.int32)], color, cv2.LINE_AA)
            elif shape == 2:
                a0 = rng.uniform(0, 360)
                pts = [(cx + s * np.cos(np.deg2rad(a0 + 120 * k)),
                        cy + s * np.sin(np.deg2rad(a0 + 120 * k))) for k in range(3)]
                cv2.fillPoly(canvas, [np.array(pts, np.int32)], color, cv2.LINE_AA)
            else:
                a = np.deg2rad(rng.uniform(0, 180))
                d = np.array([np.cos(a), np.sin(a)]) * 1.5 * s
                p1 = (int(cx - d[0]), int(cy - d[1]))
                p2 = (int(cx + d[0]), int(cy + d[1]))
                cv2.line(canvas, p1, p2, color, max(2, int(0.25 * s)), cv2.LINE_AA)
        img = canvas

    return np.clip(img, 0, 255).astype(np.uint8)


def make_patterned_shirt(kind: str, size: int = 240, background: str = "gray",
                         seed: int | np.random.Generator = 0,
                         ) -> tuple[np.ndarray, np.ndarray]:
    """The T-shirt polygon filled with ``make_pattern(kind)`` on a background.

    Returns ``(image_bgr, true_mask)``, both ``size`` x ``size``.
    """
    fabric = make_pattern(kind, size, seed)
    _, mask = make_shirt(size=size)
    img = make_background(background, size)
    img[mask > 0] = fabric[mask > 0]
    return img, mask


def synthetic_patterns(n_per_class: int = 20, size: int = 240, seed: int = 42,
                       backgrounds: tuple[str, ...] = ("gray",),
                       noise_sigma: float = 3.0,
                       classes: tuple[str, ...] = PATTERN_CLASSES,
                       ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """A labelled set of patterned shirts: ``n_per_class`` items per pattern class.

    Item ids are ``<class>_<index>__<background>`` (use ``pattern_label`` to
    get the class). The same item has the same fabric on every background, so
    the backgrounds can be compared directly. Deterministic for a given
    ``seed``; returns ``{item_id: (image_bgr, true_mask)}``.
    """
    items: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for c_idx, kind in enumerate(classes):
        for i in range(n_per_class):
            fabric = make_pattern(kind, size, np.random.default_rng([seed, c_idx, i]))
            _, mask = make_shirt(size=size)
            for b_idx, bg_kind in enumerate(backgrounds):
                img = make_background(bg_kind, size, seed + b_idx)
                img[mask > 0] = fabric[mask > 0]
                if noise_sigma > 0:
                    img = add_fabric_noise(img, noise_sigma, seed=seed + 1000 * c_idx + i)
                items[f"{kind}_{i:03d}__{bg_kind}"] = (img, mask)
    return items


def pattern_label(item_id: str) -> str:
    """``"dotted_004__wood"`` -> ``"dotted"``."""
    garment, _ = split_item_id(item_id)
    return garment.rsplit("_", 1)[0]
