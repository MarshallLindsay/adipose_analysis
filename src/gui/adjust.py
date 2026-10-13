"""Color and contrast adjustments for the tile view.

Brown and blue follow the Ruifrok and Johnston optical-density separation of
DAB (brown) and hematoxylin (blue). Filtering fades the other stain toward
the brightfield background. Contrast is applied after that, around mid-gray.
Settings that do nothing return the same array.
"""

import numpy as np

# Optical-density rows are hematoxylin, eosin, and DAB.
_HEMATOXYLIN = np.array([0.65, 0.70, 0.29], dtype=np.float64)
_EOSIN = np.array([0.07, 0.99, 0.11], dtype=np.float64)
_DAB = np.array([0.27, 0.57, 0.78], dtype=np.float64)

# Excess concentration that counts as a full stain at full filter strength.
_FULL_STAIN = 0.2


def _stain_matrix() -> np.ndarray:
    rows = np.vstack([_HEMATOXYLIN, _EOSIN, _DAB])
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


_STAIN_RGB = _stain_matrix()
_RGB_STAIN = np.linalg.inv(_STAIN_RGB).astype(np.float32)
_OD_LUT = -np.log10(np.maximum(np.arange(256, dtype=np.float32), 1.0) / np.float32(255.0))


def adjust_display(array, color: float = 0.0, contrast: float = 1.0):
    """Return a uint8 display array with color filtering and contrast applied.

    ``color`` runs from -1 to 1. Negative values filter out brown and keep
    blue. Positive values filter out blue and keep brown. Zero leaves both.
    ``contrast`` of 1 leaves each sample unchanged; 0 flattens the image to
    mid-gray.
    """
    image = np.asarray(array)
    if image.dtype != np.uint8:
        raise ValueError(f"display array must be uint8, got {image.dtype}")
    color = _signed_unit(color, "color")
    contrast = float(contrast)
    if contrast < 0 or not np.isfinite(contrast):
        raise ValueError(f"contrast must be a non-negative finite number, got {contrast}")

    adjusted = image
    if color != 0 and _is_color(image):
        adjusted = _filter_stain(image, color)
    if contrast != 1:
        adjusted = _apply_contrast(adjusted, contrast)
    return adjusted


def _signed_unit(value, name: str) -> float:
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value}")
    return min(1.0, max(-1.0, number))


def _is_color(image) -> bool:
    return image.ndim == 3 and image.shape[2] >= 3


def _filter_stain(image, color: float):
    """Fade the stain on the opposite side of ``color`` toward white.

    Positive ``color`` is brown and removes blue. Negative ``color`` is blue
    and removes brown. The magnitude is how far that stain is faded.
    """
    rgb = image[..., :3].astype(np.float32)
    concentrations = _OD_LUT[image[..., :3]] @ _RGB_STAIN
    hematoxylin = concentrations[..., 0]
    dab = concentrations[..., 2]
    if color > 0:
        excess = hematoxylin - np.maximum(dab, 0.0)
        strength = color
    else:
        excess = dab - np.maximum(hematoxylin, 0.0)
        strength = -color
    fade = np.clip(np.maximum(excess, 0.0) / _FULL_STAIN, 0.0, 1.0) * strength
    filtered = rgb * (1.0 - fade[..., None]) + 255.0 * fade[..., None]
    changed = np.clip(np.rint(filtered), 0, 255).astype(np.uint8)
    if image.shape[2] == 3:
        return changed
    result = np.array(image, copy=True)
    result[..., :3] = changed
    return result


def _apply_contrast(image, contrast: float):
    shifted = image.astype(np.float32)
    adjusted = (shifted - 128.0) * np.float32(contrast) + 128.0
    return np.clip(np.rint(adjusted), 0, 255).astype(np.uint8)
