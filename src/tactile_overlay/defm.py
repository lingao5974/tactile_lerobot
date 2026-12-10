"""Denoised, fixed-scale feature enhancement for uint8 tactile defm images."""

import math
from dataclasses import asdict, dataclass
from functools import lru_cache

import cv2
import numpy as np

from .core import _components, _image, _intensity


@dataclass(frozen=True)
class DefmEnhancementConfig:
    noise_threshold: int = 6
    min_feature_area: int = 2
    gain: float = 4.0
    gamma: float = 0.7
    point_radius: int = 1

    def __post_init__(self):
        for name, low, high in (("noise_threshold", 0, 254), ("min_feature_area", 1, 1000000), ("point_radius", 0, 4)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{name} must be an integer between {low} and {high}")
        for name, low, high in (("gain", 0.1, 16), ("gamma", 0.1, 2)):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not low <= value <= high
            ):
                raise ValueError(f"{name} must be between {low} and {high}")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict) or set(values) - set(cls.__dataclass_fields__):
            raise ValueError("Invalid defm enhancement settings")
        return cls(**values)


def _color_order(value):
    if not isinstance(value, str) or value.upper() not in ("RGB", "BGR"):
        raise ValueError("color_order must be 'RGB' or 'BGR'")
    return value.upper()


IMAGE_OUTPUTS = frozenset(("raw", "difference", "enhanced", "features", "strength", "heatmap", "mask"))


def _output_names(outputs, allowed=IMAGE_OUTPUTS):
    if outputs is None or (isinstance(outputs, str) and outputs == "all"):
        return allowed
    if not isinstance(outputs, (tuple, list, set, frozenset)) or any(not isinstance(key, str) for key in outputs):
        raise ValueError("outputs must be a sequence of image names or 'all'")
    result = frozenset(outputs)
    if result - allowed:
        raise ValueError("Unknown image outputs: " + ", ".join(sorted(result - allowed)))
    return result


@lru_cache(maxsize=32)
def _tone_tables(gain, gamma):
    values = np.arange(256, dtype=np.float32)
    curve = -np.expm1(-gain * values / 255) / -np.expm1(-gain)
    lut = np.rint(255 * np.power(np.clip(curve, 0, 1), gamma)).astype(np.uint8)
    # Lookup by (pixel maximum, channel value); avoids per-frame float images.
    colors = np.rint(
        np.clip(lut[:, None].astype(np.float32) * values[None, :] / np.maximum(values[:, None], 1), 0, 255)
    ).astype(np.uint8)
    return lut, colors


@lru_cache(maxsize=5)
def _kernel(radius):
    size = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _enhance(frame, baseline, config, order, outputs):
    _image(frame, "defm")
    if baseline is not None:
        _image(baseline, "defm baseline")
        if frame.shape != baseline.shape:
            raise ValueError("defm frame dimensions differ from the baseline")
        difference = cv2.subtract(frame, baseline)
    else:
        difference = frame.copy()
    intensity = _intensity(difference)
    _, _, accepted, mask, pixels = _components(intensity, config.noise_threshold, config.min_feature_area)
    lut, colors = _tone_tables(config.gain, config.gamma)
    result = {"feature_pixels": pixels, "feature_blobs": int(accepted.sum())}
    if "raw" in outputs:
        result["raw"] = frame.copy()
    if "difference" in outputs:
        result["difference"] = difference
    if "mask" in outputs:
        result["mask"] = mask * 255
    if outputs & {"enhanced", "features"}:
        enhanced = colors[intensity[..., None], difference]
        enhanced[mask == 0] = 0
        if "enhanced" in outputs:
            result["enhanced"] = enhanced
        if "features" in outputs:
            result["features"] = (
                cv2.dilate(enhanced, _kernel(config.point_radius)) if config.point_radius else enhanced.copy()
            )
    if outputs & {"strength", "heatmap"}:
        strength = cv2.LUT(intensity, lut)
        strength[mask == 0] = 0
        if "strength" in outputs:
            result["strength"] = strength
        if "heatmap" in outputs:
            heatmap = cv2.applyColorMap(strength, cv2.COLORMAP_INFERNO)
            heatmap[mask == 0] = 0
            if order == "RGB":
                heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            result["heatmap"] = heatmap
    return result, intensity, mask


def enhance_defm(frame, baseline=None, *, config=None, color_order="RGB", outputs=None):
    """Enhance uint8 defm features without modifying input or measuring contact.

    Three-channel arrays use color_order. Subtract a supplied baseline with
    negative values clipped to zero; otherwise enhance the current frame.
    Remove background/small components, then apply a fixed smooth tone curve
    preserving channel ratios. 'enhanced' keeps feature geometry; 'features'
    additionally dilates with an elliptical kernel of radius point_radius.
    'strength' and 'mask' are H x W uint8. Heatmaps use Inferno, zero black.
    outputs=None/'all' returns all images. Select names to avoid unused work,
    e.g. outputs=('features',). No per-frame normalization or file I/O.
    """
    if config is not None and not isinstance(config, DefmEnhancementConfig):
        raise TypeError("config must be a DefmEnhancementConfig instance")
    result, _, _ = _enhance(
        frame, baseline, config or DefmEnhancementConfig(), _color_order(color_order), _output_names(outputs)
    )
    return result
