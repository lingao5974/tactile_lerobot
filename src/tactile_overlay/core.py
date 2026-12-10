"""Image validation and connected components for tactile feature extraction."""

import cv2
import numpy as np


def _image(value, name):
    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.uint8
        or value.ndim != 3
        or value.shape[2] != 3
        or min(value.shape[:2]) < 2
    ):
        raise ValueError(f"{name} must be an H x W x 3 uint8 BGR image")
    return value


def _intensity(frame):
    channels = cv2.split(frame)
    return cv2.max(cv2.max(channels[0], channels[1]), channels[2])


def _components(intensity, threshold, min_area):
    mask = (intensity > threshold).astype(np.uint8)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    accepted = np.zeros(count, dtype=np.uint8)
    accepted[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    clean = accepted[labels]
    return labels, centers, accepted, clean, int(clean.sum())


class ContactDetector:
    """Keep an independent non-contact baseline for one tactile stream."""

    def __init__(self, baseline, config):
        self.baseline = _image(baseline, "baseline").copy()
        self.config = config
