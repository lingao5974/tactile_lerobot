"""Parameters for frame-relative tactile contact detection."""

from dataclasses import dataclass


@dataclass(frozen=True)
class OverlayConfig:
    diff_threshold: int = 18
    min_blob_area: int = 2
    min_contact_pixels: int = 6

    def __post_init__(self):
        for name in ("min_blob_area", "min_contact_pixels"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        value = self.diff_threshold
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
            raise ValueError("diff_threshold must be an integer from 0 to 255")
