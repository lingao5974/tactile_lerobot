"""Two-array deployment API for contact detection and defm enhancement."""

from .config import OverlayConfig
from .core import ContactDetector, _components
from .defm import IMAGE_OUTPUTS, DefmEnhancementConfig, _color_order, _enhance, _output_names


class TactileProcessor:
    """Process synchronized left/right defm arrays, without depth input.

    Keep one instance per sensor pair. The first successful call captures
    non-contact references and returns zero contact bits. Alternatively supply
    known references with initialize(). All three-channel arrays use
    color_order, default RGB. Use separate instances for concurrent streams.
    """

    def __init__(self, config=None, *, color_order="RGB", enhancement=None, outputs=("enhanced", "features")):
        if config is not None and not isinstance(config, OverlayConfig):
            raise TypeError("config must be an OverlayConfig instance")
        if enhancement is not None and not isinstance(enhancement, DefmEnhancementConfig):
            raise TypeError("enhancement must be a DefmEnhancementConfig instance")
        self.config = config or OverlayConfig()
        self.enhancement = enhancement or DefmEnhancementConfig()
        self.color_order = _color_order(color_order)
        self.outputs = _output_names(outputs, IMAGE_OUTPUTS | {"contact_mask"})
        self._detectors = None

    @property
    def initialized(self):
        return self._detectors is not None

    def reset(self):
        """Clear references before switching streams."""
        self._detectors = None
        return self

    def initialize(self, left_tactile, right_tactile):
        """Copy two non-contact references; invalid pairs leave state intact."""
        detectors = {
            side: ContactDetector(image, self.config)
            for side, image in (("left", left_tactile), ("right", right_tactile))
        }
        self._detectors = detectors
        return self

    def process(self, left_tactile, right_tactile):
        """Return contact bits and per-side defm images; inputs are not modified.

        result['contact'] contains Python ints. result['defm'][side] contains
        selected enhancement outputs plus contact_pixels and contact_blobs.
        Default outputs are enhanced/features; outputs='all' adds debug images.
        Contact is measured before visual enhancement or feature dilation.
        References are captured only after both inputs have been validated.
        """
        frames = {"left": left_tactile, "right": right_tactile}
        captured = not self.initialized
        detectors = (
            self._detectors
            if not captured
            else {side: ContactDetector(image, self.config) for side, image in frames.items()}
        )
        defm, contact = {}, {}
        for side, image in frames.items():
            detector = detectors[side]
            defm[side], intensity, feature_mask = _enhance(
                image, detector.baseline, self.enhancement, self.color_order, self.outputs
            )
            if (
                self.config.diff_threshold == self.enhancement.noise_threshold
                and self.config.min_blob_area == self.enhancement.min_feature_area
            ):
                mask = feature_mask
                pixels, blobs = defm[side]["feature_pixels"], defm[side]["feature_blobs"]
            else:
                _, _, accepted, mask, pixels = _components(
                    intensity, self.config.diff_threshold, self.config.min_blob_area
                )
                blobs = int(accepted.sum())
            contact[side] = int(pixels >= self.config.min_contact_pixels)
            defm[side].update(contact_pixels=pixels, contact_blobs=blobs)
            if "contact_mask" in self.outputs:
                defm[side]["contact_mask"] = mask * 255
        if captured:
            self._detectors = detectors
        return {"contact": contact, "defm": defm, "baseline_captured": captured}

    __call__ = process
