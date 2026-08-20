#!/usr/bin/env python3
"""Test common headless plotting/image backends and write a clear report."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import traceback
from pathlib import Path
from typing import Callable


def test_pillow(output_dir: Path) -> tuple[str, str]:
    from PIL import Image, ImageDraw

    path = output_dir / "pillow.png"
    image = Image.new("RGB", (640, 360), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 600, 320), outline="#334155", width=2)
    draw.line([(60, 280), (180, 190), (300, 230), (430, 90), (580, 140)], fill="#2563eb", width=5)
    draw.text((50, 15), "Pillow/PIL headless drawing works", fill="#111827")
    image.save(path)
    return path.as_posix(), f"Pillow {Image.__version__}"


def test_matplotlib(output_dir: Path) -> tuple[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = output_dir / "matplotlib.png"
    fig, axis = plt.subplots(figsize=(6.4, 3.6))
    axis.plot([0, 1, 2, 3, 4], [0, 2, 1, 4, 3], color="#dc2626")
    axis.set_title("Matplotlib Agg works")
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path.as_posix(), f"matplotlib {matplotlib.__version__}, backend={matplotlib.get_backend()}"


def test_opencv(output_dir: Path) -> tuple[str, str]:
    import cv2
    import numpy as np

    path = output_dir / "opencv.png"
    image = np.full((360, 640, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (40, 40), (600, 320), (71, 85, 105), 2)
    points = np.asarray([[60, 280], [180, 190], [300, 230], [430, 90], [580, 140]], dtype=np.int32)
    cv2.polylines(image, [points], False, (5, 150, 105), 5)
    cv2.putText(image, "OpenCV drawing works", (50, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (31, 41, 55), 2)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError("cv2.imwrite returned false")
    return path.as_posix(), f"opencv-python {cv2.__version__}, numpy {np.__version__}"


def test_imageio(output_dir: Path) -> tuple[str, str]:
    import imageio.v3 as iio
    import numpy as np

    path = output_dir / "imageio.png"
    height, width = 360, 640
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    image[50:310, 50:590] = np.asarray([241, 245, 249], dtype=np.uint8)
    for x in range(60, 580):
        y = int(180 + 80 * np.sin(x / 45.0))
        image[max(0, y - 2) : min(height, y + 3), x] = np.asarray([37, 99, 235], dtype=np.uint8)
    iio.imwrite(path, image)
    return path.as_posix(), f"imageio available, numpy {np.__version__}"


def test_plotly(output_dir: Path) -> tuple[str, str]:
    import plotly
    import plotly.graph_objects as go

    path = output_dir / "plotly.html"
    figure = go.Figure(data=go.Scatter(x=[0, 1, 2, 3, 4], y=[0, 2, 1, 4, 3], mode="lines"))
    figure.update_layout(title="Plotly HTML works")
    figure.write_html(path, include_plotlyjs="cdn")
    return path.as_posix(), f"plotly {plotly.__version__}; HTML output only"


def test_svg(output_dir: Path) -> tuple[str, str]:
    path = output_dir / "stdlib.svg"
    path.write_text(
        """<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360">
<rect width="640" height="360" fill="white"/>
<rect x="40" y="40" width="560" height="280" fill="#f8fafc" stroke="#334155"/>
<polyline points="60,280 180,190 300,230 430,90 580,140" fill="none" stroke="#7c3aed" stroke-width="5"/>
<text x="50" y="28" font-family="sans-serif" font-size="18">Standard-library SVG works</text>
</svg>
""",
        encoding="utf-8",
    )
    return path.as_posix(), "Python standard library; no third-party package"


TESTS: list[tuple[str, Callable[[Path], tuple[str, str]]]] = [
    ("Pillow/PIL PNG", test_pillow),
    ("Matplotlib Agg PNG", test_matplotlib),
    ("OpenCV PNG", test_opencv),
    ("ImageIO PNG", test_imageio),
    ("Plotly HTML", test_plotly),
    ("Standard SVG", test_svg),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("assets/plot_backend_test"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, str | bool]] = []
    for name, test in TESTS:
        try:
            output, detail = test(output_dir)
            result = {"tool": name, "available": True, "detail": detail, "output": output, "error": ""}
            print(f"[OK]   {name}: {detail}")
            print(f"       output: {output}")
        except Exception as exc:
            result = {
                "tool": name,
                "available": False,
                "detail": "",
                "output": "",
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=1)
        results.append(result)

    report = {
        "python": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "output_dir": output_dir.as_posix(),
        "results": results,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    available = sum(bool(item["available"]) for item in results)
    print(f"\nSummary: {available}/{len(results)} backends available")
    print(f"Python: {sys.executable} ({platform.python_version()})")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
