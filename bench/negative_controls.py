"""Run independently generated six-panel figures without intentional reuse."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from gen_dataset import GENERATORS

from dedup.panels import segment_panels
from dedup.within import analyze_regions

if __name__ == "__main__":
    rng = np.random.default_rng(81951)
    for name, generate in GENERATORS.items():
        flagged = 0
        for _ in range(5):
            figure = np.full((498, 996, 3), 255, np.uint8)
            for i in range(6):
                x, y = (i % 3) * 338, (i // 3) * 258
                figure[y : y + 240, x : x + 320] = generate(240, 320, rng)
            gray = cv2.cvtColor(figure, cv2.COLOR_RGB2GRAY)
            flagged += bool(analyze_regions(gray, segment_panels(gray)))
        print(name, flagged, "/ 5")
