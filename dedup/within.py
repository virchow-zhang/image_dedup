"""Combine panel-level correlation and local SIFT correspondences."""

from itertools import combinations

import cv2

from .evidence import distributed_match
from .features import RegionMatch, find_region_matches


def whole_panels(gray, panels, threshold):
    # Only compare near-equal panels. Allow unequal segmentation margins.
    for a, b in combinations(panels, 2):
        h, w = min(a.h, b.h), min(a.w, b.w)
        if min(h, w) < 64 or max(a.h, b.h) > h * 1.12 or max(a.w, b.w) > w * 1.12:
            continue
        scale = min(1, 320 / max(h, w))

        def scaled(p):
            return cv2.resize(
                p.crop(gray),
                (max(1, round(p.w * scale)), max(1, round(p.h * scale))),
                interpolation=cv2.INTER_AREA,
            )

        x, y = scaled(a), scaled(b)
        dy, dx = int(h * scale * 0.09), int(w * scale * 0.09)
        core = x[dy : x.shape[0] - dy, dx : x.shape[1] - dx]
        if min(core.shape) < 24 or core.std() < 6:
            continue
        for flip, label, angle in [
            (None, "平移", 0),
            (-1, "旋转180°", 180),
            (1, "水平镜像", 0),
            (0, "垂直镜像", 180),
        ]:
            view = y if flip is None else cv2.flip(y, flip)
            scores = cv2.matchTemplate(view, core, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            if score < max(0.95, threshold):
                continue
            aligned = view[v : v + core.shape[0], u : u + core.shape[1]]
            if distributed_match(core, aligned):
                yield RegionMatch(
                    a.bbox,
                    b.bbox,
                    label,
                    angle,
                    1.0,
                    flip in (0, 1),
                    0,
                    round(score, 4),
                    round(score, 4),
                    meta={"method": "panel_ncc"},
                )
                break


def analyze_regions(gray, panels, min_inliers=14, ncc_threshold=0.55):
    local = find_region_matches(gray, min_inliers=min_inliers, ncc_threshold=ncc_threshold)
    full = list(whole_panels(gray, panels, ncc_threshold))

    def inside(box, panel):
        x, y, w, h = box
        u, v, s, t = panel
        return u <= x + w / 2 < u + s and v <= y + h / 2 < v + t

    def covered(m):
        return any(
            inside(m.a_bbox, a) and inside(m.b_bbox, b)
            for p in full
            for a, b in [(p.a_bbox, p.b_bbox), (p.b_bbox, p.a_bbox)]
        )

    return full + [m for m in local if not covered(m)]
