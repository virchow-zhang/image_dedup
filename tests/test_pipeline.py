import json

import numpy as np
import pytest
from PIL import Image

from dedup.cli import main
from dedup.crossfile import find_cross_duplicates, scan_directory
from dedup.imaging import decode, discover
from dedup.output import atomic_text
from dedup.panels import Panel
from dedup.subimage import check_subimage_arrays
from dedup.within import whole_panels


@pytest.fixture
def texture():
    return np.random.default_rng(123).integers(0, 256, (128, 192), dtype=np.uint8)


def test_intra(tmp_path, texture):
    figure = np.hstack([texture, np.full((128, 16), 255, np.uint8), texture[::-1, ::-1]])
    Image.fromarray(figure).save(tmp_path / "心肌&组图.png")
    out = tmp_path / "out" / "data.json"
    report = out.with_suffix(".html")
    assert (
        main(
            [
                str(tmp_path),
                "--mode",
                "intra",
                "--json",
                str(out),
                "--report",
                str(report),
                "--no-thumbnails",
            ]
        )
        == 0
    )
    data = json.loads(out.read_text("utf8"))
    assert data["n_images"] == 1
    assert len(data["intra"][0]["findings"]) == 1
    assert data["intra"][0]["findings"][0]["method"] == "panel_ncc"
    text = report.read_text("utf8")
    assert "心肌&amp;组图" in text and "data:image/" not in text and "未运行" in text


def test_corrupt(tmp_path, texture):
    Image.fromarray(texture).save(tmp_path / "a.png")
    (tmp_path / "损坏.jpg").write_bytes(b"broken")
    out = tmp_path / "results.json"
    assert main([str(tmp_path), "--strict", "--json", str(out)]) == 2
    data = json.loads(out.read_text("utf8"))
    assert data["n_images"] == 1 and data["discovered"] == 2
    assert {i["stage"] for i in data["issues"]} == {"跨文件", "图内"}
    assert "检查不完整" in next(tmp_path.glob("*.html")).read_text("utf8")


def test_tiff(tmp_path, texture):
    p = tmp_path / "荧光.tif"
    Image.fromarray(texture.astype(np.uint16) * 80 + 2048).save(p)
    gray, size = decode(p)
    assert size == (192, 128) and gray.std() > 60
    assert np.array_equal(gray, decode(p, color=True)[0][:, :, 0])


def test_exif(tmp_path, texture):
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(texture).save(tmp_path / "a.jpg", exif=exif)
    rec = scan_directory(tmp_path)[0]
    assert (rec.width, rec.height) == texture.shape


@pytest.mark.parametrize("transform", [np.transpose, np.fliplr, np.rot90, lambda x: x])
def test_geom(texture, tmp_path, transform):
    for name, img in [("图.png", texture), ("副本.png", transform(texture))]:
        Image.fromarray(img).save(tmp_path / name)
    recs = scan_directory(tmp_path, compute_bow=False)
    assert all(r.bow_keys is None for r in recs)
    results = find_cross_duplicates(recs, detect_features=False)
    assert len(results) == 1
    if transform(texture) is texture:
        assert results[0].match_type == "MD5"


def test_constant_and_independent(texture):
    assert not check_subimage_arrays(texture, np.full((64, 64), 120, np.uint8))
    assert not list(
        whole_panels(
            np.hstack([texture, np.roll(texture, 50, 0)]),
            [Panel(0, 0, 192, 128), Panel(192, 0, 192, 128)],
            0.55,
        )
    )


def test_crop_coordinates(tmp_path):
    import cv2

    arr = np.random.default_rng(127).integers(0, 256, (320, 320), dtype=np.uint8)
    a = cv2.resize(arr, (1600, 1600))
    Image.fromarray(a).save(tmp_path / "large.png")
    Image.fromarray(a[320:1280, 320:1280]).save(tmp_path / "crop.png")
    matches = find_cross_duplicates(scan_directory(tmp_path), detect_features=False)
    assert len(matches) == 1
    assert np.allclose(matches[0].a_bbox, [320, 320, 960, 960], atol=6)


def test_atomic_failure(tmp_path):
    path = tmp_path / "old.json"
    path.write_text("old")
    with pytest.raises(RuntimeError):
        with atomic_text(path) as f:
            f.write("new")
            raise RuntimeError
    assert path.read_text() == "old" and list(tmp_path.iterdir()) == [path]


def test_protect(tmp_path):
    path = tmp_path / "source.png"
    path.write_bytes(b"original")
    with pytest.raises(SystemExit):
        main([str(tmp_path), "--report", str(path)])
    assert path.read_bytes() == b"original"
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignore.png").touch()
    assert discover(tmp_path) == [str(path)]
