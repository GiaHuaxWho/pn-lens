"""4x4 numbered grid sent to the vision model."""

import numpy as np
from PIL import Image

from footage_indexer.grid import make_grid
from footage_indexer.providers import MockBackend, encode_jpeg, tag_user_prompt


def _tiles(n, size=(90, 160)):
    palette = [(220, 30, 30), (30, 180, 60), (30, 60, 220), (230, 220, 40)]
    return [Image.new("RGB", size, palette[i % 4]) for i in range(n)]


def test_grid_is_4x4_with_tiles_in_reading_order():
    g = make_grid(_tiles(16), cols=4, tile=160, gap=4)
    tw, th = 90, 160
    assert g.size == (4 * tw + 12, 4 * th + 12)
    arr = np.asarray(g)
    # tile k at row k//4, col k%4 keeps its colour (sample the lower-right part, away from the label)
    for k in range(16):
        x = (k % 4) * (tw + 4) + int(tw * 0.75)
        y = (k // 4) * (th + 4) + int(th * 0.8)
        assert tuple(arr[y, x]) == [(220, 30, 30), (30, 180, 60), (30, 60, 220), (230, 220, 40)][k % 4]


def test_grid_labels_are_bold_red_numbers():
    g = make_grid([Image.new("RGB", (160, 160), (128, 128, 128))] * 16, tile=160)
    arr = np.asarray(g).astype(int)
    for k in (0, 5, 15):
        x0, y0 = (k % 4) * 164, (k // 4) * 164
        label = arr[y0:y0 + 40, x0:x0 + 80]
        red = (label[..., 0] > 180) & (label[..., 1] < 80) & (label[..., 2] < 80)
        white = (label > 230).all(-1)
        assert red.sum() > 40 and white.sum() > 40, k  # red digits on a white box
    # body of a tile is untouched
    assert tuple(arr[120, 120]) == (128, 128, 128)


def test_partial_grid_has_fewer_rows():
    g = make_grid(_tiles(5, (100, 100)), tile=100, gap=0)
    assert g.size == (400, 200)


def test_numbering_round_trip_through_mock_model():
    """Tile [NN] in the image must be what the model reports as n=NN."""
    tiles = _tiles(16, (120, 120))
    backend = MockBackend()
    import json

    ans = json.loads(backend.complete("", tag_user_prompt(16), encode_jpeg(make_grid(tiles, tile=120))))
    by_n = {t["n"]: t["tags_en"][0] for t in ans["tiles"]}
    assert [by_n[i] for i in (1, 2, 3, 4, 13, 16)] == ["red", "green", "blue", "yellow", "red", "yellow"]
