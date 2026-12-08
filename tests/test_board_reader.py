"""Tests for the screenshot reader. They use a plain checkerboard (no pieces), so no piece artwork is needed."""
import numpy as np
from PIL import Image

from blunderrisk.board_finder import find_board
from blunderrisk.board_reader import make_fen, read_board


def empty_board_page(square=60, margin=45, light=(240, 217, 181), dark=(181, 136, 99), page=(38, 36, 33)):
    size = 8 * square
    img = Image.new("RGB", (size + 2 * margin, size + 2 * margin), page)
    px = img.load()
    for r in range(8):
        for c in range(8):
            colour = light if (r + c) % 2 == 0 else dark
            for y in range(r * square, (r + 1) * square):
                for x in range(c * square, (c + 1) * square):
                    px[margin + x, margin + y] = colour
    return img, (margin, margin, margin + size, margin + size)


def test_find_board_locates_the_grid():
    img, true = empty_board_page()
    found = find_board(img)
    assert found is not None
    assert max(abs(a - b) for a, b in zip(found, true)) <= 3


def test_find_board_on_a_different_theme():
    img, true = empty_board_page(square=52, margin=70, light=(238, 238, 210), dark=(118, 150, 86), page=(255, 255, 255))
    assert max(abs(a - b) for a, b in zip(find_board(img), true)) <= 3


def test_empty_board_reads_as_empty():
    img, true = empty_board_page()
    placement, conf, _ = read_board(img, true)
    assert placement == "8/8/8/8/8/8/8/8"
    assert len(conf) == 64 and min(conf) > 0.5


def test_make_fen():
    assert make_fen("8/8/8/8/8/8/8/8", True, 12) == "8/8/8/8/8/8/8/8 w - - 0 12"
    assert make_fen("8/8/8/8/8/8/8/8", False, 3).split()[1] == "b"
