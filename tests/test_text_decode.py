"""Reading text files saved in the encodings people actually have on disk."""

from __future__ import annotations

import codecs

import pytest

from evsearch.engine_common import decode_text_bytes, read_text_file

SAMPLE = "Résumé notes: café in São Paulo, “quotes” and a € sign."


@pytest.mark.parametrize(
    "data",
    [
        SAMPLE.encode("utf-8"),
        codecs.BOM_UTF8 + SAMPLE.encode("utf-8"),
        codecs.BOM_UTF16_LE + SAMPLE.encode("utf-16-le"),  # What Windows Notepad calls "Unicode".
        codecs.BOM_UTF16_BE + SAMPLE.encode("utf-16-be"),
        SAMPLE.encode("utf-16-le"),  # Some Windows exports leave the BOM out.
        SAMPLE.encode("utf-16-be"),
        SAMPLE.encode("cp1252"),  # Older Windows and Office text files.
    ],
    ids=["utf8", "utf8-bom", "utf16le-bom", "utf16be-bom", "utf16le", "utf16be", "windows-1252"],
)
def test_common_encodings_decode(data):
    assert decode_text_bytes(data) == SAMPLE


def test_latin1_text_decodes():
    text = "Señora Müller, Ålesund, naïve façade."
    assert decode_text_bytes(text.encode("latin-1")) == text


def test_utf8_with_a_damaged_byte_stays_utf8():
    data = "Grüße aus Köln und München, schöne Grüße.".encode() + b"\xff"
    assert decode_text_bytes(data) == "Grüße aus Köln und München, schöne Grüße.�"


def test_text_cut_at_the_limit_drops_the_split_character():
    data = "abc€".encode()
    assert decode_text_bytes(data[:-1], complete=False) == "abc"
    assert decode_text_bytes(codecs.BOM_UTF16_LE + "ab€".encode("utf-16-le")[:-1], complete=False) == "ab"


def test_huge_text_files_are_read_only_partly(tmp_path):
    path = tmp_path / "server.log"
    line = "2026-12-13 INFO request handled in 12 ms\n"
    path.write_bytes((line * 10_000).encode())  # Exact bytes: no newline translation on Windows.
    text = read_text_file(path, limit=4096)
    assert len(text.encode()) <= 4096 and text.startswith(line)
    assert read_text_file(path) == line * 10_000  # Under the default limit: read whole.


def test_watch_reads_text_in_its_own_encoding(tmp_path):
    from evsearch.watch_v2 import _extract_file_text

    latin = tmp_path / "notes.txt"
    latin.write_bytes(SAMPLE.encode("cp1252"))
    utf16 = tmp_path / "export.csv"
    utf16.write_bytes(codecs.BOM_UTF16_LE + "name,city\nJoão,Bogotá\n".encode("utf-16-le"))
    assert _extract_file_text(latin) == SAMPLE
    assert _extract_file_text(utf16) == "name,city\nJoão,Bogotá\n"


def test_watch_reads_only_the_start_of_a_huge_text_file(tmp_path, monkeypatch):
    from evsearch import engine_common, watch_v2

    monkeypatch.setattr(engine_common, "MAX_TEXT_READ_BYTES", 1000)
    path = tmp_path / "big.log"
    path.write_bytes(b"x" * 5000)
    assert watch_v2._extract_file_text(path) == "x" * 1000


def test_line_endings_become_newlines(tmp_path):
    path = tmp_path / "windows.txt"
    path.write_bytes(b"first\r\nsecond\rthird\n")
    assert read_text_file(path) == "first\nsecond\nthird\n"
