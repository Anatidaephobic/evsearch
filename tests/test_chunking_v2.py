"""Weight-free checks for v0.2 chunking, locators, and artifact roles."""

import hashlib
import json
import random
from pathlib import PurePosixPath

import pytest

from evsearch.chunking_v2 import MAX_CHARS, chunk_text, fastcdc_spans, should_skip_path


def chunks(text, path="notes.md", **kwargs):
    return chunk_text(text, path, **({"model_id": "gemma-test", "dim": 256} | kwargs))


def test_markdown_hierarchy_paragraph_merging_and_source_locations():
    result = chunks("Intro\n\n# Project\n\nOne paragraph.\n\nTwo paragraphs.\n"
                    "#### Deep\nDetails\n## Setup ##\nSteps\n# Next\n")
    assert [c.breadcrumb for c in result] == ["", "Project", "Project > Deep", "Project > Setup", "Next"]
    assert [(c.chunk_index, c.loc_start, c.loc_end) for c in result] == [
        (0, 1, 2), (1, 3, 7), (2, 8, 9), (3, 10, 11), (4, 12, 12),
    ]
    assert "One paragraph.\n\nTwo paragraphs." in result[1].body
    assert result[2].formatted_text == "title: notes.md > Project > Deep | text: #### Deep\nDetails\n"
    assert result[0].formatted_text == "title: notes.md | text: Intro\n\n"


def test_markdown_fences_and_repeated_heading_sections():
    result = chunks("# Guide\n```md\n# Not a section\n\n```\n##### Also not a section\n"
                    "## Repeat\na\n## Repeat\nb\n")
    assert [c.breadcrumb for c in result] == ["Guide", "Guide > Repeat", "Guide > Repeat"]
    assert "# Not a section" in result[0].body
    assert "##### Also not a section" in result[0].body


def test_document_chunks_respect_paragraphs_and_do_not_cdc_small_blocks():
    para = "word " * 220
    result = chunks(f"# Guide\n{para}\n\n{para}\n\n{para}\n")
    assert len(result) == 3
    assert all(c.breadcrumb == "Guide" and len(c.body) < 1800 for c in result)
    for length in (1800, 4000):
        assert len(chunks("a" * length, "book.txt")) == 1


def test_code_merges_helpers_and_ignores_nested_and_quoted_definitions():
    source = ('async def one():\n    return "ok"\n\nclass Two:\n'
              '    def child(self):\n        pass\n\nmessage = """\ndef phantom():\n"""\n'
              'def large():\n    return "' + 'x' * 1870 + '"\n')
    result = chunks(source, "src/helpers.py", scope="code")
    assert [c.breadcrumb for c in result] == ["one, Two", "large"]
    assert [c.loc_start for c in result] == [1, 11]
    assert "def child" in result[0].body and "def phantom" in result[0].body
    assert "".join(c.body for c in result) == source


@pytest.mark.parametrize("path,source,names", [
    ("module.ts", "export const value = 1;\nexport default function run() {\n"
                  "function nested() {}\n}\nfunction* steps() {}\n", "value, run, steps"),
    ("lib.rs", "pub struct Widget {}\nimpl Widget {\nfn method() {}\n}\n", "Widget, impl Widget"),
])
def test_code_symbol_breadcrumbs(path, source, names):
    [chunk] = chunks(source, path)
    assert chunk.breadcrumb == names
    assert chunk.body == source


def test_json_array_groups_whole_records_and_tracks_source_lines():
    original = [{"path": "a,]\"", "desc": "a" * 820}, {"path": "b", "desc": "b" * 820},
                {"path": "c", "desc": "c" * 820}]
    raw = '[\n  ' + ',\n  '.join(map(json.dumps, original)) + '\n]\n'
    result = chunks(raw, "records.json")
    assert [json.loads(c.body) for c in result] == [original[:2], original[2:]]
    assert [(c.loc_start, c.loc_end) for c in result] == [(2, 3), (4, 4)]
    assert all(len(c.body) <= 1800 for c in result)


@pytest.mark.parametrize("suffix", ["jsonl", "ndjson"])
def test_long_json_lines_are_bounded_with_full_coverage_and_stable_neighbors(suffix):
    long = json.dumps({"message": "Español 日本語 🚀 " * 1700}, ensure_ascii=False)
    short = '\n'.join(['{"message": "first"}', '{"message": "second"}'])
    path = f"records.{suffix}"
    *fragments, tail = chunks(long + "\n\n" + short, path)
    assert len(fragments) > 1
    assert all(0 < len(c.body) <= MAX_CHARS and c.loc_start == c.loc_end == 1 for c in fragments)
    assert "".join(c.body for c in fragments) == long + "\n"
    assert (tail.loc_start, tail.loc_end) == (3, 4)
    assert tail.chunk_key == chunks(short, path)[0].chunk_key


def test_long_json_object_is_bounded_without_dropping_bytes():
    record = json.dumps({"message": "abcdefghijklmnopqrstuvwxyz " * 5000})
    result = chunks(record, "record.json")
    assert len(result) > 1 and max(len(c.body) for c in result) <= MAX_CHARS
    assert "".join(c.body for c in result) == record


@pytest.mark.parametrize("extra", [0, 1, 7000])
def test_json_array_limit_counts_brackets_and_preserves_neighbor_record_keys(extra):
    path = "array.json"
    record = '"' + 'x' * (MAX_CHARS - 4 + extra) + '"'
    short = '{"message":"small"}'
    *large, tail = chunks(f"[{record},\n{short}]", path)
    assert max(len(c.body) for c in large) <= MAX_CHARS
    assert "".join(c.body for c in large) == (record if extra else f"[{record}]")
    assert tail.body == f"[{short}]"
    assert tail.chunk_key == chunks(f"[{short}]", path)[0].chunk_key


def test_malformed_json_is_not_misidentified_as_array_records():
    raw = '[ {"items": [1, 2]}, {"missing": '
    [chunk] = chunks(raw, "in-progress.json")
    assert chunk.body == raw


def test_log_deduplicates_whole_events_and_preserves_original_ranges():
    lines = ["[2026-11-01T09:01:00Z] ERROR task", "Traceback (most recent call last):",
             '  File "worker.py", line 2', "RuntimeError: failed",
             "[2026-11-01T09:02:00Z] ERROR task", "Traceback (most recent call last):",
             '  File "worker.py", line 2', "RuntimeError: failed",
             "[2026-11-01T09:03:00Z] ERROR task", "    at other(thing.js:12)",
             "done", "done"]
    [chunk] = chunks("\n".join(lines) + "\n", "events.log")
    assert chunk.body.splitlines() == [lines[0] + " [×2]", *lines[1:4], *lines[8:10], "done [×2]"]
    assert (chunk.loc_start, chunk.loc_end) == (1, 12)


def test_log_grouping_does_not_separate_a_trace_from_its_header():
    header = "ERROR request failed"
    trace = "\n".join([header] + ["    at " + "x" * 360] * 4) + "\n"
    result = chunks("INFO " + "a" * 900 + "\n" + trace + "finished\n", "events.log")
    assert len(result) == 2
    assert result[1].body.startswith(trace)
    assert (result[1].loc_start, result[1].loc_end) == (2, 7)


def test_log_supports_adjacent_timestamp_brackets_and_java_stack_trace():
    [chunk] = chunks("[12:01:00][ERROR] task\njava.lang.IllegalStateException: bad\n"
                     "    at Example.run(Example.java:10)\n"
                     "[12:02:00][ERROR] task\njava.lang.IllegalStateException: bad\n"
                     "    at Example.run(Example.java:10)\n", "app.log")
    assert chunk.body.count("IllegalStateException") == 1
    assert chunk.body.startswith("[12:01:00][ERROR] task [×2]\n")
    assert chunk.loc_end == 6


def test_oversized_log_trace_is_cdc_split_with_header_context():
    header = "ERROR Something failed"
    raw = header + "\n" + "".join(f"    at func_{i:03d}(file{str(i) * 12})\n" for i in range(160))
    result = chunks(raw, "app.log")
    assert len(result) > 2
    assert all(c.breadcrumb == header and len(c.body) <= 4000 for c in result)
    assert "".join(c.body for c in result) == raw
    assert (result[0].loc_start, result[-1].loc_end) == (1, 161)


def test_exact_breadcrumb_key_includes_model_dimension_and_path_not_location():
    [chunk] = chunks("hello π", PurePosixPath("code/readme.txt"))
    payload = "v2|cdc900-1800-4000|gemma-test|d256|title: code/readme.txt | text: hello π"
    assert chunk.chunk_key == hashlib.sha256(payload.encode()).hexdigest()[:32]
    assert len({chunk.chunk_key, chunks("hello π", "other.txt")[0].chunk_key,
                chunks("hello π", "code/readme.txt", model_id="other")[0].chunk_key,
                chunks("hello π", "code/readme.txt", dim=128)[0].chunk_key}) == 4
    assert chunk.rel_path == "code/readme.txt"
    assert (chunk.chunk_index, chunk.loc_start, chunk.loc_end) == (0, 1, 1)
    assert not chunks(" \n\n")


def test_fastcdc_is_deterministic_and_hard_capped_for_unicode_and_newlines():
    text = "🧪漢é" * 4000
    spans = list(fastcdc_spans(text))
    assert spans == list(fastcdc_spans(text))
    assert len(spans) > 1
    assert "".join(text[a:b] for a, b in spans) == text
    assert all(900 <= b - a <= 4000 for a, b in spans[:-1])
    spaced = "a" * 4090 + "\n" + "a" * 5000
    assert all(b - a <= 4000 for a, b in fastcdc_spans(spaced))
    assert list(fastcdc_spans("")) == []


def test_fastcdc_matches_normalized_omni_reference_without_line_snapping():
    text = "".join(chr(32 + ((((i + 1) * 1103515245 & 0xFFFFFFFF) >> 16) % 95))
                   for i in range(19771))
    assert [end for _, end in fastcdc_spans(text)] == [
        1852, 3713, 5807, 7474, 9278, 10497, 12305, 14208, 15135, 17251, 19137, 19771,
    ]


@pytest.mark.parametrize("insertion", ["First added line.\nSecond added line.\n", "Added paragraph.\n\n"])
def test_fastcdc_insertion_preserves_downstream_cut_points_and_keys(insertion):
    rng = random.Random(42)
    lines = ["".join(rng.choices("abcdefghijklmnopqrstuvwxyz 0123é漢", k=105)) for _ in range(800)]
    text = "\n".join(lines) + "\n"
    # The original section is one oversized block, so its tail cut points are content-defined.
    raw = "## Guide\n" + text
    before = chunks(raw)
    after = chunks("## Guide\n" + insertion + text)
    assert len(before) > 25
    assert "".join(c.body for c in before) == raw
    assert [c.chunk_key for c in before[-20:]] == [c.chunk_key for c in after[-20:]]
    assert all(a.loc_start == b.loc_start + 2 and a.loc_end == b.loc_end + 2
               for b, a in zip(before[-20:], after[-20:], strict=True))
    assert all(c.breadcrumb == "Guide" for c in after)
    assert [c.chunk_index for c in after] == list(range(len(after)))


@pytest.mark.parametrize("path", [
    "model/tokenizer.json", "tokenizer_config.json", "package-lock.json", "bun.lock", "yarn.lock",
    "pnpm-lock.yaml", "dir/uv.lock", "Cargo.lock", "gen/schemas/a.json", "a/gen/schemas/sub/b.yml",
    "bundle.MIN.JS", "bundle.min.mjs", "bundle.min.css", "cert.pem", "a.key", "a.p12", "a.pfx",
    "a.kdbx", "root/.env", "root/.env.production", "id_rsa", "id_ed25519", ".npmrc", ".netrc", "a.m4p",
])
def test_skip_by_artifact_role_in_either_scope(path):
    for scope in ("personal", "code"):
        assert should_skip_path(path, scope=scope)
        assert not chunks("must not be indexed", path, scope=scope)


@pytest.mark.parametrize("path", ["LICENSE", "NOTICE.md", "legal/License.txt"])
def test_legal_boilerplate_only_skipped_in_code_scope(path):
    assert should_skip_path(path, scope="code")
    assert not should_skip_path(path, scope="personal")


@pytest.mark.parametrize("path", ["legal/LICENSE-notes.md", "schemas/handwritten.json", "Lockfile.md", "big.txt"])
def test_user_content_is_not_filtered(path):
    assert not should_skip_path(path, scope="code")
    assert chunks("a" * 100_500, path, scope="code")


def test_authored_html_stays_raw_but_personal_html_is_semantic():
    html = ("<script>app.boot()</script><style>.hero{color:red}</style>\n"
            "<h1>Road &amp; Sea</h1>\n<p>See <a href='/guide'>the guide</a> "
            "and <a href='DATA:image/png;base64,abcdef'>this</a>.</p>\n"
            "<img alt='Map' src='data:image/png;base64,abcdef'>\n"
            "<svg><svg></svg><text>Ignore me</text></svg>\n"
            "<table><tr><th>Name</th><th>Value</th></tr><tr><td>Port</td><td>42</td></tr></table>")
    assert chunks(html, "page.html", scope="code")[0].body == html
    [chunk] = chunks(html, "page.html")
    assert chunk.breadcrumb == "Road & Sea"
    assert (chunk.loc_start, chunk.loc_end) == (2, 6)
    assert "# Road & Sea" in chunk.body
    assert "[the guide](/guide) and this." in chunk.body
    assert "![Map]" in chunk.body
    assert "| Name | Value |" in chunk.body and "| Port | 42 |" in chunk.body
    for excluded in ("app.boot", "color:red", "Ignore me", "abcdef", "<img", "<svg"):
        assert excluded not in chunk.body


def test_html_filter_uses_byte_size_and_saved_export_signals_in_code_scope():
    raw = "<script>discard()</script><p>Visible</p>"
    assert chunks(raw, "page.htm", scope="code", size_bytes=99_999)[0].body == raw
    assert chunks(raw, "page.htm", scope="code", size_bytes=100_000)[0].body.strip() == "Visible"
    assert chunks(raw, "page.htm", scope="code", saved_html=True)[0].body.strip() == "Visible"
    saved = "<!-- saved from url=(0020)https://example.org/ -->\n" + raw
    assert chunks(saved, "page.html", scope="code")[0].body.strip() == "Visible"
    unicode_html = raw + "<!--" + "漢" * 34_000 + "-->"
    assert chunks(unicode_html, "page.html", scope="code")[0].body.strip() == "Visible"
