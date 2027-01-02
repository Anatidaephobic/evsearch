"""The search-quality script's sums and sample questions. No model is needed."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval_search.py"
_SPEC = importlib.util.spec_from_file_location("eval_search", _PATH)
eval_search = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(eval_search)


def test_ranks_and_shares():
    assert eval_search.rank_of(["a", "b"], "b") == 2
    assert eval_search.rank_of(["a"], "z") is None
    got = eval_search.summarize([1, 4, None, 12])
    assert (got["n"], got["first"], got["top5"], got["top20"]) == (4, 25.0, 50.0, 75.0)
    assert round(got["mrr"], 4) == round((1 + 1 / 4 + 1 / 12) / 4, 4)


def test_every_sample_question_points_at_a_sample_file(tmp_path):
    eval_search.write_sample(tmp_path)
    queries = eval_search.load_jsonl(eval_search.SAMPLE / "queries.jsonl")
    assert len({q["query"] for q in queries}) == len(queries)
    assert all((tmp_path / q["want"]).is_file() for q in queries)
