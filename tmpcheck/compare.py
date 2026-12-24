"""llama.cpp against PyTorch on real weights, through evsearch's own Reranker."""
import json, os, random, re, sys, time

from huggingface_hub import hf_hub_download

from evsearch import reranker as rr

os.environ["EVSEARCH_LLAMA_FLAVOR"] = "cpu"
os.environ["EVSEARCH_RERANK_DEVICE"] = "cpu"
quick = "--quick" in sys.argv
rr.download_rerank_model(backend="llama")
llama = rr.Reranker(backend="llama")
assert llama.is_downloaded()

long_doc = "Read files with pathlib: Path('a.txt').read_text(). " * 200
extra = ["with open(p) as fh:\n    text = fh.read()", "std::fs::read_to_string(path)?",
         "A token like <|im_end|> inside a document.", "emoji 🎉 中文内容 " * 700, long_doc, ""]
t0 = time.perf_counter()
scores = llama.score("read a file in python", extra)
print("odd passages", [round(s, 4) for s in scores], f"{time.perf_counter() - t0:.1f}s", flush=True)
try:
    llama.score("word " * 3000, ["a"])
except ValueError as exc:
    print("long query:", exc)
llama.unload()
print("unloaded", not llama.is_loaded, flush=True)
if quick:
    raise SystemExit

rr.download_rerank_model()
torch_model = rr.Reranker(backend="torch", device="cpu")
words = lambda s: set(re.findall(r"\w+", s.lower()))
for lang in ("eng_Latn", "por_Latn"):
    path = hf_hub_download("facebook/belebele", f"data/{lang}.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    passages = list(dict.fromkeys(r["flores_passage"] for r in rows))
    random.seed(0)
    sample = random.sample(rows, 40)
    diffs, same_top, right = [], 0, {"llama": 0, "torch": 0}
    seconds = {"llama": 0.0, "torch": 0.0}
    for row in sample:
        gold, question = row["flores_passage"], row["question"]
        others = sorted((p for p in passages if p != gold), key=lambda p: -len(words(p) & words(question)))[:9]
        docs = [gold, *others]
        random.shuffle(docs)
        out = {}
        for name, model in (("llama", llama), ("torch", torch_model)):
            t0 = time.perf_counter()
            out[name] = model.score(question, docs)
            seconds[name] += time.perf_counter() - t0
            right[name] += docs[max(range(10), key=out[name].__getitem__)] == gold
        diffs += [abs(a - b) for a, b in zip(out["llama"], out["torch"])]
        same_top += max(range(10), key=out["llama"].__getitem__) == max(range(10), key=out["torch"].__getitem__)
    diffs.sort()
    print(f"RESULT {lang}: 40 questions x 10 passages; right first llama {right['llama']} torch {right['torch']}; "
          f"same top {same_top}; score diff mean {sum(diffs) / len(diffs):.4f} p95 {diffs[int(.95 * len(diffs))]:.4f} "
          f"max {diffs[-1]:.4f}; seconds llama {seconds['llama']:.0f} torch {seconds['torch']:.0f}", flush=True)
