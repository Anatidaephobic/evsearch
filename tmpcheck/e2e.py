"""Index this repo and search it with a running server, llama.cpp on the processor."""
import json, os, subprocess, time, urllib.request

env = dict(os.environ, EVSEARCH_BACKEND="llama", EVSEARCH_LLAMA_FLAVOR="cpu", EVSEARCH_RERANK_DEVICE="cpu",
           EVSEARCH_DATA_DIR=os.path.abspath("e2e-data"))
run = lambda *a: subprocess.run(["uv", "run", "--no-sync", "evsearch", *a], env=env, check=True)
files = os.path.expanduser("~/e2e-files")
os.makedirs(files, exist_ok=True)
for name in ("README.md", "src/evsearch/reranker.py", "src/evsearch/search_rerank.py", "src/evsearch/store_v2.py"):
    with open(name, "rb") as src, open(os.path.join(files, os.path.basename(name)), "wb") as dst:
        dst.write(src.read())
run("pull")
run("pull", "--reranker")
db = os.path.abspath("e2e-data/idx.db")
run("index", "--deep", "--quiet", "--db", db, files)
server = subprocess.Popen(["uv", "run", "--no-sync", "evsearch", "serve", "--port", "8187", "--db", db,
                           "--state-dir", "e2e-data/state", "--watch-config", "e2e-data/watch.json"], env=env)


def call(path, body=None):
    req = urllib.request.Request("http://127.0.0.1:8187" + path, None if body is None else json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.load(resp)


try:
    for _ in range(120):
        try:
            call("/health")
            break
        except OSError:
            time.sleep(1)
    print("RESULT setup", call("/v1/rerank/setup"))
    query = {"query": "read the text of a chunk from the index", "top_k": 20, "scope": "all"}
    for rerank in (False, True):
        t0 = time.perf_counter()
        answer = call("/v1/search", dict(query, rerank=rerank))
        print(f"RESULT rerank={rerank} {time.perf_counter() - t0:.1f}s reranked={answer['reranked']} "
              f"available={answer['rerank_available']} moved={sum('rerank_score' in h for h in answer['hits'])} "
              f"top={[h['file_name'] for h in answer['hits'][:3]]}")
    print("RESULT route", call("/v1/rerank", {"query": "capital of China", "documents": ["Paris is in France.", "Beijing is the capital of China."]}))
    print("RESULT unload", call("/v1/unload", {}))
finally:
    server.terminate()
    server.wait(60)
