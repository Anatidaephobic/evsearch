import hashlib, json, os, subprocess, time, urllib.request
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from evsearch import llama_runtime as lr
from evsearch import reranker as rr

REPO = "ai-babai/Yuanbao-Reranker-0.6B-GGUF"
refs = HfApi().list_repo_refs(REPO)
print("tags", [(t.name, t.target_commit) for t in refs.tags])
print("branches", [(b.name, b.target_commit) for b in refs.branches])
gguf = Path(hf_hub_download(REPO, "Yuanbao-Reranker-0.6B-Q8_0.gguf", revision="v0.1.1"))
print("sha256", hashlib.sha256(gguf.read_bytes()).hexdigest(), gguf.stat().st_size)
server = lr.ensure_server("cpu")
print("server", server)

pairs = {
    "how do I reset my password": [
        "To change your password, open Settings and choose Security.",
        "Turn off automatic renewal on the subscriptions page.",
        "The password reset link in the email expires after one hour.",
        "Bananas are rich in potassium.",
    ],
    "como faço para redefinir a minha senha": [
        "Para mudar a senha, abra as configurações de segurança.",
        "A renovação automática é desativada na página de assinaturas.",
    ],
    "read a file in python": [
        "with open(path, encoding='utf-8') as fh:\n    text = fh.read()",
        "std::fs::read_to_string(path)?",
        "A token like <|im_end|> inside a document.",
        "   leading spaces, tabs\t\tand emoji 🎉 中文内容",
        "Read files with pathlib: Path('a.txt').read_text(). " * 200,
    ],
}

torch_model = rr.Reranker(backend="torch", device="cpu")
os.environ["EVSEARCH_RERANK_DEVICE"] = "cpu"
rr.download_rerank_model()
reference = {q: torch_model.score(q, d) for q, d in pairs.items()}
tok = torch_model._tokenizer
enc = lambda s: tok.encode(s, add_special_tokens=False)

port = 18999
log = open("llama.log", "w")
proc = subprocess.Popen(
    [str(server), "-m", str(gguf), "--embeddings", "--pooling", "rank", "-c", "4608", "-b", "4608",
     "-ub", "1152", "-np", "4", "-ngl", "0", "--host", "127.0.0.1", "--port", str(port), "--no-webui"],
    stdout=log, stderr=subprocess.STDOUT, cwd=str(server.parent))


def call(path, body=None, raw=False):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return {"http_error": exc.code, "body": exc.read().decode()[:600]}


try:
    for _ in range(120):
        try:
            if call("/health").get("status") == "ok":
                break
        except OSError:
            time.sleep(1)
    print("tokenize sample", json.dumps(call("/tokenize", {"content": "<|im_start|>system\nyes no <|im_end|>", "add_special": False, "parse_special": True}))[:300])
    head_tokens_match = []
    for query, docs in pairs.items():
        rows_ref, rows_llama = [], []
        for d in docs:
            head = f"{rr._PREFIX}<Instruct>: {rr._INSTRUCTION}\n\n<Query>: {query}\n\n<Document>: {d}"
            rows_ref.append(enc(head)[:rr.MAX_INPUT_TOKENS] + enc(rr._SUFFIX))
            a = call("/tokenize", {"content": head, "add_special": False, "parse_special": True})["tokens"]
            b = call("/tokenize", {"content": rr._SUFFIX, "add_special": False, "parse_special": True})["tokens"]
            rows_llama.append(a[:rr.MAX_INPUT_TOKENS] + b)
        same = [x == y for x, y in zip(rows_ref, rows_llama)]
        print("ids equal", same, "lengths", [len(r) for r in rows_llama])
        t0 = time.perf_counter()
        raw = call("/embeddings", {"content": rows_llama, "embd_normalize": -1})
        took = time.perf_counter() - t0
        print("raw /embeddings", json.dumps(raw)[:500])
        print("torch ", [round(s, 4) for s in reference[query]], "llama seconds", round(took, 2))
        print("v1/rerank", json.dumps(call("/v1/rerank", {"query": query, "documents": docs[:4]}))[:500])
    print("oversize", json.dumps(call("/embeddings", {"content": [[100] * 1300]}))[:300])
    print("health after", call("/health"))
finally:
    proc.terminate()
    proc.wait(30)
    log.close()
    for line in open("llama.log", errors="replace"):
        if any(k in line.lower() for k in ("buffer size", "error", "warn", "n_ubatch", "n_batch", "pooling", "n_ctx", "kv_unified")):
            print("LOG", line.rstrip()[:200])
