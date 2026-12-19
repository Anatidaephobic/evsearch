"""Build the Hugging Face distribution bundle at `dist/hf-text-lid-probe-v1/`."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "src" / "evsearch" / "assets"
DOCS = ROOT / "reports"
_SIBLING_HF = ROOT.parent / "embeddinggemma-2-text-lid-probe"
DIST = _SIBLING_HF if (_SIBLING_HF / ".git").is_dir() else ROOT / "dist" / "hf-text-lid-probe-v1"


def _sha256_bytes(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def build_bundle() -> Path:
    DIST.mkdir(parents=True, exist_ok=True)
    evals_dir = DIST / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)

    lid_npz = ASSETS / "text_lid_probe_v1.npz"
    role_npz = ASSETS / "text_role_probe_v1.npz"
    lid_report_src = DOCS / "text_lid_report_v1.json"
    role_report_src = DOCS / "text_role_report_v1.json"

    for req in (lid_npz, role_npz, lid_report_src, role_report_src):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required build artifact: {req}")

    shutil.copy2(lid_npz, DIST / lid_npz.name)
    shutil.copy2(role_npz, DIST / role_npz.name)
    shutil.copy2(lid_report_src, DIST / lid_report_src.name)
    shutil.copy2(role_report_src, DIST / role_report_src.name)

    for md_name in ("TEXT_PROBE_V1_RELEASE_EVAL.md", "TEXT_PROBE_V1_OOD_EVAL.md"):
        src_md = DOCS / "evals" / md_name  # optional; written by hand
        if src_md.is_file():
            txt = src_md.read_text(encoding="utf-8")
            txt = txt.replace("../../src/evsearch/assets/text_lid_probe_v1.npz", "../text_lid_probe_v1.npz")
            txt = txt.replace("../../src/evsearch/assets/text_role_probe_v1.npz", "../text_role_probe_v1.npz")
            # Strip repo-only links inside staged evals/ so every relative link resolves in dist/
            txt = re.sub(
                r"\[([^\]]+)\]\((?:v1/text_probe_v1_[^)]+\.json|\.\./\.\./scripts/eval_text_probe_ood\.py)\)",
                r"`\1`",
                txt,
            )
            (evals_dir / md_name).write_text(txt, encoding="utf-8")

    with np.load(lid_npz, allow_pickle=False) as lid:
        lid_classes = [str(c) for c in lid["classes"].tolist()]
        lid_tensors = {
            "W_eff": np.asarray(lid["W_eff"], dtype=np.float32),
            "b_eff": np.asarray(lid["b_eff"], dtype=np.float32),
            "class_thresholds": np.asarray(lid["class_thresholds"], dtype=np.float32),
        }
        tap_layer = int(lid["tap_layer"].item()) if "tap_layer" in lid else 2
        tap_point = str(lid["tap_point"].item()) if "tap_point" in lid else "layer_02"
        pooling = str(lid["pooling"].item()) if "pooling" in lid else "body_mean_l2"
        window_tokens = int(lid["window_tokens"].item()) if "window_tokens" in lid else 64
        hop_tokens = int(lid["hop_tokens"].item()) if "hop_tokens" in lid else 32
        single_window_max = int(lid["single_window_max"].item()) if "single_window_max" in lid else 80

    with np.load(role_npz, allow_pickle=False) as role:
        role_classes = [str(c) for c in role["classes"].tolist()]
        role_tensors = {
            "role_W_eff": np.asarray(role["W_eff"], dtype=np.float32),
            "role_b_eff": np.asarray(role["b_eff"], dtype=np.float32),
            "role_class_thresholds": np.asarray(role["class_thresholds"], dtype=np.float32),
        }

    safetensors_path = DIST / "model.safetensors"
    save_file(
        {**lid_tensors, **role_tensors},
        str(safetensors_path),
        metadata={
            "format_version": "1",
            "base_model": "google/embeddinggemma-2",
            "tap_point": tap_point,
            "tap_layer": str(tap_layer),
            "pooling": pooling,
            "lid_classes": json.dumps(lid_classes),
            "role_classes": json.dumps(role_classes),
            "min_prose_tokens": "5",
            "bayesian_prior_tokens": "6.0",
            "unicode_normalization": "NFC",
        },
    )
    os.chmod(safetensors_path, 0o644)
    pycache = DIST / "__pycache__"
    if pycache.exists():
        shutil.rmtree(pycache)

    lid_report = json.loads(lid_report_src.read_text(encoding="utf-8"))
    role_report = json.loads(role_report_src.read_text(encoding="utf-8"))

    sf_sha, sf_bytes = _sha256_bytes(safetensors_path)
    lid_sha, lid_bytes = _sha256_bytes(DIST / lid_npz.name)
    role_sha, role_bytes = _sha256_bytes(DIST / role_npz.name)

    cfg = {
        "format_version": "1",
        "base_model": "google/embeddinggemma-2",
        "architecture": "linear_probe_text_l02",
        "tap_point": tap_point,
        "tap_layer": tap_layer,
        "pooling": pooling,
        "feature_dim": int(lid_tensors["W_eff"].shape[1]),
        "num_classes": len(lid_classes),
        "classes": lid_classes,
        "id2label": {str(i): c for i, c in enumerate(lid_classes)},
        "label2id": {c: i for i, c in enumerate(lid_classes)},
        "role_num_classes": len(role_classes),
        "role_classes": role_classes,
        "role_id2label": {str(i): c for i, c in enumerate(role_classes)},
        "role_label2id": {c: i for i, c in enumerate(role_classes)},
        "window_tokens": window_tokens,
        "hop_tokens": hop_tokens,
        "single_window_max": single_window_max,
        "min_prose_tokens": 5,
        "bayesian_prior_tokens": 6.0,
        "unicode_normalization": "NFC",
        "social_wrapper_masking": "opt_in",
        "selected_C": lid_report.get("selected_C"),
        "temperature": lid_report.get("temperature"),
        "role_selected_C": role_report.get("selected_C"),
        "role_temperature": role_report.get("temperature"),
        "threshold_policy": "uniform_calibrated_0.65 (length-scaled n0=6.0)",
        "artifacts": {
            "model.safetensors": {"sha256": sf_sha, "bytes": sf_bytes},
            "text_lid_probe_v1.npz": {"sha256": lid_sha, "bytes": lid_bytes},
            "text_role_probe_v1.npz": {"sha256": role_sha, "bytes": role_bytes},
        },
    }
    (DIST / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return DIST


if __name__ == "__main__":
    out = build_bundle()
    print(f"Built HF bundle at {out}")
