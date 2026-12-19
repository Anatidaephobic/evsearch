"""Frozen-probe release diagnostic on FLEURS read speech and controlled mixtures.

Run locally: uv run python scripts/eval_probe_multilingual_v2.py
Downloads only prefixes of public test archives. Does not extract files, train,
change gates, or distribute audio. Each report includes source and output IDs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform
import tarfile

import numpy as np
import requests
from scipy.io import wavfile

from evsearch.audio_probe import DEFAULT_PROBE_PATH, V2_CLASSES, V2_PROBE_PATH
from evsearch.engine import EmbeddingEngine, resolve_local_model_path

REV = '70bb2e84b976b7e960aa89f1c648e09c59f894dd'
MODEL = 'mlx-community/embeddinggemma-2-8bit'
MODEL_REV = '7505ef2f8ddef45efef6d060865f27989b3c9cec'
CONFIGS = dict(zip(V2_CLASSES[:17], ('en_us pt_br es_419 fr_fr de_de it_it nl_nl pl_pl ru_ru '
                                     'uk_ua tr_tr ar_eg hi_in cmn_hans_cn ja_jp ko_kr vi_vn').split(), strict=True))
# None of these three languages was named or used as a training catch-all.
CONFIGS.update({'hu': 'hu_hu', 'ro': 'ro_ro', 'da': 'da_dk'})
PAIRS = [('en', 'pt'), ('pt', 'es'), ('ru', 'uk'), ('de', 'nl'), ('ja', 'ko'), ('hi', 'en')]
SR, N = 16000, 4


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fetch(lang_cfg):
    lang, cfg = lang_cfg
    url = f'https://huggingface.co/datasets/google/fleurs/resolve/{REV}/data/{cfg}/audio/test.tar.gz'
    picked, valid = [], 0
    with requests.get(url, stream=True, timeout=(10, 45)) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode='r|gz') as tar:
            for entry in tar:
                if not entry.isfile() or not entry.name.endswith('.wav'):
                    continue
                if entry.size > 16 * 1024**2:
                    raise ValueError(f'Oversized member: {entry.name}')
                with tar.extractfile(entry) as f:
                    raw = f.read()
                sr, wave = wavfile.read(io.BytesIO(raw))
                if sr != SR or wave.ndim != 1:
                    raise ValueError(f'Unexpected audio format: {entry.name}')
                if wave.dtype.kind == 'i':
                    wave = wave.astype(np.float32) / float(-np.iinfo(wave.dtype).min)
                else:
                    assert wave.dtype.kind == 'f'
                wave = wave[:12 * SR].astype(np.float32)
                if len(wave) < SR or not np.isfinite(wave).all() or rms(wave) <= 0.003:
                    continue
                valid += 1
                # Trainer used only first 60 valid test clips per named language.
                if valid <= 60 or len(wave) < 8 * SR:
                    continue
                picked.append((wave, {'config': cfg, 'member': entry.name,
                                       'valid_ordinal': valid, 'sha256': digest(raw)}))
                if len(picked) == N:
                    break
    if len(picked) != N:
        raise ValueError(f'Insufficient usable audio: {cfg}')
    print(f'{cfg}: {N} source clips', flush=True)
    return lang, picked


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


def crop(w, seconds):
    """Center crop; labels are inherited, not hand-aligned to voiced frames."""
    size = int(seconds * SR)
    start = (len(w) - size) // 2
    assert start >= 0
    return w[start:start + size]


def bed(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(24 * SR) / SR
    hz = rng.choice([110., 130.81, 146.83, 164.81], 6)[np.arange(len(t)) // (4 * SR)]
    phase = 2 * np.pi * np.cumsum(hz) / SR
    x = sum(np.sin(r * phase) for r in (1, 1.25, 1.5)) * (0.65 + 0.35 * np.cos(4 * np.pi * t))
    x += 0.18 * rng.standard_normal(len(t))
    return (0.08 * x / rms(x)).astype(np.float32)


def cases(bank):
    for i in range(N):
        for lang in CONFIGS:
            w, _ = bank[lang][i]
            label = lang if lang in V2_CLASSES else 'other_speech'
            yield ('mono' if label == lang else 'unseen', f'{lang}{i}', [label], crop(w, 8))
        for a, b in PAIRS:
            major, minor = (a, b) if i % 2 == 0 else (b, a)
            x = crop(bank[major][i][0], 8)
            for sec in (1, 3, 6):
                y = crop(bank[minor][i][0], sec)
                for lead in (True, False):
                    name = f'{major}{i}:8+{minor}{i}:{sec}:minor_{"first" if lead else "last"}'
                    yield f'mixed_{sec}s', name, [major, minor], np.concatenate((y, x) if lead else (x, y))
        backing = bed(i)
        yield 'instrumental_control', f'bed{i}', [], backing
        for lang in ('en', 'pt'):
            phrase = crop(bank[lang][i][0], 3.5)
            for snr in (-6, 0, 6):
                x = backing.copy()
                start = (8 + i) * SR
                overlap = x[start:start + len(phrase)]
                overlap += phrase * (rms(overlap) / rms(phrase) * 10 ** (snr / 20))
                x /= max(1., np.abs(x).max())
                yield f'sparse_{snr:+d}dB', f'{lang}{i}+bed{i}@{snr}', [lang], x


def summarize(rows):
    tp = fp = fn = exact = pure_fp = pure_neg = pure_tp = pure_pos = minority = n_mixed = 0
    by_lang = {}
    for r in rows:
        ref, pred = set(r['expected']), set(r['detected'])
        exact += ref == pred
        tp += len(ref & pred); fp += len(pred - ref); fn += len(ref - pred)
        for lang in ref | pred:
            v = by_lang.setdefault(lang, dict(tp=0, fp=0, fn=0))
            v['tp'] += lang in ref & pred
            v['fp'] += lang in pred - ref
            v['fn'] += lang in ref - pred
        if ref == {'en'}:
            pure_pos += 1
            pure_tp += r['pure_en']
        else:
            pure_neg += 1
            pure_fp += r['pure_en']
        if len(ref) == 2:
            n_mixed += 1
            minority += r['expected'][1] in pred
    def rate(a, b):
        return round(a / b, 4) if b else None
    for v in by_lang.values():
        v.update(precision=rate(v['tp'], v['tp'] + v['fp']), recall=rate(v['tp'], v['tp'] + v['fn']))
    return dict(n=len(rows), exact=exact, exact_rate=rate(exact, len(rows)), tag_tp=tp, tag_fp=fp, tag_fn=fn,
                micro_precision=rate(tp, tp+fp), micro_recall=rate(tp, tp+fn), per_language=by_lang,
                minority_detected=minority, mixed=n_mixed, minority_recall=rate(minority, n_mixed),
                strict_en_false_pass=pure_fp, strict_en_negatives=pure_neg, strict_en_tp=pure_tp,
                strict_en_positives=pure_pos)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--probe', type=Path, default=V2_PROBE_PATH)
    ap.add_argument('--output', type=Path, default=Path('reports/evals/audio_probe_v2_multilingual.json'))
    args = ap.parse_args()
    probe_path = args.probe.resolve()
    with ThreadPoolExecutor(max_workers=3) as pool:
        bank = dict(pool.map(fetch, CONFIGS.items()))
    model_dir = resolve_local_model_path(MODEL)
    if model_dir.name != MODEL_REV:
        raise RuntimeError(f'Expected MLX snapshot {MODEL_REV}, got {model_dir}')
    engine = EmbeddingEngine(model_id=str(model_dir), probe_path=probe_path)
    rows = []
    try:
        for group, name, gold, x in cases(bank):
            p, = engine.classify_audio([x])
            assert p.format_version in ('2', '3')
            rows.append(dict(group=group, case=name, expected=gold, detected=p.detected_languages,
                             primary=p.primary_language, label=p.label, pure_en=p.is_pure_english_speech,
                             has_en=p.has_english_speech, language_confident=p.language_confident,
                             has_music=p.has_music, speech_ratio=p.speech_ratio))
    finally:
        engine.unload()
    report = dict(dataset='google/fleurs', split='test', dataset_revision=REV, upstream_license='CC-BY-4.0',
                  model=MODEL, model_revision=MODEL_REV, probe_sha256=digest(probe_path.read_bytes()),
                  probe_format_version=rows[0] and p.format_version,
                  script_sha256=digest(Path(__file__).read_bytes()), platform=platform.machine(),
                  versions={p:version(p) for p in ['mlx','mlx-vlm','numpy','scipy','transformers']},
                  sources={l:[s for _,s in clips] for l,clips in bank.items()},
                  groups={g:summarize([r for r in rows if r['group']==g]) for g in sorted({r['group'] for r in rows})},
                  cases=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    for g, s in report['groups'].items():
        print(g, {k:s[k] for k in ('n','exact','micro_precision','micro_recall','minority_recall','strict_en_false_pass')})


if __name__ == '__main__':
    main()
