"""Evaluate unchanged MLX v2 on independently labeled ASCEND and MUSDB18 samples.

No audio,
transcripts or speaker IDs are written. Supply the pinned public dataset files.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

import numpy as np
import pyarrow.parquet as pq
from scipy.io import wavfile

from eval_probe_multilingual_v2 import MODEL, MODEL_REV, SR, digest, rms, summarize
from evsearch.audio_probe import V2_PROBE_PATH
from evsearch.engine import EmbeddingEngine, resolve_local_model_path

ASCEND_SHA = 'a4c81d2b5ed6124f052089a695972808c16e0ce0c365ec9773c5d1a8fcf043a7'
MUSDB_SHA = '365f66acffc57282e474a4c24b32afec3678258c50b8d45646ac849b0a287df3'


def verify(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Source digest mismatch: {path}')


def infer(engine, audio, **fields):
    p, = engine.classify_audio([audio])
    assert p.format_version in ('2', '3')
    return dict(**fields, label=p.label, detected=p.detected_languages, pure_en=p.is_pure_english_speech,
                has_en=p.has_english_speech, speech=p.has_speech, primary=p.primary_language,
                language_confident=p.language_confident, has_music=p.has_music)


def ascend(engine, path):
    verify(path, ASCEND_SHA)
    rows = []
    table = pq.ParquetFile(path)
    for batch in table.iter_batches(batch_size=8, columns=['id', 'duration', 'language', 'transcription', 'audio']):
        for row in batch.to_pylist():
            lang, text = row['language'], row['transcription']
            if not 0 < row['duration'] <= 30:
                continue  # do not label a truncated utterance from the full transcript
            raw = row['audio']['bytes']
            sr, x = wavfile.read(io.BytesIO(raw))
            assert sr == SR and x.ndim == 1 and x.dtype == np.int16
            # Corpus 'mixed' includes borrowings and fillers. Predeclare a harder-to-
            # satisfy transcript evidence criterion; not a substitute for a listener.
            han = len(re.findall(r'[\u4e00-\u9fff]', text))
            words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())
            phrase_support = han >= 4 and len({w for w in words if w not in {'uh','um','ah','oh','hmm','mm','erm','yeah','ok','okay'}}) >= 3
            expected = {'mixed':['en','zh'], 'en':['en'], 'zh':['zh']}[lang]
            rows.append(infer(engine, x.astype(np.float32)/32768, case=row['id'], group=lang,
                              expected=expected, seconds=round(len(x)/sr,3), phrase_support=phrase_support))
    def metrics(rs):
        if not rs: return {'n':0}
        # ASCEND does not annotate which language is the minority. Do not use
        # the controlled-mixture evaluator's minority column here.
        m = summarize(rs)
        for key in ('minority_detected','minority_recall','mixed'): m.pop(key)
        return m
    groups = {lang:metrics([r for r in rows if r['group']==lang]) for lang in ('mixed','en','zh')}
    for name, test in [('mixed_phrase_support', lambda r:r['phrase_support']),
                       ('mixed_le6s', lambda r:r['seconds']<=6), ('mixed_gt6s', lambda r:r['seconds']>6)]:
        groups[name] = metrics([r for r in rows if r['group']=='mixed' and test(r)])
    return dict(source='CAiRE/ASCEND', revision='737e9800ae31be9932ba8464c80366559bd28424',
                split='test', source_sha256=ASCEND_SHA, groups=groups, excluded=table.metadata.num_rows-len(rows), cases=rows)


def ffmpeg(path, streams):
    cmd=['ffmpeg','-nostdin','-loglevel','error','-i',str(path)]
    if len(streams)==1: cmd += ['-map',f'0:a:{streams[0]}']
    else: cmd += ['-filter_complex',''.join(f'[0:a:{s}]' for s in streams)+f'amix=inputs={len(streams)}:normalize=0[out]', '-map','[out]']
    cmd += ['-ac','1','-ar',str(SR),'-f','f32le','pipe:1']
    return np.frombuffer(subprocess.check_output(cmd, timeout=30), dtype='<f4')


def music(engine, path):
    verify(path, MUSDB_SHA)
    rows, excluded = [], []
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as z:
        track = Path(tmp)/'track.mp4'
        for info in sorted(z.infolist(),key=lambda info: info.filename):
            if not info.filename.startswith('test/') or not info.filename.endswith('.stem.mp4'): continue
            track.write_bytes(z.read(info))
            # MUSDB stream 0: artistic mix; streams 1,2,3: drums, bass, other;
            # stream 4: isolated vocal. Same center 5s for mix and accompaniment.
            vox, acc, mix = (ffmpeg(track, ids) for ids in ([4],[1,2,3],[0]))
            n = min(map(len,(vox,acc,mix)))
            start = (n-5*SR)//2
            if start < 0: raise ValueError('Unexpected short MUSDB sample')
            vox, acc, mix = (x[start:start+5*SR] for x in (vox,acc,mix))
            active = sum(rms(v)>0.01 for v in np.split(vox,10))
            if active<6 or rms(acc)<0.01:
                excluded.append(info.filename); continue
            probe = engine._maybe_get_audio_probe()
            acc_expected = 'music' if probe is not None and probe.format_version == '3' else 'non_speech'
            for group, x, label in [('vocal_mix',mix,'music'),('accompaniment',acc,acc_expected)]:
                rows.append(infer(engine,x,case=info.filename,group=group,expected_label=label,
                                  vocal_active_halfseconds=active, offset_samples=start))
    groups={}
    for g in ('vocal_mix','accompaniment'):
        rs=[r for r in rows if r['group']==g]
        groups[g]=dict(n=len(rs),correct=sum(r['label']==r['expected_label'] for r in rs),
                       speech=sum(r['speech'] for r in rs),inclusive_en=sum(r['has_en'] for r in rs),
                       strict_en_false_pass=sum(r['pure_en'] for r in rs))
    return dict(source='sigsep/sigsep-mus-db MUSDB18-7-STEMS.zip',release='v0.4.0',split='test',
                source_sha256=MUSDB_SHA, excluded=excluded, groups=groups, cases=rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--probe',type=Path,default=V2_PROBE_PATH)
    ap.add_argument('--ascend',type=Path); ap.add_argument('--musdb',type=Path)
    ap.add_argument('--out-dir',type=Path,default=Path('reports/evals'))
    args=ap.parse_args()
    if not (args.ascend or args.musdb): ap.error('supply at least one dataset')
    probe_path = args.probe.resolve()
    snapshot=resolve_local_model_path(MODEL)
    if snapshot.name!=MODEL_REV: raise RuntimeError(f'Unexpected MLX snapshot: {snapshot}')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    engine=EmbeddingEngine(model_id=str(snapshot),probe_path=probe_path)
    try:
        for name,path,run in [('music',args.musdb,music),('codeswitch',args.ascend,ascend)]:
            if path is None: continue
            report=run(engine,path)
            report.update(probe_sha256=digest(probe_path.read_bytes()),model=MODEL,model_revision=MODEL_REV,
                          script_sha256=digest(Path(__file__).read_bytes()))
            (args.out_dir/f'audio_probe_v2_{name}.json').write_text(json.dumps(report,indent=1,sort_keys=True)+'\n')
            print(name, {k:{m:n for m,n in v.items() if m in ('n','strict_en_false_pass','correct','exact','speech')} for k,v in report['groups'].items()},flush=True)
    finally:
        engine.unload()


if __name__=='__main__':
    main()
