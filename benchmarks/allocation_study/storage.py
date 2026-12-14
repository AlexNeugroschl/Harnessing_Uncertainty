"""Atomic audit data and resumable evaluation chunks bound to full model states."""
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import time

from benchmarks.artifacts import write_json
from benchmarks.confidence.protocol import digest, verify_artifacts
from benchmarks.nonstationary.forked.state import file_digest, artifact_manifest, object_digest


class SessionFinished(Exception):
    """Clean stop at a committed round or evaluation chunk boundary."""


def require_time(deadline, reserve=180.):
    if deadline is not None and time.monotonic()+reserve >= deadline:
        raise SessionFinished('Not enough session time to begin another atomic work unit')


def write_audit(path, trajectories, measurements):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = [{'task': task, 'occurrence': occurrence, 'turn': turn, **value}
               for (task, occurrence, turn), value in measurements.items()]
    payload = json.dumps({'trajectories': [asdict(t) for t in trajectories], 'probes': records},
                         separators=(',', ':'), allow_nan=False).encode()
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as output:
        with gzip.GzipFile(fileobj=output, mode='wb', mtime=0, filename='') as zipped:
            zipped.write(payload)
    temporary.replace(path)
    return file_digest(path)


def evaluate_cell(engine, state, tasks, temperature, directory, study, *, deadline=None):
    from benchmarks.confidence.engine import observe
    directory = Path(directory)
    expected = {'identity': study['identity'], 'state_sha256': object_digest(state),
                'tasks': list(tasks), 'temperature': temperature,
                'sampling_seed': study['design']['sampling_seed']}
    signature = digest(expected)
    final = directory/'cell.json'
    if final.exists():
        result = json.loads(final.read_text())
        if result['signature'] != signature:
            raise ValueError('Evaluation cell changed its state, tasks or sampling stream')
        verify_artifacts(directory, result['artifacts'])
        return result
    records, seconds = [], 0.
    artifacts = {}
    for start in range(0, len(tasks), engine.cfg.eval.batch_envs):
        chunk = tasks[start:start+engine.cfg.eval.batch_envs]
        path = directory/f'chunk_{start:04d}.json'
        chunk_expected = {'signature': signature, 'start': start, 'tasks': chunk}
        if path.exists():
            row = json.loads(path.read_text())
            if row['checksum'] != digest({k: v for k, v in row.items() if k != 'checksum'}):
                raise ValueError('Committed evaluation chunk checksum changed')
            if any(row[k] != v for k, v in chunk_expected.items()):
                raise ValueError('Committed evaluation chunk belongs to a different panel')
        else:
            require_time(deadline)
            with engine.policy.without_probes():
                score = observe(engine, state, chunk, temperature, study['design']['sampling_seed'])
            row = {**chunk_expected, 'score': score}
            row['checksum'] = digest(row)
            write_json(path, row)
        score = row['score']
        if (score['state_sha256'] != expected['state_sha256'] or score['temperature'] != temperature
                or score['sampling_seed'] != expected['sampling_seed']
                or [r['task'] for r in score['per_task']] != chunk
                or score['success'] != sum(bool(r['won']) for r in score['per_task'])/len(chunk)):
            raise ValueError('Evaluation chunk ledger changed')
        records.extend(score['per_task'])
        seconds += score['seconds']
        artifacts[path.name] = file_digest(path)
    result = {**expected, 'signature': signature, 'per_task': records,
              'success': sum(bool(r['won']) for r in records)/len(records),
              'seconds': seconds, 'artifacts': artifacts}
    write_json(final, result)
    return result


def save_adapter(engine, state, directory, study):
    directory = Path(directory)
    marker = directory/'saved.json'
    signature = object_digest(state['weights'])
    if marker.exists():
        data = json.loads(marker.read_text())
        if data['identity'] != study['identity'] or data['weights_sha256'] != signature:
            raise ValueError('Saved adapter belongs to a different policy')
        verify_artifacts(directory, data['artifacts'])
        return
    engine.restore(state)
    engine.policy.save(str(directory))
    write_json(marker, {'identity': study['identity'], 'weights_sha256': signature,
                       'artifacts': artifact_manifest(directory)})


def immutable_manifest(directory):
    return {k: v for k, v in artifact_manifest(directory).items()
            if k not in ('status.json', 'trained.json')}
