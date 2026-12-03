"""Content-verified complete forks; original experiment artifacts are immutable."""
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from benchmarks.artifacts import write_json


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def object_digest(value):
    """Canonical fingerprints include tensor values, types and collection order."""
    digest = hashlib.sha256()
    def add(v):
        digest.update(type(v).__name__.encode()+b':')
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            digest.update(str((t.dtype,tuple(t.shape))).encode())
            digest.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, np.ndarray):
            digest.update(str((v.dtype,v.shape)).encode()); digest.update(v.tobytes())
        elif isinstance(v, dict):
            for key in sorted(v, key=lambda k:(type(k).__name__,repr(k))):
                add(key); add(v[key])
        elif isinstance(v,(list,tuple)):
            for item in v:
                add(item)
        else:
            digest.update(repr(v).encode())
        digest.update(b'\x00')
    add(value)
    return digest.hexdigest()


def cpu_tree(value):
    if isinstance(value,torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value,dict):
        return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):
        return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):
        return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)


def capture(policy, optimizer, task_rng, update_rng, history):
    return {'schema':1,
        'weights':{n:p.detach().cpu().clone() for n,p in policy.model.named_parameters() if p.requires_grad},
        'optimizer':cpu_tree(optimizer.state_dict()), 'task_rng':copy.deepcopy(task_rng.bit_generator.state),
        'update_rng':copy.deepcopy(update_rng.bit_generator.state), 'history':copy.deepcopy(history),
        'python_rng':random.getstate(), 'numpy_rng':np.random.get_state(),
        'torch_rng':torch.random.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore(state, policy, optimizer, task_rng, update_rng):
    if state['schema'] != 1:
        raise ValueError('unsupported fork state schema')
    parameters = {n:p for n,p in policy.model.named_parameters() if p.requires_grad}
    if parameters.keys()!=state['weights'].keys():
        raise ValueError('fork weights do not match the trainable model')
    with torch.no_grad():
        for name,parameter in parameters.items():
            parameter.copy_(state['weights'][name])
    optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
    optimizer.zero_grad(set_to_none=True)
    task_rng.bit_generator.state = copy.deepcopy(state['task_rng'])
    update_rng.bit_generator.state = copy.deepcopy(state['update_rng'])
    random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
    torch.random.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    actual = capture(policy, optimizer, task_rng, update_rng, state['history'])
    if any(object_digest(actual[k])!=object_digest(state[k]) for k in ('weights','optimizer','task_rng','update_rng')):
        raise RuntimeError('restored fork differs from saved weights, optimizer, or data streams')


def save_state(path, state, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix('.pt.tmp')
    torch.save(state,temporary)
    temporary.replace(path)
    manifest = {**metadata,'schema':1,'state_sha256':file_digest(path),
                'weights_sha256':object_digest(state['weights']),
                'optimizer_sha256':object_digest(state['optimizer']),
                'rng_sha256':object_digest({k:state[k] for k in ('task_rng','update_rng','python_rng','numpy_rng','torch_rng','cuda_rng')})}
    write_json(path.with_suffix('.json'),manifest)
    return manifest


def load_state(path, expected_identity):
    path = Path(path)
    manifest = json.loads(path.with_suffix('.json').read_text())
    if manifest['identity']!=expected_identity or file_digest(path)!=manifest['state_sha256']:
        raise ValueError('shared fork state or its training identity changed')
    if any(not (path.parent/name).is_file() or file_digest(path.parent/name)!=expected
           for name,expected in manifest.get('artifacts',{}).items()):
        raise ValueError('shared prefix qualification evidence changed')
    # Only our local, content-verified training-state archives are accepted.
    state = torch.load(path,map_location='cpu',weights_only=False)
    if object_digest(state['weights'])!=manifest['weights_sha256'] or object_digest(state['optimizer'])!=manifest['optimizer_sha256']:
        raise ValueError('fork tensor fingerprints do not match the manifest')
    return state,manifest


def verify_complete(directory, identity, updates):
    directory = Path(directory)
    marker = json.loads((directory/'complete.json').read_text())
    if marker['identity']!=identity or marker['updates']!=updates:
        raise ValueError('completed branch identity or update budget changed')
    if directory.name!=f"{marker['schedule']}_{marker['treatment']}_s{marker['seed']}":
        raise ValueError('completed branch belongs to a different condition or seed')
    if not marker.get('artifacts') or any(
            not (directory/name).is_file() or file_digest(directory/name)!=expected
            for name,expected in marker['artifacts'].items()):
        raise ValueError('completed branch artifact is missing or changed')
    return marker


def artifact_manifest(directory):
    directory = Path(directory)
    return {p.relative_to(directory).as_posix():file_digest(p) for p in sorted(directory.rglob('*'))
            if p.is_file() and p.name!='complete.json' and not p.name.endswith('.tmp')}
