"""Reuse GPU qualification only when its numerical implementation is identical."""
import ast
import hashlib
import json
from pathlib import Path
import shutil

from benchmarks.artifacts import write_json
from benchmarks.nonstationary.calibration import execution_fingerprint
from .protocol import fingerprint, fork_identity
from .state import load_state, save_state, file_digest, artifact_manifest


def numerical_signature(directory, core_sha):
    directory = Path(directory)
    tree = ast.parse((directory/'protocol.py').read_text())
    # Workload fitting can change without changing any data or learning method.
    tree.body = [node for node in tree.body if not isinstance(node,ast.FunctionDef) or node.name!='fit']
    return fingerprint({'core':core_sha,'protocol':ast.dump(tree,include_attributes=False),
        'files':{name:file_digest(directory/name) for name in ('engine.py','state.py','evaluation.py')},
        'tier':file_digest(directory/'tier.yaml') if (directory/'tier.yaml').exists() else
               file_digest(directory.parents[1]/'configs/tiers/novelgym_fork.yaml')})


def compatible_source(source, experiment):
    source = Path(source)
    path = source/'preparation/source_certificate.json'
    if not path.exists():
        return None
    certificate = json.loads(path.read_text())
    producer = json.loads((source/'experiment.json').read_text())
    snapshot = source/'preparation/source_code'
    if any(not (snapshot/name).is_file() or file_digest(snapshot/name)!=expected
           for name,expected in certificate['files'].items()):
        raise ValueError('qualification source snapshot changed')
    digest = hashlib.sha256(certificate['core_sha256'].encode())
    for name in sorted(n for n in certificate['files'] if n.endswith('.py')):
        digest.update(name.encode());digest.update((snapshot/name).read_bytes())
    digest.update((snapshot/'tier.yaml').read_bytes())
    if digest.hexdigest()!=producer['code_sha256'] or certificate['producer_code_sha256']!=producer['code_sha256']:
        raise ValueError('source snapshot does not reconstruct the qualified producer code')
    core = execution_fingerprint()
    # The wall-clock allowance does not enter rollout, scoring or optimization.
    source_protocol = {k:v for k,v in producer['protocol'].items() if k!='hours'}
    target_protocol = {k:v for k,v in experiment['protocol'].items() if k!='hours'}
    if (source_protocol!=target_protocol or producer['base_config']!=experiment['base_config']
            or numerical_signature(snapshot,certificate['core_sha256'])!=numerical_signature(Path(__file__).parent,core)):
        return None
    return producer,certificate


def reuse_qualification(root, protocol, experiment):
    """Import exact full states and evidence, preserving the original producer.

    Numerical code, tier, protocol, initializer and base configuration must match.
    Runtime versions/hardware are checked again by the fresh profiling worker.
    Each actual training branch still replays its baseline before any gradient.
    """
    source_info = experiment.get('prefix_source')
    if not source_info:
        return False
    source = Path(source_info['root'])
    compatible = compatible_source(source,experiment)
    if compatible is None:
        return False
    producer,certificate = compatible
    replay_path = source/'preparation/fork_replay.json'
    if not replay_path.exists():
        return False
    replay = json.loads(replay_path.read_text())
    if (not replay.get('passed') or replay.get('identity')!=producer['identity']
            or len(replay.get('memory_checks',[]))!=2 or not all(r['passed'] for r in replay['memory_checks'])):
        return False
    original_first = json.loads((source/'prefixes'/f's{protocol.seeds[0]}'/'state.json').read_text())
    if replay.get('applies_to_fork_sha256',replay['fork_sha256'])!=original_first['state_sha256']:
        raise ValueError('replay evidence belongs to a different source checkpoint')
    for seed in protocol.seeds:
        previous = source/'prefixes'/f's{seed}'
        state,manifest = load_state(previous/'state.pt',fork_identity(producer['identity'],seed))
        if manifest['seed']!=seed or not manifest['qualification']['passed']:
            raise ValueError('source qualification has the wrong seed or failed gate')
        directory = root/'prefixes'/f's{seed}'
        if (directory/'state.json').exists():
            load_state(directory/'state.pt',fork_identity(experiment['identity'],seed))
            continue
        directory.mkdir(parents=True,exist_ok=True)
        for path in previous.rglob('*'):
            relative = path.relative_to(previous)
            if path.is_file() and relative.as_posix() not in ('state.pt','state.json') and not path.name.endswith('.tmp'):
                target = directory/relative;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(path,target)
        origin = directory/'provenance'/producer['identity']
        write_json(origin/'experiment.json',producer);write_json(origin/'state.json',manifest)
        save_state(directory/'state.pt',state,{**manifest,'identity':fork_identity(experiment['identity'],seed),
            'producer':{'root':str(source),'identity':producer['identity'],'state_sha256':manifest['state_sha256'],
                        'numerically_identical_execution':True},
            'artifacts':{name:value for name,value in artifact_manifest(directory).items()
                         if name not in ('state.pt','state.json')}})
    destination = root/'preparation'
    write_json(destination/'qualification_source.json',{'producer':producer,'certificate':certificate,
        'source_root':str(source),'replay_artifact_sha256':file_digest(replay_path)})
    current_first = json.loads((root/'prefixes'/f's{protocol.seeds[0]}'/'state.json').read_text())
    write_json(destination/'fork_replay.json',{**replay,'identity':experiment['identity'],
        'applies_to_fork_sha256':current_first['state_sha256'],
        'producer':{'identity':producer['identity'],'artifact_sha256':file_digest(replay_path)},
        'note':'Reused exact replay and memory evidence under identical numerical code, configuration and full starting state; original fork_sha256 identifies the producer archive.'})
    return True
