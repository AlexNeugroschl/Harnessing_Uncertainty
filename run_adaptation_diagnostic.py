"""Run/resume the diagnostic, using its verified frozen code when available."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import subprocess
import sys


def linux_path(path):
    value = PureWindowsPath(str(path))
    if not value.drive or value.drive.startswith('\\\\'):
        raise ValueError('Expected a local Windows drive path')
    return '/mnt/'+value.drive[0].lower()+'/'+str(value.relative_to(value.anchor)).replace('\\', '/')


def frozen_command(argv, project_root=None):
    project_root = Path(project_root or Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', default='runs/nonstationary/adaptation_diagnostic')
    parser.add_argument('--source')
    known, remaining = parser.parse_known_args(argv)
    root = Path(known.root)
    if not root.is_absolute():
        root = project_root/root
    root = root.resolve()
    runtime = root/'runtime'
    entrypoint = runtime/'run_adaptation_diagnostic.py'
    if not entrypoint.exists():
        return None
    experiment = json.loads((root/'experiment.json').read_text())
    manifest = json.loads((runtime/'runtime_manifest.json').read_text())
    if manifest['diagnostic_identity'] != experiment['identity']:
        raise ValueError('Frozen code belongs to a different diagnostic')
    for name, expected in manifest['files'].items():
        path = runtime/name
        if (not path.resolve().is_relative_to(runtime.resolve()) or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
            raise ValueError('Frozen diagnostic runtime was changed')
    source = experiment['source']
    if known.source:
        if os.name == 'nt' and known.source.startswith('/mnt/'):
            source = known.source
        else:
            value = Path(known.source)
            value = value.resolve() if value.is_absolute() else (project_root/value).resolve()
            source = linux_path(value) if os.name == 'nt' else str(value)
    root_arg = linux_path(root) if os.name == 'nt' else str(root)
    return [sys.executable, '-u', str(entrypoint), '--source', source, '--root', root_arg, *remaining]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    command = frozen_command(argv)
    if command:
        return subprocess.call(command)
    from benchmarks.nonstationary.adaptation_diagnostic import main as run
    return run(argv)

if __name__ == '__main__':
    raise SystemExit(main())
