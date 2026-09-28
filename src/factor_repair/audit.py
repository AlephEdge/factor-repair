"""Local, timestamped experiment records; credentials are never persisted."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def append_event(path: Path, event: dict) -> None:
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'timestamp': utc_now(), **event}, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def artifact_manifest(root: Path) -> dict:
    files = {}
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name != 'artifacts.json' and not path.name.endswith('.tmp'):
            files[str(path.relative_to(root))] = {
                'bytes': path.stat().st_size,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    return {'created_at': utc_now(), 'files': files}


def verify_artifacts(root: Path) -> dict:
    root = Path(root)
    expected = json.loads((root / 'artifacts.json').read_text())['files']
    actual = artifact_manifest(root)['files']
    if expected != actual:
        changed = sorted(name for name in set(expected) | set(actual)
                         if expected.get(name) != actual.get(name))
        raise ValueError(f'Run artifacts changed or missing: {changed}')
    return {'status': 'verified', 'files': len(actual)}
