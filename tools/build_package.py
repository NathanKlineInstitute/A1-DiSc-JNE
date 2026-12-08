"""Build a deterministic ModelDB archive from an authenticated Git commit.

Explicit allowlist packaging; scientific execution is unchanged.
"""
import argparse, hashlib, io, json, subprocess, tarfile, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CANONICAL = 'https://github.com/NathanKlineInstitute/A1-DiSc-JNE'
def sha(data):
    return hashlib.sha256(data).hexdigest()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--source-commit', required=True)
    p.add_argument('--nki-url', default=CANONICAL)
    a = p.parse_args()
    assert a.nki_url == CANONICAL, 'Use the canonical NKI repository'
    commit = subprocess.check_output(['git', 'rev-parse', a.source_commit + '^{commit}'], cwd=str(ROOT), universal_newlines=True).strip()
    assert commit == a.source_commit, 'Supply the complete immutable commit SHA'
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), universal_newlines=True).strip()
    assert commit == head, 'Build the checked-out source identity'
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=str(ROOT)), 'Commit source changes before packaging'
    stage = a.stage.resolve(); output = a.output.resolve()
    assert not stage.exists() and not output.exists(), 'Never overwrite a stage or archive'
    assert ROOT not in stage.parents and ROOT not in output.parents, 'Keep build artifacts outside the source repository'
    raw = subprocess.check_output(['git', 'archive', '--format=tar', commit], cwd=str(ROOT))
    policy = json.loads(subprocess.check_output(['git', 'show', commit + ':modeldb/package_allowlist.json'], cwd=str(ROOT)).decode())
    selected = lambda n: n in policy['files'] or any(n.startswith(d) for d in policy['directories'])
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as archive:
        for member in archive.getmembers():
            if not selected(member.name):
                continue
            path = Path(member.name)
            assert not path.is_absolute() and '..' not in path.parts
            if member.isdir():
                continue
            assert member.isfile(), 'Do not package symlinks or special files'
            assert '.git' not in path.parts and '__pycache__' not in path.parts
            assert path.suffix not in {'.pyc', '.so', '.o', '.a', '.zip'}, member.name
            assert member.name not in {'CHECKSUMS.json', 'simData.pkl', 'cellsData.pkl'}
            files[member.name] = archive.extractfile(member).read()
    assert set(policy['files']) <= set(files), 'Missing explicit package file'
    assert all(any(n.startswith(d) for n in files) for d in policy['directories'])
    required = ['run.py', 'readme.html', 'README.md', 'tools/compile_mechanisms.py',
                'verification/MECHANISM_REGISTRATION_ORDER.json', 'configs/peak_trial_1.json']
    assert all(n in files for n in required)
    meta = json.loads(files['PACKAGE_METADATA.json'].decode())
    assert meta['nki_url'] == CANONICAL
    meta['source_commit'] = commit
    meta['format_version'] = 1
    files['PACKAGE_METADATA.json'] = (json.dumps(meta, indent=2) + '\n').encode()
    inventory = {n: {'sha256': sha(b), 'bytes': len(b)} for n, b in sorted(files.items())}
    files['CHECKSUMS.json'] = (json.dumps(inventory, indent=2) + '\n').encode()
    stage.mkdir(parents=True)
    for n, b in files.items():
        dest = stage/n; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(b)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(output), 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for n, b in sorted(files.items()):
            info = zipfile.ZipInfo('A1_DiSc_JNE/' + n, date_time=(2000, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED; info.external_attr = 0o100644 << 16
            z.writestr(info, b, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(str(output)) as z:
        assert z.testzip() is None
    result = {'archive': str(output), 'sha256': sha(output.read_bytes()), 'bytes': output.stat().st_size,
              'files': len(files), 'source_commit': commit, 'canonical_repository': CANONICAL,
              'source_origin': 'explicit allowlist applied to exact clean Git HEAD; only metadata source_commit/format_version and CHECKSUMS generated',
              'zip_integrity': True, 'package_validation': 'REQUIRES_EXTERNAL_HASH_BOUND_REPORT'}
    output.with_suffix('.build.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
if __name__ == '__main__':
    main()
