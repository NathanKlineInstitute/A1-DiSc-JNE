"""Extract pinned official compiler packages into a new project-only prefix.

No conda environment activation/registration and no package hooks are executed.
"""
import argparse, hashlib, json, os, shutil, urllib.request
from pathlib import Path
from conda_package_handling import api
from conda.core.portability import update_prefix
from conda.models.enums import FileMode

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True,help='New dedicated compiler workspace')
    parser.add_argument('--download-cache',type=Path,help='Optional existing cache; never modified')
    args=parser.parse_args()
    base=args.workspace.resolve();assert not base.exists(), 'Use a new workspace'
    base.mkdir(parents=True)
    plan_path=Path(__file__).resolve().parents[1]/'environment/compiler-gcc11-pinned-solve.json';plan=json.loads(plan_path.read_text());assert plan['success']
    packages=plan['actions']['FETCH'];assert len(packages)==len(plan['actions']['LINK'])
    prefix=base/'prefix';stage=base/'extracted';downloads=base/'downloads'
    assert not prefix.exists()
    prefix.mkdir();stage.mkdir(exist_ok=True);downloads.mkdir(exist_ok=True)
    receipt={'solver_sha256':hashlib.sha256(plan_path.read_bytes()).hexdigest(),'prefix':str(prefix),'packages':[],'collisions':[],
        'method':'Official package SHA256 verification, extraction and prefix relocation only; no activation, registration or package hooks.'}
    # Preserve resolver link order and record every differing overlap. All writes
    # remain inside this fresh project prefix; no package hook is executed.
    by_name={p['name']:p for p in packages}
    for link in plan['actions']['LINK']:
        record=by_name[link['name']];url=record['url'];assert url.startswith('https://repo.anaconda.com/pkgs/main/')
        archive=downloads/record['fn']
        if args.download_cache and (args.download_cache/record['fn']).is_file():
            shutil.copyfile(str(args.download_cache/record['fn']),str(archive))
        else:urllib.request.urlretrieve(url,str(archive))
        assert hashlib.sha256(archive.read_bytes()).hexdigest()==record['sha256'],archive.name
        unpack=stage/archive.name
        if not unpack.exists():api.extract(str(archive),dest_dir=str(unpack))
        paths=json.loads((unpack/'info/paths.json').read_text())['paths'];relocations=[]
        for item in paths:
            rel=Path(item['_path']);assert not rel.is_absolute() and '..' not in rel.parts
            src=unpack/rel;dst=prefix/rel
            if src.is_dir() and not src.is_symlink():dst.mkdir(parents=True,exist_ok=True);continue
            dst.parent.mkdir(parents=True,exist_ok=True)
            assert str(dst.parent.resolve()).startswith(str(prefix.resolve()) + '/') or dst.parent.resolve()==prefix.resolve()
            if src.is_file() and not src.is_symlink() and item.get('sha256'): assert hashlib.sha256(src.read_bytes()).hexdigest()==item['sha256']
            if dst.exists() or dst.is_symlink():
                same=(src.is_symlink() and dst.is_symlink() and os.readlink(src)==os.readlink(dst)) or (not src.is_symlink() and not dst.is_symlink() and src.read_bytes()==dst.read_bytes())
                if same:continue
                identity=lambda p: {'symlink':os.readlink(p)} if p.is_symlink() else {'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                receipt['collisions'].append({'path':str(rel),'incoming_package':record['name'],'previous':identity(dst),'incoming':identity(src),'resolution':'resolver_link_order_last_package'})
                dst.unlink()
            if src.is_symlink():dst.symlink_to(os.readlink(src))
            else:shutil.copy2(str(src),str(dst))
            placeholder=item.get('prefix_placeholder')
            if placeholder:
                assert not dst.is_symlink();update_prefix(str(dst),str(prefix),placeholder,FileMode(item['file_mode']),subdir=record['subdir'])
                relocations.append(str(rel))
        receipt['packages'].append({'name':record['name'],'version':record['version'],'build':record['build'],
            'url':url,'archive_sha256':record['sha256'],'file_count':len(paths),'relocated_paths':relocations})
        (base/'compiler-prefix-preparation-v2.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print('EXTRACTED',record['name'],flush=True)
    receipt['status']='PREPARED_NO_ENVIRONMENT_INSTALLATION_CHANGED'
    (base/'compiler-prefix-preparation-v2.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':main()
