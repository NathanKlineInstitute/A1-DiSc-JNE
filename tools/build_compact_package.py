"""Build the independent compact ModelDB profile from a clean Git commit."""
import argparse,hashlib,io,json,subprocess,tarfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--source-commit',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stage',type=Path,required=True);a=p.parse_args()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=str(ROOT),universal_newlines=True).strip()
    assert a.source_commit==commit and not subprocess.check_output(['git','status','--porcelain'],cwd=str(ROOT))
    assert not a.output.exists() and not a.stage.exists()
    assert ROOT not in a.output.resolve().parents and ROOT not in a.stage.resolve().parents
    raw=subprocess.check_output(['git','archive','--format=tar',commit],cwd=str(ROOT))
    source={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:') as t:
        for m in t.getmembers():
            if m.isfile():source[m.name]=t.extractfile(m).read()
            else:assert m.isdir(),'No symlinks/special files'
    profile=json.loads(source['modeldb/compact/profile.json'].decode())
    chosen={n:b for n,b in source.items() if n in profile['files'] or any(n.startswith(d) for d in profile['directories'])}
    assert set(profile['files'])<=set(chosen)
    for target,origin in profile['overrides'].items():chosen[target]=source[origin]
    original=json.loads(source['PACKAGE_METADATA.json'].decode())
    chosen['PACKAGE_METADATA.json']=(json.dumps({'source_commit':commit,'baseline_science_commit':profile['baseline_science_commit'],'profile':'compact-model','nki_url':original['nki_url'],'contributions':original['contributions'],'full_figure_analysis_repository':original['nki_url'],'supported_figure':'Native-time Peak trial 1 LFP reference example; full Figures 2–3 analysis requires the separate GitHub package'},indent=2)+'\n').encode()
    chosen['COMPACT_PROFILE.json']=(json.dumps(profile,indent=2)+'\n').encode()
    for name in chosen:
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        assert Path(name).suffix not in ['.so','.o','.a','.pyc','.zip']
        assert not name.startswith('data/figures/figure2/inputs/')
    # The entire model, configuration set, saved configs and dependency overlays must be identical to source.
    for prefix in ['model/','configs/','reference/saved_configs/','legacy/dependency_overlays/']:
        for name,b in source.items():
            if name.startswith(prefix):assert chosen.get(name)==b,name
    chosen['CHECKSUMS.json']=(json.dumps({n:{'sha256':sha(b),'bytes':len(b)} for n,b in sorted(chosen.items())},indent=2)+'\n').encode()
    a.stage.mkdir(parents=True)
    for n,b in chosen.items():
        dest=a.stage/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(str(a.output),'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n,b in sorted(chosen.items()):
            info=zipfile.ZipInfo('A1_DiSc_JNE/'+n,date_time=(2000,1,1,0,0,0));info.external_attr=0o100644<<16;info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(str(a.output)) as z:assert z.testzip() is None
    result={'source_commit':commit,'archive':str(a.output.resolve()),'sha256':sha(a.output.read_bytes()),'bytes':a.output.stat().st_size,'files':len(chosen),'under_5_MiB':a.output.stat().st_size<5*1024**2,'profile':'compact-model'}
    a.output.with_suffix('.build.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
