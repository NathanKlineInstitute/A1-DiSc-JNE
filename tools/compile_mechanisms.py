"""Compile frozen mechanisms in the authenticated historical registration order."""
import argparse,hashlib,json,os,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ORDER_MANIFEST_SHA256='3d2b7e29ca8deb50e383f742374f2d9f83424555024ee01f524e87aa075ceb7e'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def verified_order(root):
    path=root/'verification/MECHANISM_REGISTRATION_ORDER.json'
    assert sha(path)==ORDER_MANIFEST_SHA256, 'Mechanism order manifest differs from authenticated sequence'
    order=json.loads(path.read_text());entries=order['entries']
    inventory=json.loads((root/'verification/MODEL_SOURCE_INVENTORY.json').read_text())
    mods={Path(x['path']).name:x for x in inventory if x['category']=='mechanism'}
    names=[x['filename'] for x in entries]
    assert len(names)==len(set(names))==len(mods)==111
    assert set(names)==set(mods)=={p.name for p in (root/'model/mod').glob('*.mod')}
    for x in entries:
        assert x['sha256']==mods[x['filename']]['sha256']
        assert sha(root/'model/mod'/x['filename'])==x['sha256'],x['filename']
    return names

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cc',type=Path,default=os.environ.get('CC'),help='Explicit GCC11.2 executable; alternatively set CC')
    p.add_argument('--cxx',type=Path,default=os.environ.get('CXX'),help='Explicit G++11.2 executable; alternatively set CXX')
    p.add_argument('--plan',action='store_true',help='Validate sources/toolchain and print exact argv without writing or compiling')
    a=p.parse_args()
    if a.cc is None or a.cxx is None:p.error('Supply --cc and --cxx (or CC/CXX). Historical replay was verified with the recorded GCC11.2 toolchain; no ambient compiler is selected.')
    names=verified_order(ROOT);cc=a.cc.resolve();cxx=a.cxx.resolve()
    assert cc.is_file() and cxx.is_file() and cc.parent==cxx.parent, 'Use explicit compiler executables in the same qualified prefix'
    versions={key:subprocess.check_output([str(exe),'-dumpfullversion'],universal_newlines=True).strip() for key,exe in [('CC',cc),('CXX',cxx)]}
    assert set(versions.values())=={'11.2.0'}, 'Only the recorded GCC11.2 recipe is qualified; compiler version alone does not prove numerical agreement'
    assert not any(os.environ.get(k) for k in ['CFLAGS','CXXFLAGS','CPPFLAGS','LDFLAGS']), 'Unset build-flag overrides; use the qualified NEURON make rules'
    compiler=Path(sys.executable).parent/'nrnivmodl';assert compiler.is_file(),str(compiler)
    command=[str(compiler)]+[str(ROOT/'model/mod'/n) for n in names]
    build=ROOT/'build/mechanisms'
    assert not build.exists() or (build.is_dir() and not any(build.iterdir())), 'Use a fresh source/build directory; completed or failed build evidence will not be overwritten'
    result={'pass':False,'classification':'COMPILATION_ONLY_NUMERICAL_AGREEMENT_REQUIRES_SEPARATE_CHECKS','command':command,'compiler_versions':versions,'CC':str(cc),'CXX':str(cxx),'nmodl_files':len(names),'order_manifest_sha256':ORDER_MANIFEST_SHA256,'python':sys.version}
    if a.plan:
        result['plan_only']=True;print(json.dumps(result,indent=2));return
    env=os.environ.copy();env.pop('DISPLAY',None)
    env.update(CC=str(cc),CXX=str(cxx),PATH=str(cc.parent)+os.pathsep+env['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
    build.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    with (build/'compile.log').open('w') as log:
        run=subprocess.run(command,cwd=str(build),env=env,stdout=log,stderr=subprocess.STDOUT)
    result.update(returncode=run.returncode,seconds=time.monotonic()-started)
    if run.returncode==0:
        try:
            generated=build/'x86_64/mod_func.cpp'
            calls=re.findall(r'^\s+(_[A-Za-z0-9_]+_reg)\(\);',generated.read_text(),re.M)
            assert calls==['_'+Path(n).stem+'_reg' for n in names], 'Generated registration order differs'
            verified_order(ROOT)
            result.update(pass_=True,registration_order_verified=True,library_sha256=sha(build/'x86_64/.libs/libnrnmech.so'))
            result['pass']=result.pop('pass_')
        except (AssertionError,OSError) as exc:result['verification_error']=str(exc)
    (build/'compile_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));raise SystemExit(0 if result['pass'] else 1)
if __name__=='__main__':main()
