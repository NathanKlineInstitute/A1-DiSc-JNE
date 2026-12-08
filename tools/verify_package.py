"""Verify extracted archive inventory and source identity before execution."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    files=json.loads((ROOT/'CHECKSUMS.json').read_text());checks=[]
    for name,v in files.items():
        p=ROOT/name
        checks.append({'name':name,'pass':p.is_file() and p.stat().st_size==v['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==v['sha256']})
    actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
    extras=actual-set(files)-{'CHECKSUMS.json'}
    required={'run.py','readme.html','README.md','PACKAGE_METADATA.json','model/sim.py',
              'configs/peak_trial_1.json','tools/bootstrap_runtime.py','tools/compile_mechanisms.py',
              'tools/validate_output.py','tools/export_uth.py','environment/netpyne_source_manifest.json',
              'verification/MECHANISM_REGISTRATION_ORDER.json','FIGURES.md','PACKAGE_VALIDATION.md',
              'data/figures/figure2/inputs/EXTRACTION_MANIFEST.json','data/figures/figure3/INPUT_MANIFEST.json',
              'data/figures/peak1/INPUT_MANIFEST.json','tools/validate_figures.py'}
    missing=required-actual
    result={'pass':all(x['pass'] for x in checks) and not extras and not missing,'checked_files':len(checks),
            'missing_required_files':sorted(missing),
            'unexpected_files':sorted(extras),'failures':[x for x in checks if not x['pass']],
            'scope':'archive_inventory_only_not_runtime_or_historical_agreement'}
    print(json.dumps(result,indent=2));raise SystemExit(0 if result['pass'] else 1)
if __name__=='__main__':main()
