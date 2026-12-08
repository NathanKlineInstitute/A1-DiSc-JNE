"""Verify the compact archive inventory before execution."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--allow-generated',action='store_true');args=parser.parse_args()
    entries=json.loads((ROOT/'CHECKSUMS.json').read_text());failures=[]
    for name,x in entries.items():
        p=ROOT/name
        if not p.is_file() or p.stat().st_size!=x['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=x['sha256']:failures.append(name)
    actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}
    extra=actual-set(entries)-{'CHECKSUMS.json'}
    if args.allow_generated:extra={n for n in extra if not n.startswith('build/') and n!='verification/COMPACT_STATIC_VALIDATION.json'}
    required={'run.py','model/sim.py','README.md','readme.html','tools/compile_mechanisms.py','tools/bootstrap_runtime.py','tools/validate_compact.py','tools/compare_reference.py','reference/peak_trial_1_reference.npz','configs/manifest.json','environment/netpyne_source_manifest.json','verification/MECHANISM_REGISTRATION_ORDER.json'}
    missing=required-actual
    result={'pass':not failures and not extra and not missing,'files':len(entries),'failures':failures,'unexpected':sorted(extra),'missing':sorted(missing)}
    print(json.dumps(result,indent=2));raise SystemExit(0 if result['pass'] else 1)
if __name__=='__main__':main()
