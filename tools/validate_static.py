"""Check model and configuration identity without running a simulation."""
import collections,csv,difflib,hashlib,json
from pathlib import Path
from compile_mechanisms import verified_order, ORDER_MANIFEST_SHA256
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    checks=[]
    def check(n,v):checks.append({'name':n,'pass':bool(v)})
    try:
        ordered=verified_order(ROOT);check('authenticated_mechanism_registration_order',len(ordered)==111)
    except (AssertionError,OSError,KeyError,ValueError):check('authenticated_mechanism_registration_order',False)
    inventory=json.loads((ROOT/'verification/MODEL_SOURCE_INVENTORY.json').read_text())
    for x in inventory:check('historical_source:'+x['path'],sha(ROOT/'legacy/model'/x['path'])==x['sha256'])
    for n,d in json.loads((ROOT/'verification/MODEL_RELEASE_HASHES.json').read_text()).items():check('release_source:'+n,sha(ROOT/'model'/n)==d)
    old=(ROOT/'legacy/model/sim.py').read_text();new=(ROOT/'model/sim.py').read_text()
    diff=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='legacy/model/sim.py',tofile='model/sim.py'))
    check('exact_portability_diff',diff==(ROOT/'verification/MODEL_PORTABILITY.diff').read_text())
    entries=json.loads((ROOT/'configs/manifest.json').read_text());check('104_frozen_configurations',len(entries)==104)
    check('100_stimulated_4_baseline',collections.Counter(x['baseline'] for x in entries)=={False:100,True:4})
    conn={'Peak':1,'Mid':2,'Low':3,'Off-best':4};drive={'Peak':20,'Mid':16,'Low':8,'Off-best':3}
    identities=[]
    for x in entries:
        p=ROOT/'configs'/(x['label']+'.json');c=json.loads(p.read_text());s=json.loads((ROOT/'reference/saved_configs'/(x['label']+'.json')).read_text())
        check('config_hash:'+x['label'],sha(p)==x['config_sha256'])
        check('seeds:'+x['label'],c['net']['connseed']==conn[x['condition']]==s['seeds']['conn'] and c['net']['stimseed']==s['seeds']['stim'])
        check('time_scale:'+x['label'],c['sim']['duration']==3600 and c['sim']['dt']==.05 and c['sim']['recordStep']==.1 and c['net']['scale']==1 and c['net']['scaleDensity']==1)
        if not x['baseline']:
            check('stimulus:'+x['label'],all(c['NetStim'][p]['start']==3000 and c['NetStim'][p]['weight']==drive[x['condition']] for p in ['TC','HTC']))
            identities.append((x['condition'],x['connseed'],x['stimseed']))
    check('no_duplicate_retained_identities',len(identities)==len(set(identities)))
    check('peak_retained_seeds',sorted(x[2] for x in identities if x[0]=='Peak')==list(range(1,22))+list(range(23,27)))
    for n,d in json.loads((ROOT/'verification/OFFLINE_SOURCE_HASHES.json').read_text()).items():check('offline_source:'+n,sha(ROOT/n)==d)
    for n,v in json.loads((ROOT/'environment/netpyne_source_manifest.json').read_text())['files'].items():
        p=ROOT/'legacy/dependency_overlays'/n
        if p.exists():check('historical_dependency:'+n,sha(p)==v['historical'])
    result={'pass':all(x['pass'] for x in checks),'category':'A_static_only','checks':checks}
    (ROOT/'verification/STATIC_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'pass':result['pass'],'checks':len(checks),'failures':[x for x in checks if not x['pass']]},indent=2))
    raise SystemExit(0 if result['pass'] else 1)
if __name__=='__main__':main()
