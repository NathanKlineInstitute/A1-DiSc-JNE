"""Validate trusted UTH trial geometry and currents without lead-field projection."""
import argparse,json,pickle,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def validate(trial):
    with (trial/'cellsData.pkl').open('rb') as f:cells=pickle.load(f)
    with (trial/'simData.pkl').open('rb') as f:data=pickle.load(f)
    checks={'matching_gids':set(cells)==set(data['iMembrane']),'cell_count':len(cells)==12908,
            'finite_LFP':np.asarray(data['LFP']).shape==(2000,20) and bool(np.isfinite(data['LFP']).all()),
            'native_time_crop':bool(np.allclose(data['t'],(np.arange(29000,31000)+1)*.1,rtol=0,atol=1e-8))}
    shapes=True;finite=True;segments=0;pops=set()
    for gid,c in cells.items():
        a=np.asarray(data['iMembrane'][gid]);p0=np.asarray(c['segCoords']['p0']);p1=np.asarray(c['segCoords']['p1'])
        shapes &= p0.ndim==2 and p0.shape[0]==3 and p0.shape==p1.shape and a.shape==(2000,p0.shape[1])
        finite &= np.isfinite(a).all() and np.isfinite(p0).all() and np.isfinite(p1).all();segments+=p0.shape[1];pops.add(c['pop'])
    checks.update({'all_shapes':bool(shapes),'all_finite':bool(finite),'43_populations':len(pops)==43})
    r={'pass':all(checks.values()),'checks':checks,'cells':len(cells),'segments':segments,
       'scope':'SCHEMA_ONLY_NO_LEAD_FIELDS_OR_FIGURE4_REPRODUCTION'}
    (trial/'schema_validation.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2));return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('trial',type=Path);a=p.parse_args();sys.path.insert(0,str(ROOT/'build/runtime'))
    raise SystemExit(0 if validate(a.trial.resolve())['pass'] else 1)
