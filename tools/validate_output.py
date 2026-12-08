"""Validate actual simulation outputs, including the UTH current/geometry contract."""
import argparse,collections,hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def validate(run):
    checks=[]
    def check(name,ok,detail=None):checks.append({'name':name,'pass':bool(ok),'detail':detail})
    launch=json.loads((run/'launch.json').read_text());trial=run/launch['trial']
    # Trusted newly generated model output only; do not use on unknown pickles.
    with (trial/'simData.pkl').open('rb') as f:data=pickle.load(f)
    with (trial/'cellsData.pkl').open('rb') as f:cells=pickle.load(f)
    cfg=json.loads((run/'resolved_simConfig.json').read_text())
    result=json.loads((run/'execution_result.json').read_text())
    specs=json.loads((run/'population_specification.json').read_text())
    counts=collections.Counter(v['pop'] for v in cells.values())
    check('all_native_populations_present',set(counts)==set(specs),dict(counts))
    check('simulation_reached_configured_duration',abs(result['simulation_ms']-cfg['duration'])<1e-6)
    check('configuration_matches_saved_science',json.loads((run/'configuration_comparison.json').read_text())['pass'])
    ns=int(np.ceil(cfg['duration']/cfg['recordStep']))
    check('LFP_shape',np.asarray(data['LFP']).shape==(ns,len(cfg['recordLFP'])),list(np.asarray(data['LFP']).shape))
    check('LFP_finite',np.isfinite(data['LFP']).all())
    check('membrane_current_keys_equal_geometry_keys',set(data['iMembrane'])==set(cells))
    valid_current=True;valid_geometry=True;segments=0
    for gid,cell in cells.items():
        p0=np.asarray(cell['segCoords']['p0']);p1=np.asarray(cell['segCoords']['p1'])
        valid_geometry &= p0.ndim==2 and p0.shape[0]==3 and p0.shape==p1.shape and np.isfinite(p0).all() and np.isfinite(p1).all()
        current=np.asarray(data['iMembrane'][gid]);segments+=p0.shape[1]
        valid_current &= current.shape==(ns,p0.shape[1]) and np.isfinite(current).all()
    check('all_current_arrays_match_geometry_and_sampling',valid_current,{'cells':len(cells),'segments':segments,'samples':ns,'units':'nA','orientation':'time_by_segment'})
    check('all_segment_coordinates_finite_and_paired',valid_geometry)
    check('somatic_voltage_recordings_exist',bool(data.get('V_soma')))
    check('spike_id_time_lengths_match',len(data['spkt'])==len(data['spkid']))
    check('spikes_within_simulation_interval',all(0<=v<=cfg['duration']+1e-8 for v in data['spkt']))
    check('spike_gids_exist',set(map(int,data['spkid']))<=set(cells))
    check('dipole_recordings_exist',not cfg['recordDipole'] or any('dipole' in k.lower() for k in data))
    if launch['mode']=='smoke':
        check('smoke_only_one_cell_per_native_population',all(v==1 for v in counts.values()))
        check('smoke_not_a_manuscript_reproduction',cfg['duration']==5.0)
    else:
        check('full_historical_duration_dt_scale',cfg['duration']==3600 and cfg['dt']==0.05 and cfg['scale']==1 and cfg['scaleDensity']==1)
        check('native_onset_and_response_interval',cfg['NetStimTC_r']['start']==3000 and cfg['duration']>=3025)
        check('full_network_not_smoke',len(cells)>10000)
    # Compact plotting uses already loaded data; no repeated large file read.
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=(np.arange(ns)+1)*cfg['recordStep'];fig,axs=plt.subplots(2,1,figsize=(8,6))
    axs[0].plot(data['spkt'],data['spkid'],'.',markersize=1);axs[0].set(ylabel='Cell GID',title=launch['mode']+' / '+launch['trial'])
    axs[1].plot(t,np.asarray(data['LFP'])[:,11],label='1100 um');axs[1].plot(t,np.asarray(data['LFP'])[:,17],label='1700 um')
    axs[1].set(xlabel='Time (ms)',ylabel='LFP (mV)');axs[1].legend();fig.tight_layout();fig.savefig(str(run/'diagnostic.png'),dpi=160);plt.close(fig)
    out={'pass':all(x['pass'] for x in checks),'validation_category':'B_runtime_structure','historical_result_agreement':'NOT_ASSESSED_BY_THIS_VALIDATOR','mode':launch['mode'],'checks':checks,'population_counts':dict(counts),'spikes':len(data['spkt']),'samples':ns,'segments':segments,'output_files':{f.name:{'bytes':f.stat().st_size} for f in trial.iterdir() if f.is_file()}}
    (run/'output_validation.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='checks'},indent=2))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
    sys.path.insert(0,str(ROOT/'build/runtime'))
    raise SystemExit(0 if validate(a.run.resolve())['pass'] else 1)
