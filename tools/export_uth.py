"""Export the documented 200-ms current/geometry interface from a trusted full run."""
import argparse,hashlib,json,pickle,shutil,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def export(run,out):
    launch=json.loads((run/'launch.json').read_text());assert launch['mode']=='manuscript'
    assert json.loads((run/'output_validation.json').read_text())['pass']
    cfg=json.loads((run/'resolved_simConfig.json').read_text());assert cfg['recordStep']==0.1
    source=run/launch['trial'];out.mkdir(parents=True,exist_ok=False)
    with (source/'simData.pkl').open('rb') as f:data=pickle.load(f)
    with (source/'cellsData.pkl').open('rb') as f:cells=pickle.load(f)
    # LFP/current event samples start at recordStep, unlike the voltage Vector.
    # Export only documented fields; never apply this index to a different clock.
    start,stop=29000,31000;t=(np.arange(start,stop)+1)*cfg['recordStep']
    assert np.asarray(data['LFP']).shape[0]==36000 and len(t)==2000
    current={}
    for gid,cell in cells.items():
        a=np.asarray(data['iMembrane'][gid]);p0=np.asarray(cell['segCoords']['p0'])
        assert a.shape==(36000,p0.shape[1]) and p0.shape==np.asarray(cell['segCoords']['p1']).shape
        current[gid]=a[start:stop].copy();assert np.isfinite(current[gid]).all()
    st=np.asarray(data['spkt']);g=np.asarray(data['spkid']);mask=(st>2900)&(st<=3100)
    cropped={'t':t,'LFP':np.asarray(data['LFP'])[start:stop].copy(),'iMembrane':current,
             'spkt':st[mask].copy(),'spkid':g[mask].copy()}
    assert set(current)==set(cells) and np.isfinite(cropped['LFP']).all()
    with (out/'simData.pkl').open('wb') as f:pickle.dump(cropped,f,protocol=4)
    shutil.copy2(str(source/'cellsData.pkl'),str(out/'cellsData.pkl'))
    comparison=run/'historical_comparison.json'
    agreement=json.loads(comparison.read_text())['status'] if comparison.exists() else 'NOT_ASSESSED'
    receipt={'pass':True,'purpose':'UTH_SCHEMA_EXPORT_NOT_FIGURE4_REPRODUCTION',
             'trial':launch['trial'],'historical_result_agreement':agreement,
             'source_config_sha256':launch['historical_config_sha256'],'source_simData_bytes':(source/'simData.pkl').stat().st_size,
             'source_simData_mtime_ns':(source/'simData.pkl').stat().st_mtime_ns,
             'source_identity_kind':'size_and_mtime_not_content_hash','sample_slice_zero_based':[start,stop],
             'samples':len(t),'time_first_last_ms':[float(t[0]),float(t[-1])],
             'sampling_hz':10000,'stimulus_onset_ms':3000,'crop_relative_onset_ms':100,
             'current_units':'nA','coordinate_units':'um','current_orientation':'time_by_segment',
             'cells':len(cells),'segments':sum(v.shape[1] for v in current.values()),
             'fields_exported':list(cropped),'spike_interval_ms':'(2900,3100]',
             'geometry_sha256':hashlib.sha256((out/'cellsData.pkl').read_bytes()).hexdigest(),
             'export_simData_bytes':(out/'simData.pkl').stat().st_size,
             'note':'Full output retained. No raw experimental data. Export excludes voltage/dipole fields with other recording clocks.'}
    (out/'export_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
    np.savez_compressed(str(out/'replay_lfp_crop.npz'),LFP=cropped['LFP'],t=t,spkt=cropped['spkt'],spkid=cropped['spkid'])
    print(json.dumps(receipt,indent=2));return receipt
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    sys.path.insert(0,str(ROOT/'build/runtime'));export(a.run.resolve(),a.output.resolve())
