"""Compare a completed full replay to a frozen historical trial, without tuning."""
import argparse,hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
REFERENCE_SHA256='ba68f3151438033d7ef61c7b46cc32b7644ba2b1f5e29e565a61168de16ea32d'
def authenticated_lfp_crop(new,step,reference_lfp):
    # The historical producer indexed LFP with the voltage-vector indices.
    # Direct uncropped historical comparison authenticated this slice. Stored
    # reference t labels are one record step earlier; do not use them as LFP indices.
    assert step==0.1 and new.shape==(36000,20) and reference_lfp.shape==(2000,20)
    idx=np.arange(29001,31001);t=(np.arange(len(new))+1)*step
    return new[idx],t[idx],idx

def compare(run,reference,output=None):
    launch=json.loads((run/'launch.json').read_text());assert launch['mode']=='manuscript' and launch['trial']=='peak_trial_1'
    assert hashlib.sha256(reference.read_bytes()).hexdigest()==REFERENCE_SHA256, 'Unrecognized historical reference; the authenticated crop is specific to this reference'
    output=run if output is None else output
    assert not (output/'historical_comparison.json').exists() and not (output/'historical_comparison.png').exists(), 'Preserve prior comparisons; choose a new --output directory'
    output.mkdir(parents=True,exist_ok=True)
    with (run/launch['trial']/'simData.pkl').open('rb') as f:d=pickle.load(f)
    old=np.load(str(reference),allow_pickle=False)
    new=np.asarray(d['LFP']);cfg=json.loads((run/'resolved_simConfig.json').read_text());step=cfg['recordStep']
    ref=old['LFP'];crop,native_t,idx=authenticated_lfp_crop(new,step,ref)
    diff=crop-ref
    exact=bool(np.array_equal(crop,ref));close=bool(np.allclose(crop,ref,rtol=1e-9,atol=1e-12))
    # Fixed numerical comparison tolerance is declared in this code before the
    # full replay. A mismatch is reported, never used to tune model parameters.
    result={'category':'C_historical_output_comparison','trial':launch['trial'],'LFP_bitwise_equal':exact,'LFP_close_rtol_1e_9_atol_1e_12':close,'max_abs_difference_mV':float(np.max(np.abs(diff))),'rms_difference_mV':float(np.sqrt(np.mean(diff**2))),'reference_rms_mV':float(np.sqrt(np.mean(ref**2))),'samples_compared':len(idx),'time_first_last_ms':[float(native_t[0]),float(native_t[-1])],'status':'AGREES_WITHIN_DECLARED_TOLERANCE' if close else 'DIVERGENCE_REQUIRES_INTERPRETATION','scientific_parameters_adjusted':False}
    result.update(reference_sha256=REFERENCE_SHA256,authenticated_full_LFP_slice=[29001,31001],
        reference_stored_time_first_last_ms=[float(old['t'][0]),float(old['t'][-1])],
        historical_time_label_note='Stored reference labels are one record step earlier than native LFP time; authenticated array indices are used without fitting a lag.',
        scope='Historical 200ms LFP crop only; full saved-field and geometry identity are separate forensic checks.')
    if np.std(crop)>0 and np.std(ref)>0:result['flattened_LFP_correlation']=float(np.corrcoef(crop.ravel(),ref.ravel())[0,1])
    a=np.asarray(d['spkt']);g=np.asarray(d['spkid']);mask=(a>2900)&(a<=3100)
    result['replay_spikes_in_reference_window']=int(mask.sum());result['reference_spikes']=len(old['spkt'])
    result['reference_spikes_bitwise_equal']=bool(np.array_equal(a[mask],old['spkt']) and np.array_equal(g[mask],old['spkid']))
    result['reference_spike_selection']='Nominal (2900,3100] ms; exact agreement with this frozen reference checked separately. The old time-label-derived window omitted GID9796 at2900.0000000062673ms.'
    result['status']='EXACT_NATIVE_REFERENCE_CROP_AND_SPIKES' if exact and result['reference_spikes_bitwise_equal'] else ('AGREES_WITHIN_DECLARED_TOLERANCE_AND_EXACT_SPIKES' if close and result['reference_spikes_bitwise_equal'] else 'DIVERGENCE_REQUIRES_INTERPRETATION')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,1,figsize=(8,6),sharex=True)
    for ax,ch in zip(axs,[11,17]):
        ax.plot(native_t-3000,ref[:,ch],label='Historical');ax.plot(native_t-3000,crop[:,ch],label='Replay',alpha=.7);ax.set(ylabel='LFP (mV)',title=str(ch*100)+' um');ax.legend()
    axs[-1].set_xlabel('Time from stimulus onset (ms)');fig.tight_layout();fig.savefig(str(output/'historical_comparison.png'),dpi=160);plt.close(fig)
    (output/'historical_comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('reference',type=Path);p.add_argument('--output',type=Path,help='New directory for comparison receipts; preserve completed-run evidence');a=p.parse_args();sys.path.insert(0,str(ROOT/'build/runtime'));compare(a.run.resolve(),a.reference.resolve(),a.output.resolve() if a.output else None)
