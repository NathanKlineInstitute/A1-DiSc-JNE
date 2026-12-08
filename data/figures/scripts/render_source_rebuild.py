"""Render hash-checked native-time source-rebuild evidence, with no time alignment."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('bundle',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    meta=json.loads((a.bundle/'INPUT_MANIFEST.json').read_text())
    for n,h in meta['files'].items():assert sha(a.bundle/n)==h
    with np.load(str(a.bundle/'source_rebuild_lfp.npz')) as z:d={k:z[k] for k in z.files}
    assert np.array_equal(d['historical'],d['source_rebuilt48'])
    t=d['time_from_onset_ms'];evoked=(t>=0)&(t<25)
    a.output.mkdir(exist_ok=False);fig,axs=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    for ax,ch in zip(axs[:2],[11,17]):
        ax.plot(t,d['historical'][:,ch],color='black',lw=2,label='Historical')
        ax.plot(t,d['source_rebuilt48'][:,ch],color='#247b53',ls='--',lw=1.5,label='Source rebuild, 48 ranks')
        ax.axvline(0,color='0.65',ls=':');ax.set(xlim=(-5,30),xlabel='Time from stimulus (ms)',ylabel='LFP (mV)',title='%d µm; exact overlap'%(ch*100))
    axs[0].legend(fontsize=8)
    rms=np.sqrt(np.mean((d['source_rebuilt48'][evoked]-d['historical'][evoked])**2,axis=0))
    axs[2].plot(np.arange(20)*100,rms,'o-',color='#247b53',ms=4)
    axs[2].set(xlabel='Depth (µm)',ylabel='RMS LFP error (mV)',title='Evoked [0,25) ms; all depths',ylim=(-.01,.01))
    axs[2].text(.5,.85,'Zero error at all 20 depths',ha='center',transform=axs[2].transAxes,fontsize=9)
    fig.suptitle('Fresh source build reproduces historical Peak-1 at native times',fontsize=13)
    fig.savefig(str(a.output/'source_rebuild_exact.png'),dpi=180);plt.close(fig)
    (a.output/'plot_data.json').write_text(json.dumps({'evoked_depth_RMS_mV':rms.tolist(),'all_plotted_samples_exact':True,'figure_sha256':sha(a.output/'source_rebuild_exact.png'),'scope':'One full 3600-ms trial; plot is an unshifted native-time subset.'},indent=2)+'\n')
if __name__=='__main__':main()
