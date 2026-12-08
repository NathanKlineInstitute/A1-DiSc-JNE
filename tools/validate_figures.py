"""Regenerate included historical figures; keep exact and existing tolerance checks separate."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env.pop('DISPLAY',None);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
    f=ROOT/'data/figures';py=sys.executable;steps=[
      ('fig2',[py,str(f/'scripts/render_curated_fig2.py'),'--bundle',str(f/'figure2'),'--output',str(out/'fig2')]),
      ('fig2a',[py,str(f/'figure2/source/fig2_panel_a_final.py'),'--output-root',str(out/'fig2a')]),
      ('fig3',[py,str(f/'scripts/render_curated_fig3.py'),'--bundle',str(f/'figure3'),'--output',str(out/'fig3')]),
      ('peak1_demo',[py,str(f/'scripts/render_source_rebuild.py'),str(f/'peak1'),str(out/'peak1_demo')])]
    result={'scope':'INCLUDED_HISTORICAL_FIGURE_REGENERATION_NOT_NEW_SIMULATION','commands':[]}
    for label,cmd in steps:
        with (out/(label+'.log')).open('w') as log:run=subprocess.run(cmd,cwd=str(out),env=env,stdout=log,stderr=subprocess.STDOUT)
        result['commands'].append({'label':label,'command':cmd,'returncode':run.returncode})
        if label=='fig2':
            strict=json.loads((out/'fig2/curated_render_verification.json').read_text())
            assert strict['datasets']==104
            assert run.returncode==0 if strict['pass'] else run.returncode!=0
            for group in strict['checks'].values():
                assert not group['missing_keys'] and not group['extra_keys']
                for mismatch in group['mismatches']:
                    assert 'mua' in str(mismatch.get('key','')).lower() or 'mua' in mismatch.get('column','').lower(), 'Non-MUA exact mismatch'
            sys.path.insert(0,str(f/'figure2/source'));from common import compare_numeric_csv
            tol={'summary':compare_numeric_csv(out/'fig2/figure2_response_metrics_summary_0_25ms.csv',f/'figure2/reference/summary.csv',('condition','metric'),atol=1e-12,rtol=1e-12),
                 'trials':compare_numeric_csv(out/'fig2/figure2_response_metrics_trial_level_0_25ms.csv',f/'figure2/reference/trials.csv',('condition','trial'),atol=1e-12,rtol=1e-12)}
            assert all(v['match'] for v in tol.values())
            result['fig2']={'strict_exact_pass':strict['pass'],'existing_1e_12_tolerance_pass':True,'LFP_CSD_exact':True,'existing_criterion_source':'analysis/disc_jne/tests/test_disc_jne.py','checks':tol}
            (out/'fig2/existing_tolerance_assessment.json').write_text(json.dumps(result['fig2'],indent=2)+'\n')
        else:assert run.returncode==0,label
    result['fig2a']=json.loads((out/'fig2a/fig2a_graphic_repair_verification.json').read_text());assert result['fig2a']['pass']
    result['fig3']=json.loads((out/'fig3/curated_render_verification.json').read_text())
    assert result['fig3']['input_hashes_pass']
    result['demonstration']=json.loads((out/'peak1_demo/plot_data.json').read_text());assert result['demonstration']['all_plotted_samples_exact']
    result['pass']=True
    result['output_sha256']={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}
    (out/'figure_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'pass':True,'fig2_strict':result['fig2']['strict_exact_pass'],'fig2_existing_tolerance':True,'fig3_inputs_verified':True,'demo_exact':True},indent=2))
if __name__=='__main__':main()
