"""Regenerate historical Figure 2 from LFP-only NPZs and unchanged analysis."""
import argparse, hashlib, json, os, pickle, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

def main():
    p = argparse.ArgumentParser(); p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    root = a.bundle.resolve(); out = a.output.resolve(); out.mkdir(exist_ok=False)
    manifest = json.loads((root / 'inputs/EXTRACTION_MANIFEST.json').read_text())
    for name, record in json.loads((root / 'SOURCE_MANIFEST.json').read_text()).items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == record['sha256'], name
    assert len(manifest['datasets']) == 104
    with tempfile.TemporaryDirectory(prefix='jne-fig2-lfp-') as temporary:
        view = Path(temporary)
        for name, record in manifest['datasets'].items():
            src = root / 'inputs' / (name + '.npz')
            assert hashlib.sha256(src.read_bytes()).hexdigest() == record['npz_sha256']
            with np.load(str(src), allow_pickle=False) as data: lfp = data['LFP']
            assert hashlib.sha256(lfp.tobytes()).hexdigest() == record['array_sha256']
            target = view / name; target.mkdir()
            with (target / 'simData.pkl').open('wb') as f: pickle.dump({'LFP': lfp}, f, protocol=4)
        command = [sys.executable, str(root / 'source/fig2_polished_runner.py'), str(root / 'source/figure2bcversion2.py'),
            str(view), '--output-dir', str(out), '--sampling-rate', '10000', '--stim-onset-ms', '100',
            '--example-trial', '1', '--tmin', '-25', '--tmax', '50', '--response-start', '0', '--response-end', '25', '--clip-mua-at-zero']
        env = os.environ.copy(); env.pop('DISPLAY', None)
        env.update(MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
            PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(root / 'source'))
        with (out / 'render.log').open('w') as log: subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    sys.path.insert(0, str(root / 'source')); from common import compare_numeric_csv
    checks = {
        'summary': compare_numeric_csv(out / 'figure2_response_metrics_summary_0_25ms.csv', root / 'reference/summary.csv', ('condition','metric'), atol=0., rtol=0.),
        'trials': compare_numeric_csv(out / 'figure2_response_metrics_trial_level_0_25ms.csv', root / 'reference/trials.csv', ('condition','trial'), atol=0., rtol=0.)}
    report = {'classification': 'HISTORICAL_FIGURE2_LFP_ONLY_REGENERATION', 'pass': all(v['match'] for v in checks.values()),
        'datasets': len(manifest['datasets']), 'checks': checks, 'new_simulation_results_used': False,
        'source_extraction_manifest_sha256': hashlib.sha256((root / 'inputs/EXTRACTION_MANIFEST.json').read_bytes()).hexdigest(),
        'output_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()},
        'scope': 'Unchanged historical calculations and plotting from curated LFP, including historical synthesized crop clock. Not a new cross-condition simulation campaign or correction of legacy timing labels.'}
    (out / 'curated_render_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'pass': report['pass'], 'datasets': report['datasets'], 'checks': checks}, indent=2))
    assert report['pass']

if __name__ == '__main__': main()
