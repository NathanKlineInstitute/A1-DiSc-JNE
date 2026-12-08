"""Verify compact historical Figure 3 tables and call its unchanged renderer."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np

def rows(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

def main():
    p = argparse.ArgumentParser(); p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    root = a.bundle.resolve(); a.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((root / 'INPUT_MANIFEST.json').read_text())
    for name, entry in manifest['entries'].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == entry['sha256'], name
    sys.path.insert(0, str(root / 'source'))
    import fig3
    from config import FIG3_TRIALS
    checks = []
    for sub, panel, rawsuffix in [('B_LFP', 'B', 'after_baseline'), ('C_CSD', 'C', 'after_baseline'), ('D_MUA', 'D', 'mua_envelope')]:
        folder = root / 'inputs' / sub
        summary = rows(folder / ('figure3_panel_%s_summary_0_25ms.csv' % panel))
        raw = rows(folder / ('figure3_panel_%s_trial_raw_%s_0_25ms.csv' % (panel, rawsuffix)))
        percentages = rows(folder / ('figure3_panel_%s_trial_percentages_0_25ms.csv' % panel))
        names = [r['population'] for r in summary]; trials = [int(r['trial']) for r in percentages]
        assert tuple(trials) == FIG3_TRIALS and all(int(r['n_trials']) == 25 for r in summary)
        if 'population' in raw[0]:
            value_key = next(k for k in raw[0] if k not in ['trial', 'population'])
            lookup = {(int(r['trial']), r['population']): float(r[value_key]) for r in raw}
            values = np.array([[lookup[t, n] for n in names] for t in trials])
        else:
            lookup = {int(r['trial']): r for r in raw}
            values = np.array([[float(lookup[t][n]) for n in names] for t in trials])
        calc = 100 * values / values.sum(axis=1)[:, None]
        saved = np.array([[float(r[n]) for n in names] for r in percentages])
        means = calc.mean(axis=0); sems = calc.std(axis=0, ddof=1) / np.sqrt(len(calc))
        saved_means = np.array([float(r['mean_percent']) for r in summary])
        saved_sems = np.array([float(r['sem_percent']) for r in summary])
        # These existing display tables were serialized to ten significant
        # digits (including MUA raw metrics). This is a CSV-rounding bound,
        # not a tolerance for new scientific simulations.
        errors = {'trial_percent_max_abs': float(abs(calc - saved).max()),
                  'mean_percent_max_abs': float(abs(means - saved_means).max()),
                  'sem_percent_max_abs': float(abs(sems - saved_sems).max())}
        assert all(v <= 1e-7 for v in errors.values()), (sub, errors)
        checks.append({'signal': sub, 'trials': len(calc), 'population_groups': len(names),
                       'normalization_sum_max_error': float(abs(calc.sum(axis=1) - 100).max()),
                       'csv_rounding_bound_percent': 1e-7, 'errors': errors})
    # Render the preserved summary values, with no changes to the source.
    fig3.render_final_figure(root / 'inputs', a.output)
    report = {'classification': 'HISTORICAL_FIGURE3_COMPACT_RERENDER', 'input_hashes_pass': True,
        'independent_summary_checks': checks, 'new_simulation_results_used': False,
        'source_renderer_sha256': manifest['entries']['source/fig3.py']['sha256'],
        'output_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.iterdir() if p.is_file()},
        'scope': 'Regeneration from curated historical numerical tables, not recomputation of LFP/CSD/MUA from raw membrane currents or validation of a new model execution.'}
    (a.output / 'curated_render_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'checks': checks, 'outputs': list(report['output_sha256'])}, indent=2))

if __name__ == '__main__': main()
