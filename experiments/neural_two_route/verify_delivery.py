"""Finalize reproducibility metadata after numerical audit and report generation."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('output', type=Path)
    out = parser.parse_args().output.resolve()
    results = json.loads((out / 'results.json').read_text()); audit = json.loads((out / 'audit.json').read_text())
    manifest = json.loads((out / 'manifest.json').read_text())
    assert results['completed'] and len(results['runs']) == 18
    assert results['total_gradient_calls'] == 2160000
    assert audit['passed'] and audit['full_experiment_complete'] and audit['checkpoint_count'] == 18
    assert audit['dense_tail_iterates_verified'] == 108000
    assert not (out / 'failure.json').exists()
    for tag, info in manifest['sources'].items():
        assert digest(info['path']) == info['sha256'] == digest(out / 'source' / tag)
    for path in HERE.glob('*.py'): ast.parse(path.read_text())
    checked_links = []
    for path in [out / 'report.md', out / 'tables.md', out / 'landscape_analysis.md', HERE / 'README.md']:
        for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', path.read_text()):
            if target.startswith(('http:', 'https:', '#')): continue
            resolved = (path.parent / target.split('#')[0]).resolve()
            assert resolved.exists(), (path, target)
            checked_links.append(dict(document=str(path.relative_to(ROOT)), target=target))
    source_files = {}
    for path in sorted(HERE.iterdir()):
        if not path.is_file() or path.suffix not in ('.py', '.md'): continue
        tag = str(path.relative_to(ROOT))
        if tag in manifest['sources']: continue
        dest = out / 'source' / tag; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, dest)
        source_files[tag] = dict(sha256=digest(path), posthoc=True)
    outputs = ['report.md', 'tables.md', 'landscape_analysis.md', 'audit.json', 'diagnostics.json',
               'landscape.json', 'results.json', 'summary.csv', 'node_diagnostics.csv', 'edge_diagnostics.csv']
    for stem in ('design', 'full_learning', 'paired_endpoints', 'inner_gap', 'final_flow_profiles', 'landscape'):
        outputs.extend([stem + '.png', stem + '.pdf'])
    full = [r for r in results['runs'] if r['spec']['arm'] == 'full']
    counts = {}
    for name in ('six_cheap_background', 'six_expensive_background', 'long_source'):
        subset = [r for r in full if r['spec']['problem'] == name]
        counts[name] = dict(n=len(subset), end_decision=sum(r['final']['decision_pass'] for r in subset),
                            end_transport=sum(r['final']['transport_pass'] for r in subset),
                            end_full=sum(r['final']['full_pass'] for r in subset),
                            stable_full=sum(r['tail']['stable_full'] for r in subset),
                            end_distance_greedy_cheap=sum(r['final']['greedy_cheap_probability'] >= .9 for r in subset))
    delivery = dict(complete=True, two_route_tested=True, total_runs=18, full_neural_runs=9,
                    total_gradient_calls=2160000, frozen_training_sources_unchanged=True,
                    posthoc_training_updates=0, full_counts=counts,
                    posthoc_sources=source_files, outputs={name: digest(out / name) for name in outputs},
                    checked_relative_links=checked_links)
    (out / 'delivery.json').write_text(json.dumps(delivery, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: delivery[k] for k in ('complete', 'total_runs', 'total_gradient_calls', 'full_counts')}, indent=2))


if __name__ == '__main__': main()
