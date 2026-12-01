#!/usr/bin/env python3
"""Export frozen source/results plus YOUR locally built extensions (never Git binaries).

Checks runtime trees, tracked modifications, material hashes, private artifact paths,
and extension imports. No driver modification, package installation or GPU benchmark.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def inside(root, relative):
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root) or candidate == root:
        raise ValueError(f'Path escapes its directory: {relative}')
    return candidate


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--granulekv', type=Path, required=True, help='Your GranuleKV main clone')
    parser.add_argument('--output', type=Path, required=True, help='New materials directory in your personal folder')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    roots = {'vllm': here.parents[1], 'granulekv': args.granulekv.resolve()}
    output = args.output.resolve()
    if output.exists():
        parser.error('Output exists; choose a new directory')
    delivery = json.loads((here / 'delivery.json').read_text())
    items = {}
    for repo, root in roots.items():
        expected = delivery['runtime_trees'][repo]
        for path, tree in expected.items():
            if git(root, 'rev-parse', f'HEAD:{path}') != tree:
                raise ValueError(f'Runtime version changed: {repo}/{path}')
        if git(root, 'diff', 'HEAD', '--', *expected):
            raise ValueError(f'Tracked runtime modifications in {repo}; use a clean baseline')
        package = root / 'support/dense_sparse_20261130'
        inventory = json.loads((package / 'inventory.json').read_text())
        for key in ('vllm_release', 'granulekv_main', 'harness_helpers_source'):
            if inventory[key] != delivery[key]:
                raise ValueError(f'Incompatible material versions: {key}')
        for entry in inventory['files']:
            src = inside(package, entry['stored'])
            path = entry['path']
            inside(output, path)
            if (entry['encoding'] != 'identity' or path in items or
                    digest(src) != delivery['sha256'][path] or src.stat().st_size != entry['size']):
                raise ValueError(f'Content/size/duplicate mismatch: {path}')
            items[path] = src
    if set(items) != set(delivery['sha256']):
        raise ValueError('Incomplete source/result inventory')
    for path, spec in delivery['build_artifacts'].items():
        root = roots[spec['repository']]
        src = inside(root, spec['source'])
        if not src.is_file():
            raise SystemExit(f'Missing: {src}\nBuild in your clone: bash {root}/support/dense_sparse_20261130/build_local.sh --build')
        inside(output, path)
        if path in items:
            raise ValueError(f'Duplicate artifact: {path}')
        items[path] = src
        delivery['sha256'][path] = digest(src)
        spec['actual_sha256'] = delivery['sha256'][path]
        spec['matches_original_experiment'] = spec['actual_sha256'] == spec['original_experiment_sha256']
    # Checks run in a subprocess so library search paths take effect at startup.
    imports = {}
    for repo, root in roots.items():
        imports[repo] = subprocess.check_output(
            ['bash', str(root / 'support/dense_sparse_20261130/build_local.sh'), '--check'],
            text=True, cwd=root)
    delivery['local_build'] = {
        'commits': {repo: git(root, 'rev-parse', 'HEAD') for repo, root in roots.items()},
        'import_checks': imports,
        'note': 'Import checks are not numerical/performance validation. Fresh builds may differ from reference hashes.'}
    output.mkdir(parents=True)
    for path, src in items.items():
        target = inside(output, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        if digest(target) != delivery['sha256'][path]:
            raise ValueError(f'Source changed during export: {path}; do not use this incomplete directory')
    (output / 'delivery.json').write_text(json.dumps(delivery, indent=2) + '\n')
    print(f'Exported {len(items)} verified files to {output}')
    print('No model, dataset, environment, driver or benchmark was changed.')


if __name__ == '__main__':
    main()
