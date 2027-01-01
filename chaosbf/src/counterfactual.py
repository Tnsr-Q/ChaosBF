"""Replay a recorded parent and child under paired VM seeds."""

import argparse
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

from grid_contracts import evaluate_genome
from lineage_observatory import RunConfig, canonical_json, record_run, validate_recording, write_text
from trajectory import TrajectoryWriter

BOOTSTRAP_SEED = 1781
BOOTSTRAP_DRAWS = 20000


def resolve_edge(recording, child_id):
    """Check the selected ancestry against a fresh search, including parent selection."""
    validate_recording(recording)
    records = recording['archive']['evaluations']
    if type(child_id) is not int or not 0 <= child_id < len(records):
        raise ValueError('unknown child evaluation ID')
    child = records[child_id]
    if child['parent_id'] is None:
        raise ValueError('a founder has no incoming edge')
    parent = records[child['parent_id']]
    # Environment versions and Git revision can differ across checkouts.
    origin = recording.get('provenance')
    if not isinstance(origin, dict) or 'revision' not in origin:
        raise ValueError('missing recording provenance')
    revision = origin['revision']
    if revision is not None and (not isinstance(revision, str) or len(revision) not in (40, 64)
                                 or any(c not in '0123456789abcdef' for c in revision)):
        raise ValueError('invalid recording revision')
    for key in ('python', 'numpy', 'zlib'):
        if not isinstance(origin.get(key), str) or not origin[key].strip():
            raise ValueError(f'invalid recording provenance field {key}')
    regenerated = record_run(RunConfig(**recording['run']))
    if origin.get('source_sha256') != regenerated['provenance']['source_sha256']:
        raise ValueError('recording source digest differs from installed lineage implementation')
    for key in ('archive', 'observations'):
        if canonical_json(regenerated[key]) != canonical_json(recording[key]):
            raise ValueError(f'discovery search could not reproduce {key}')

    edits = [
        {'position': i, 'from': before, 'to': after}
        for i, (before, after) in enumerate(zip(parent['genome'], child['genome'], strict=True), 1)
        if before != after
    ]
    kind = {0: 'unchanged', 1: 'single'}.get(len(edits), 'multiple')
    return {
        'parent_id': parent['evaluation_id'], 'child_id': child_id, 'family': child['family'],
        'parent_genome': parent['genome'], 'child_genome': child['genome'],
        'edit_kind': kind, 'position_base': 1, 'edits': edits,
    }


def replay_member(record, seed, protocol, run_id):
    """Use the initial genome and reconstructible tape deltas from the shared recorder."""
    stream = StringIO()
    writer = TrajectoryWriter(stream, run_id, record['evaluation_id'], start={
        'family': record['family'], 'step_cap': protocol['steps'],
    })
    contract = protocol['contract']
    options = contract['vm_options']
    evaluate_genome(
        record['genome'], record['initial_energy'], record['initial_temperature'],
        seed, protocol['steps'], None, use_metropolis=options['use_metropolis'],
        use_controller=options['use_pid'], cost_policy=contract['cost_policy'],
        observe_tick=writer, trajectory_stride=protocol['stride'],
    )
    path = [json.loads(line) for line in stream.getvalue().splitlines()]
    final = path[-1]
    return {
        'fitness': final['stats']['info_per_energy'], 'ticks': final['tick'],
        'halt_reason': final['halt_reason'], 'path': path,
    }


def replay_pair(records, edge, seed, protocol, run_id):
    parent = replay_member(records[edge['parent_id']], seed, protocol, run_id)
    child = replay_member(records[edge['child_id']], seed, protocol, run_id)
    return {
        'seed': seed, 'parent': parent, 'child': child,
        'delta': child['fitness'] - parent['fitness'], 'vm_ticks': parent['ticks'] + child['ticks'],
    }


def summarize(pairs):
    """Sample whole seed pairs with replacement. Positive means the child scored higher."""
    delta = np.array([pair['delta'] for pair in pairs])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.empty(BOOTSTRAP_DRAWS)
    for start in range(0, len(means), 500):
        batch = means[start:start + 500]
        batch[:] = rng.choice(delta, size=(len(batch), len(delta)), replace=True).mean(axis=1)
    return {
        'pairs': len(pairs), 'vm_ticks': sum(pair['vm_ticks'] for pair in pairs),
        'wins': int((delta > 0).sum()), 'ties': int((delta == 0).sum()), 'losses': int((delta < 0).sum()),
        'mean_delta': float(delta.mean()), 'median_delta': float(np.median(delta)),
        'mean_delta_interval': np.quantile(means, [0.025, 0.975]).tolist(),
    }


def experiment(recording, child_id=662, *, first_seed=10000, pair_count=64, stride=10):
    for name, value, minimum in (('first_seed', first_seed, 0), ('pair_count', pair_count, 1),
                                 ('stride', stride, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    # The offline viewer reads numeric seed IDs through JavaScript JSON.parse.
    if first_seed + pair_count - 1 > 2**53 - 1:
        raise ValueError('fresh range exceeds the largest safe integer seed (2**53 - 1)')
    seeds = range(first_seed, first_seed + pair_count)
    if recording['run']['seed'] in seeds:
        raise ValueError('fresh pairs must exclude the discovery seed')
    edge = resolve_edge(recording, child_id)
    identity = sha256(canonical_json(recording).encode()).hexdigest()
    run_id = f'{identity}/{child_id}'
    source = recording['run']
    records = recording['archive']['evaluations']
    protocol = {
        'first_seed': first_seed, 'pair_count': pair_count, 'stride': stride,
        'bootstrap_seed': BOOTSTRAP_SEED, 'draws': BOOTSTRAP_DRAWS, 'confidence': 0.95,
        'interval_method': 'paired_percentile_mean', 'delta': 'child_minus_parent',
        'steps': source['steps'], 'energy': source['energy'], 'temperature': source['temperature'],
        'contract': deepcopy(recording['archive']['contract']),
    }
    discovery = replay_pair(records, edge, source['seed'], protocol, run_id)
    for role in ('parent', 'child'):
        saved = records[edge[role + '_id']]
        if (discovery[role]['fitness'] != saved['fitness']
                or discovery[role]['ticks'] != saved['vm_ticks']):
            raise ValueError(f'{role} replay differs from the discovery evaluation')
    pairs = [replay_pair(records, edge, seed, protocol, run_id) for seed in seeds]
    return {
        'kind': 'chaosbf_counterfactual', 'schema_version': 1,
        'recording_sha256': identity, 'recording': deepcopy(recording),
        'edge': edge, 'protocol': protocol, 'discovery': discovery,
        'pairs': pairs, 'summary': summarize(pairs),
    }


def verify(result):
    """Regenerate the search, both discovery endpoints, fresh paths and paired statistics."""
    try:
        protocol = result['protocol']
        if protocol['pair_count'] != len(result['pairs']):
            raise ValueError('fresh pair count mismatch')
        rebuilt = experiment(
            result['recording'], result['edge']['child_id'], first_seed=protocol['first_seed'],
            pair_count=protocol['pair_count'], stride=protocol['stride'],
        )
        for key, value in rebuilt.items():
            if canonical_json(value) != canonical_json(result[key]):
                raise ValueError(f'independent replay mismatch in {key}')
        if result.keys() != rebuilt.keys():
            raise ValueError('unexpected counterfactual fields')
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f'invalid counterfactual result: {exc}') from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run', help='Replay an edge from an Observatory recording')
    run.add_argument('recording', type=Path)
    run.add_argument('--child', type=int, default=662, help='Child evaluation ID')
    run.add_argument('--first-seed', type=int, default=10000)
    run.add_argument('--pairs', type=int, default=64)
    run.add_argument('--stride', type=int, default=10)
    run.add_argument('--output', type=Path, required=True)
    check = commands.add_parser('verify', help='Recompute the full experiment from its embedded recording')
    check.add_argument('result', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'run':
            if args.output.resolve() == args.recording.resolve():
                raise ValueError('use a separate output file for the experiment')
            recording = json.loads(args.recording.read_text(encoding='utf-8'))
            result = experiment(recording, args.child, first_seed=args.first_seed,
                                pair_count=args.pairs, stride=args.stride)
            write_text(args.output, canonical_json(result))
        else:
            result = json.loads(args.result.read_text(encoding='utf-8'))
            verify(result)
        discovery = result['discovery']
        print(canonical_json({
            'kind': 'chaosbf_counterfactual_summary', 'schema_version': result['schema_version'],
            'recording_sha256': result['recording_sha256'], 'edge': result['edge'],
            'protocol': result['protocol'],
            'discovery': {
                'seed': discovery['seed'], 'vm_ticks': discovery['vm_ticks'],
                'parent_fitness': discovery['parent']['fitness'],
                'child_fitness': discovery['child']['fitness'], 'delta': discovery['delta'],
            },
            'fresh': result['summary'],
        }), end='')
    except (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
