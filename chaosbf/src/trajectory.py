"""Stream versioned observations for a single ChaosBF evaluation."""

from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
from weakref import ref
import warnings
from zlib import error as ZlibError

import numpy as np

from chaosbf_v3 import ChaosBFv3
from grid_archive import validate_archive
from grid_contracts import evaluation_contract, manual_descriptors
from rng_streams import Stream

VERSION = 1


class TrajectoryWriter:
    def __init__(self, stream, run_id, evaluation_id, *, start=None):
        if not isinstance(run_id, str) or not run_id or type(evaluation_id) is not int or evaluation_id < 0:
            raise ValueError("expected a nonempty run ID and nonnegative evaluation ID")
        self.start = start
        self.stream = stream
        self.run_id = run_id
        self.evaluation_id = evaluation_id
        self._vm = None
        self.previous = None
        self.terminal = False
        self.last_tick = -1

    def __call__(self, vm, halt_reason):
        if self._vm is not None and self._vm() is not vm:
            raise ValueError("trajectory belongs to a different VM")
        tick = vm.steps_executed
        if self.terminal or tick <= self.last_tick or (self.previous is None and tick != 0):
            raise ValueError("trajectory requires ordered ticks beginning at zero")
        row = {
            'version': VERSION, 'run': self.run_id, 'evaluation_id': self.evaluation_id,
            'seed': vm.seed, 'tick': tick, 'halt_reason': halt_reason,
            'output': vm.O, 'bytes_emitted': vm.bytes_emitted, 'pointer': vm.p,
            'ip': vm.ip, 'genome': ''.join(vm.code), 'stats': vm.get_stats(),
        }
        # Keep a byte snapshot. Compare in native code and emit only changed
        # addresses in ascending order, retaining the v1 JSON representation.
        tape = bytes(vm.M)
        if self.previous is None:
            if self.start is None:
                row['initial_tape'] = list(tape)
            else:
                # Grid and collection VMs always start with a blank tape.
                if tape.count(0) != len(tape) or vm.p != 0:
                    raise ValueError("expected a zero-initialized VM")
                row['initial_tape'] = {'length': len(tape), 'fill': 0}
                row['family'] = self.start['family']
                row['step_cap'] = self.start['step_cap']
        elif len(tape) != len(self.previous):
            raise ValueError("trajectory tape size changed")
        elif tape == self.previous:
            row['tape_changes'] = []
        else:
            current = np.frombuffer(tape, dtype=np.uint8)
            previous = np.frombuffer(self.previous, dtype=np.uint8)
            changed = np.flatnonzero(current != previous).tolist()
            row['tape_changes'] = [[i, tape[i]] for i in changed]
        if self.start is not None:
            # Replay uses the initial conditions stored as floats in archive v3.
            for key in ('energy', 'temperature'):
                row['stats'][key] = float(row['stats'][key])
        self.stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
        if self._vm is None:
            self._vm = ref(vm)
        self.previous = tape
        self.last_tick = tick
        self.terminal = halt_reason is not None


def _canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def _source_digest():
    digest = sha256()
    for name in ('chaosbf_v3', 'grid_contracts', 'grid_archive', 'rng_streams', 'trajectory',
                 'aurora', 'aurora_map_elites', 'zoom_grid_map_elites', 'lineage_observatory'):
        digest.update(name.encode() + b'\0' + Path(__file__).with_name(name + '.py').read_bytes() + b'\0')
    return digest.hexdigest()


def _grid_reference(archive):
    validate_archive(archive)
    options = archive['contract']['vm_options']
    if set(options) != {'use_pid', 'use_variance_shaping', 'use_metropolis', 'grammar_aware'}:
        raise ValueError('trajectory requires the complete grid VM options')
    return {
        'runner': archive['runner'],
        'archive_sha256': sha256(_canonical(archive)).hexdigest(),
        'contract': archive['contract'],
        'seed_plan': {'vm': 'fixed', 'seed': archive['config']['seed']},
        'evaluations': len(archive['evaluations']),
    }


def _collection_reference(records, seed, cost_policy, trace_length):
    from aurora import MODEL_VERSION, STATE_FEATURE_ORDER

    return {
        'features': {'model_version': MODEL_VERSION, 'trace_length': trace_length,
                     'transform': 'aurora_raw_v1', 'order': ['output_tail_bytes', *STATE_FEATURE_ORDER]},
        'runner': 'aurora_collection', 'evaluations': len(records),
        'contract': evaluation_contract(None, cost_policy=cost_policy),
        'seed_plan': {'vm': 'independent' if seed is None else 'seed_plus_index', 'seed': seed},
        'inputs': records,
    }


def _start(family, step_cap):
    return {'family': family, 'step_cap': step_cap}


class TrajectoryRecorder:
    """One ordered sidecar per grid lifetime or AURORA collection."""

    def __init__(self, stream, run_id, stride):
        if type(stride) is not int or stride < 1:
            raise ValueError('stride must be a positive integer')
        if not isinstance(run_id, str) or not run_id:
            raise ValueError('expected a nonempty run ID')
        self.run_id = run_id
        self.stride = stride
        self.stream = stream
        self.digest = sha256()
        self.reference = None
        self.grid = None
        self.next_id = 0
        self.writer = None

    def bind_grid(self, grid):
        self._bind(lambda: _grid_reference(grid.archive_data()))
        self.grid = grid

    def bind_collection(self, inputs, seed, cost_policy, trace_length):
        self._bind(lambda: _collection_reference(inputs, seed, cost_policy, trace_length))

    def _bind(self, reference):
        if self.reference is not None:
            raise ValueError('a recorder belongs to a single run')
        self.reference = reference

    def evaluation(self, evaluation_id, family, step_cap):
        if evaluation_id != self.next_id or (self.writer and not self.writer.terminal):
            raise ValueError('expected consecutive, complete trajectory evaluations')
        self.writer = TrajectoryWriter(self, self.run_id, evaluation_id, start=_start(family, step_cap))
        self.next_id += 1
        return self.writer

    def options(self, eid, family, step_cap):
        writer = self.evaluation(eid, eid if family is None else family, step_cap)
        return {'observe_tick': writer, 'trajectory_stride': self.stride}

    def write(self, line):
        self.digest.update(line.encode())
        self.stream.write(line)

    def finish(self):
        if self.reference is None or (self.writer and not self.writer.terminal):
            raise ValueError('incomplete trajectory run')
        source = self.reference()
        if source['evaluations'] != self.next_id:
            raise ValueError('trajectory count differs from the source')
        manifest = {
            'version': VERSION, 'run': self.run_id, 'stride': self.stride,
            'source_sha256': _source_digest(), 'source': source,
            'rng_streams': {s.name: s.value for s in Stream},
        }
        self.digest.update(_canonical(manifest))
        self.stream.write(json.dumps({'manifest': manifest, 'sha256': self.digest.hexdigest()},
                                     allow_nan=False, separators=(',', ':')) + '\n')


@contextmanager
def record_trajectories(path, *, stride=10, run_id=None, output=None):
    """Publish a complete JSONL sidecar atomically. A .gz suffix enables streaming gzip."""
    if path is None:
        yield None
        return
    target = Path(path)
    if output is not None and target.resolve() == Path(output).resolve():
        raise ValueError('use distinct paths for the trajectory and primary output')
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        opener = gzip.open if target.suffix == '.gz' else open
        with opener(temporary, 'wt', encoding='utf-8', newline='\n') as stream:
            recorder = TrajectoryRecorder(stream, uuid4().hex if run_id is None else run_id, stride)
            try:
                yield recorder
                recorder.finish()
            finally:
                if recorder.grid is not None:
                    recorder.grid.recorder = None
                recorder.grid = recorder.reference = recorder.writer = None
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def add_trajectory_arguments(parser):
    parser.add_argument('--trajectory', help='Optional trajectory file (.jsonl or .jsonl.gz)')
    parser.add_argument('--trajectory-stride', type=int, default=10, help='Completed ticks per sample')


def _manifest(stream):
    # The archive identity only exists after the final grid decision. Keep one
    # line pending so the last line can be checked separately from observations.
    digest = sha256()
    last = b''
    for line in stream:
        digest.update(last)
        last = line
    footer = json.loads(last)
    manifest = footer['manifest']
    digest.update(_canonical(manifest))
    if footer['sha256'] != digest.hexdigest():
        raise ValueError('trajectory checksum mismatch')
    if (set(footer) != {'manifest', 'sha256'}
            or set(manifest) != {'version', 'run', 'stride', 'source_sha256', 'source', 'rng_streams'}
            or type(manifest['version']) is not int or manifest['version'] != VERSION
            or type(manifest['stride']) is not int or manifest['stride'] < 1
            or not isinstance(manifest['run'], str) or not manifest['run']
            or _canonical(manifest['rng_streams']) != _canonical({s.name: s.value for s in Stream})
            or not isinstance(manifest['source_sha256'], str) or len(manifest['source_sha256']) != 64
            or any(c not in '0123456789abcdef' for c in manifest['source_sha256'])):
        raise ValueError('invalid trajectory manifest')
    return manifest


def _grid_inputs(archive):
    config = archive['config']
    # Tick budgets apply to every evaluation in a run, including the last
    # few evaluations when an early halt leaves less than a full step cap.
    budgets = iter(config.get('run_budgets', []))
    budget = next(budgets, None)
    spent = 0
    for record in archive['evaluations']:
        eid = record['evaluation_id']
        while budget and eid >= budget['end_evaluation']:
            budget = next(budgets, None)
        cap = config['steps_per_eval']
        if budget and budget['start_evaluation'] <= eid and budget['tick_budget'] is not None:
            cap = min(cap, budget['end_ticks'] - spent)
        yield record, config['seed'], cap
        spent += record['vm_ticks']


def _collection_inputs(source):
    seed = source['seed_plan']['seed']
    records = source['inputs']
    policy = source['contract']['cost_policy']
    length = source['features']['trace_length']
    if (not isinstance(records, list) or not records or type(length) is not int or length < 1
            or (seed is not None and (type(seed) is not int or seed < 0))
            or _canonical(source) != _canonical(_collection_reference(records, seed, policy, length))):
        raise ValueError('invalid collection reference')
    for i, record in enumerate(records):
        actual = record['seed']
        cap = record['step_cap']
        if (set(record) != {'seed', 'step_cap', 'genome', 'initial_energy', 'initial_temperature'}
                or type(actual) is not int or actual < 0 or (seed is not None and actual != seed + i)
                or type(record['initial_energy']) not in (int, float)
                or type(record['initial_temperature']) not in (int, float)
                or type(cap) is not int or cap < 0 or not isinstance(record['genome'], str)):
            raise ValueError('invalid collection input')
        yield dict(record, family=i), actual, cap


class _ReplayCheck:
    """Compare canonical writer output exactly, including integer types and every tape delta."""

    def __init__(self, stream):
        self.stream = stream
        self.count = 0

    def write(self, expected):
        self.count += 1
        if self.stream.readline() != expected.encode():
            raise ValueError(f'trajectory row {self.count} differs from deterministic replay')


def _verify(stream, manifest, archive):
    source = manifest['source']
    if archive is None:
        if source['runner'] != 'aurora_collection':
            raise ValueError('grid trajectory requires its source archive')
        inputs = _collection_inputs(source)
    else:
        if _canonical(source) != _canonical(_grid_reference(archive)):
            raise ValueError('trajectory source archive mismatch')
        inputs = _grid_inputs(archive)

    contract = source['contract']
    stream.seek(0)
    check = _ReplayCheck(stream)
    for eid, (record, seed, cap) in enumerate(inputs):
        vm = ChaosBFv3(record['genome'], seed=seed, E=record['initial_energy'],
                       T=record['initial_temperature'], cost_policy=contract['cost_policy'],
                       **contract['vm_options'])
        writer = TrajectoryWriter(check, manifest['run'], eid, start=_start(record['family'], cap))
        vm.run(cap, observe_tick=writer, stride=manifest['stride'])
        if archive is not None:
            stats = vm.get_stats()
            if (vm.steps_executed != record['vm_ticks'] or stats['info_per_energy'] != record['fitness']
                    or manual_descriptors(stats) != list(record['descriptors'][:4])):
                raise ValueError(f'trajectory differs from archive evaluation {eid}')
    if 'manifest' not in json.loads(stream.readline()) or stream.read(1):
        raise ValueError('unexpected rows after final evaluation')
    return check.count


def read_trajectory(path, archive=None, *, allow_source_mismatch=False):
    """Yield raw observations only after checking the whole file and replaying every evaluation."""
    opener = gzip.open if Path(path).suffix == '.gz' else open
    try:
        with opener(path, 'rb') as stream:
            manifest = _manifest(stream)
            installed = _source_digest()
            if manifest['source_sha256'] != installed:
                message = (f"implementation digest differs from recording "
                           f"({installed} vs {manifest['source_sha256']})")
                if not allow_source_mismatch:
                    raise ValueError(message)
                warnings.warn(message + "; checking behavior only", RuntimeWarning, stacklevel=2)
            count = _verify(stream, manifest, archive)
            stream.seek(0)
            for _ in range(count):
                yield json.loads(stream.readline())
    except (KeyError, TypeError, IndexError, EOFError, gzip.BadGzipFile, ZlibError, OverflowError) as exc:
        raise ValueError(f'invalid trajectory: {exc}') from exc


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Verify a complete trajectory against deterministic VM replay')
    parser.add_argument('trajectory', type=Path)
    parser.add_argument('--archive', type=Path, help='Grid archive or Lineage Observatory recording')
    parser.add_argument('--allow-source-mismatch', action='store_true',
                        help='Allow a different implementation digest, with a warning. Still replay all rows.')
    args = parser.parse_args()
    try:
        archive = None
        if args.archive:
            archive = json.loads(args.archive.read_text(encoding='utf-8'))
            if archive.get('kind') == 'chaosbf_lineage':
                archive = archive['archive']
        observations = evaluations = ticks = 0
        for row in read_trajectory(args.trajectory, archive,
                                   allow_source_mismatch=args.allow_source_mismatch):
            observations += 1
            if row['halt_reason'] is not None:
                evaluations += 1
                ticks += row['tick']
        print(f'Verified {observations} observations in {evaluations} evaluations over {ticks} ticks.')
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
