"""Stream versioned observations for a single ChaosBF evaluation."""

import json

import numpy as np


class TrajectoryWriter:
    def __init__(self, stream, run_id, evaluation_id):
        self.stream = stream
        self.run_id = run_id
        self.evaluation_id = evaluation_id
        self.vm = None
        self.previous = None
        self.terminal = False
        self.last_tick = -1

    def __call__(self, vm, halt_reason):
        if self.vm is not None and vm is not self.vm:
            raise ValueError("trajectory cannot mix VM instances")
        tick = vm.steps_executed
        if self.terminal or tick <= self.last_tick or (self.previous is None and tick != 0):
            raise ValueError("trajectory requires ordered ticks beginning at zero")
        row = {
            'version': 1, 'run': self.run_id, 'evaluation_id': self.evaluation_id,
            'seed': vm.seed, 'tick': tick, 'halt_reason': halt_reason,
            'output': vm.O, 'bytes_emitted': vm.bytes_emitted, 'pointer': vm.p,
            'ip': vm.ip, 'genome': ''.join(vm.code), 'stats': vm.get_stats(),
        }
        tape = np.frombuffer(bytes(vm.M), dtype=np.uint8)
        if self.previous is None:
            row['initial_tape'] = list(vm.M)
        else:
            if tape.size != self.previous.size:
                raise ValueError("trajectory tape length changed")
            changed = np.flatnonzero(tape != self.previous).tolist()
            row['tape_changes'] = [[i, vm.M[i]] for i in changed]
        self.stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
        self.vm = vm
        self.previous = tape
        self.last_tick = tick
        self.terminal = halt_reason is not None
