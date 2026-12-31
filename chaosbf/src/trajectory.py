"""Stream versioned observations for a single ChaosBF evaluation."""

import json


class TrajectoryWriter:
    def __init__(self, stream, run_id, evaluation_id):
        self.stream = stream
        self.run_id = run_id
        self.evaluation_id = evaluation_id
        self.previous = None
        self.terminal = False
        self.last_tick = -1

    def __call__(self, vm, halt_reason):
        tick = vm.steps_executed
        if self.terminal or tick <= self.last_tick or (self.previous is None and tick != 0):
            raise ValueError("trajectory requires ordered ticks beginning at zero")
        row = {
            'version': 1, 'run': self.run_id, 'evaluation_id': self.evaluation_id,
            'seed': vm.seed, 'tick': tick, 'halt_reason': halt_reason,
            'output': vm.O, 'bytes_emitted': vm.bytes_emitted, 'pointer': vm.p,
            'ip': vm.ip, 'genome': ''.join(vm.code), 'stats': vm.get_stats(),
        }
        if self.previous is None:
            row['initial_tape'] = list(vm.M)
        else:
            row['tape_changes'] = [[i, value] for i, value in enumerate(vm.M)
                                   if value != self.previous[i]]
        self.stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
        self.previous = list(vm.M)
        self.last_tick = tick
        self.terminal = halt_reason is not None
