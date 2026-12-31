"""Print matched controller-on/off traces as CSV."""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from chaosbf_v3 import ChaosBFv3


def main():
    writer = csv.writer(sys.stdout, lineterminator='\n')
    fields = ('branch_trials', 'branch_hits', 'branch_count', 'branch_rate',
              'pid_updates', 'pid_integral', 'temperature', 'energy')
    writer.writerow(('seed', 'pid', *fields))
    for seed in (0, 1, 7, 42, 123):
        for enabled in (False, True):
            vm = ChaosBFv3('{', E=30000, T=0.1, seed=seed, use_pid=enabled,
                           use_variance_shaping=False)
            for ticks in range(50, 6001, 50):
                vm.run(50)
                stats = vm.get_stats()
                if stats['branch_trials'] != ticks:
                    raise RuntimeError(f'Incomplete run for seed {seed} at {ticks}')
                writer.writerow((seed, int(enabled), *(stats[k] for k in fields)))


if __name__ == '__main__':
    main()
