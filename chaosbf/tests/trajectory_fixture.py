"""Print a reproducible two-observation trajectory to standard output."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from chaosbf_v3 import ChaosBFv3
from trajectory import TrajectoryWriter


def write_fixture(stream):
    vm = ChaosBFv3('+.%', tape_size=16, seed=42)
    vm.run(steps=20, halt_at_end=True, observe_tick=TrajectoryWriter(stream, 'fixture', 0))


if __name__ == '__main__':
    write_fixture(sys.stdout)
