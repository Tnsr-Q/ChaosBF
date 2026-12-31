"""Measured branch feedback, guard and saturation checks for v3."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from chaosbf_v3 import ChaosBFv3
from controller_autotune import PIDAutotuner


def controller(**kwargs):
    vm = ChaosBFv3('{', E=30000, pid_interval=1, use_variance_shaping=False, **kwargs)
    vm.rng.random = Mock(return_value=1.0)  # deterministic misses until switched
    return vm


class ControllerTests(unittest.TestCase):
    def test_active_gain_guard(self):
        for gamma in (0.399999, 0.4):
            for enabled in (True, False):
                vm = controller(ki=-0.5, gamma=gamma, anti_windup=enabled)
                expected = -0.5 if enabled and gamma < 0.4 else 0
                self.assertEqual(vm.ki, expected, "active integral gain guard")
                vm.step()
                self.assertAlmostEqual(vm.pid_i, 0.6 * expected)
                self.assertAlmostEqual(vm.T, 0.5 + 0.06 + 0.03 + vm.pid_i)

    def test_reconfigure_and_aliases(self):
        vm = controller(ki=-0.05)
        vm.step()
        vm.variance_shaping_gamma = 0.4
        self.assertEqual(vm.ki, 0)
        vm.pid_ki = -1
        vm.step()
        self.assertEqual(vm.pid_i, 0)
        vm.configure_controller(ki=-0.1, gamma=0.3)
        self.assertEqual(vm.pid_ki, -0.1)
        vm.anti_windup = False
        self.assertEqual(vm.ki, 0)
        vm.configure_controller(kp=0.2, ki=0.1)
        vm.step()
        self.assertAlmostEqual(vm.pid_p, 0.12)
        self.assertAlmostEqual(vm.pid_i, 0.18)

    def test_invalid_configuration_is_atomic(self):
        vm = controller()
        for key in ('kp', 'ki', 'kd', 'gamma', 'branch_target', 'integral_limit',
                    'T_min', 'T_max', 'var_alpha', 'var_target', 'pid_interval'):
            for invalid in (float('nan'), float('inf'), -float('inf')):
                with self.assertRaises(ValueError):
                    ChaosBFv3('{', **{key: invalid})
                with self.assertRaises(ValueError):
                    vm.configure_controller(**{'ki': 0.3, key: invalid})
                self.assertEqual(vm.ki, 0.01)

    def test_no_data_or_stale_data(self):
        vm = ChaosBFv3('+.', seed=42, E=500)
        vm.run(200)
        stats = vm.get_stats()
        self.assertEqual(stats['branch_count'], 0)
        self.assertIsNone(stats['branch_rate'])
        self.assertEqual(stats['pid_updates'], 0)
        with self.assertRaises(ValueError):
            PIDAutotuner('+.', steps_per_eval=100).evaluate([0.1, 0.01, 0.05, 0.02])
        vm = ChaosBFv3('{' + '.' * 199, E=500, seed=0)
        vm.run(50)
        initial = vm.T
        vm.run(150)
        self.assertEqual(vm.pid_updates, 1)
        self.assertEqual(vm.T, initial)

    def test_direction_and_rolling_counts(self):
        vm = controller(branch_target=0.7)
        vm.step()
        self.assertGreater(vm.T, 0.5)
        self.assertAlmostEqual(vm.pid_p, 0.07)
        vm.rng.random.return_value = 0
        vm.run(199)
        self.assertEqual(vm.branching_factor(), 199 / 200)
        vm.step()
        stats = vm.get_stats()
        self.assertEqual(stats['branch_count'], 200)
        self.assertEqual(stats['branch_rate'], 1)
        self.assertEqual(stats['branch_hits'], 200)
        self.assertEqual(stats['branch_trials'], 201)
        vm = controller()
        vm.rng.random.return_value = 0
        vm.step()
        self.assertLess(vm.T, 0.5)

    def test_integral_limits_and_recovery(self):
        for temp, draw, direction in ((2, 1, -1), (0.01, 0, 1)):
            vm = controller(T=temp, lambda_window=1, integral_limit=2)
            vm.rng.random.return_value = draw
            vm.run(100)
            self.assertEqual(vm.pid_integral, 0)
            self.assertEqual(vm.T, temp)
            vm.rng.random.return_value = 1 - draw
            vm.step()
            self.assertGreater((vm.T - temp) * direction, 0)
            vm.run(10)
            self.assertEqual(vm.pid_integral, direction * 2)
        vm = controller(anti_windup=False)
        vm.run(200)
        self.assertEqual(vm.pid_integral, 10)

    def test_variance_shaping_term(self):
        vm = controller(kp=0, ki=0, kd=0, gamma=0.5, var_alpha=1.0)
        vm.step()
        self.assertEqual(vm.T, 0.5)
        vm.use_variance_shaping = True
        vm.step()
        self.assertAlmostEqual(vm.var_ema, 0.36)
        self.assertAlmostEqual(vm.pid_variance, 0.5 * (0.05 - 0.36))
        self.assertAlmostEqual(vm.T, 0.5 + vm.pid_variance)


if __name__ == '__main__':
    unittest.main()
