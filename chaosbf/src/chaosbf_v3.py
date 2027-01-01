#!/usr/bin/env python3
"""
ChaosBF v3.0 interpreter for self-modifying programs with simulated energy.

See chaosbf/docs/v3_measurements.md for batch runs, passive measurements
and seeded experiments.
"""

import random
import secrets
import zlib
from math import log2, exp, isfinite
from operator import index
from typing import List, Optional, Dict, Sequence
import json
from dataclasses import dataclass, replace
from collections import deque
import numpy as np


OPS = "><+-[].,^v:;?*@=!{}#%~"
SAFE_OPS = "><+-.,^v:?*@=!#%~"  # Historical search emitter alphabet

# VM proposals include every nonstructural opcode and never replace an op
# with itself. Every legal edit has an equally likely reverse at fixed radius.
MUTATION_OPS = ''.join(op for op in OPS if op not in '[]{}')
MUTATION_CHOICES = {op: MUTATION_OPS.replace(op, '') for op in MUTATION_OPS}

# Signed changes in simulated energy, before depth and write charges.
LEGACY_COST_POLICY = 1
COST_POLICY = 2
WINDOW_ENTROPY_POLICY = 3
_BASE_DELTAS = {
    '>': -1, '<': -1, '+': -2, '-': -2, '.': -1, ',': -1,
    '^': -1, 'v': -1, ':': 0, ';': 0, '?': -2, '*': -10, '@': -6,
    '=': 0, '!': -1, '{': -2, '}': 0, '#': 0, '%': -1, '~': -1,
}
_COST_POLICIES = {
    COST_POLICY: _BASE_DELTAS,
    WINDOW_ENTROPY_POLICY: _BASE_DELTAS,
    LEGACY_COST_POLICY: {**_BASE_DELTAS, '-': 1, '~': 5},
}
LEARNING_WINDOW = 1000
FITNESS_VERSION = 1


def K(b: str) -> float:
    """Fitness v1 complexity proxy for the current output buffer.

    Under 20 characters, use Shannon entropy in bits times length.
    At 20 characters and above, use the nonnegative size reduction from
    zlib level 9 over Latin-1 bytes, with length as the encoding fallback.
    """
    if not b:
        return 0.0

    n = len(b)

    # Short-string path: Shannon entropy × length
    if n < 20:
        from collections import Counter
        counts = Counter(b)
        entropy = 0.0
        for c in counts.values():
            p = c / n
            if p > 0:
                entropy -= p * log2(p)
        return entropy * n

    # Long-string path: incompressibility via zlib
    try:
        c = zlib.compress(b.encode('latin1'), level=9)
        return max(0.0, n - len(c))
    except Exception:
        return float(n)


def ema(value: float, prev_ema: float, alpha: float = 0.2) -> float:
    """Exponential moving average."""
    return alpha * value + (1 - alpha) * prev_ema


@dataclass(frozen=True)
class ControllerConfig:
    """Validated, active settings for the branch hit rate controller."""
    kp: float
    ki: float
    kd: float
    gamma: float
    anti_windup: bool
    branch_target: float
    integral_limit: float
    pid_interval: int
    var_target: float
    var_alpha: float
    T_min: float
    T_max: float

    def __post_init__(self):
        for name, value in vars(self).items():
            if not isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not isinstance(self.anti_windup, bool):
            raise ValueError("anti_windup must be a boolean")
        if not isinstance(self.pid_interval, int) or self.pid_interval < 1:
            raise ValueError("pid_interval must be a positive integer")
        if not 0 <= self.branch_target <= 1 or self.integral_limit < 0:
            raise ValueError("branch_target must be in [0, 1] and integral_limit nonnegative")
        if not 0 <= self.var_alpha <= 1 or self.var_target < 0:
            raise ValueError("var_alpha must be in [0, 1] and var_target nonnegative")
        if self.T_min >= self.T_max:
            raise ValueError("T_min must be less than T_max")
        if self.ki < 0 and (self.gamma >= 0.4 or not self.anti_windup):
            object.__setattr__(self, "ki", 0.0)


def _controller_parameter(name):
    """Route direct writes, including legacy gain aliases, through validation."""
    return property(
        lambda vm: getattr(vm._controller, name),
        lambda vm, value: vm.configure_controller(**{name: value}),
    )


class ChaosBFv3:
    """A single v3 interpreter with its own tape, controller and random stream."""

    kp = pid_kp = _controller_parameter("kp")
    ki = pid_ki = _controller_parameter("ki")
    kd = pid_kd = _controller_parameter("kd")
    gamma = variance_shaping_gamma = _controller_parameter("gamma")
    anti_windup = _controller_parameter("anti_windup")
    branch_target = _controller_parameter("branch_target")
    integral_limit = _controller_parameter("integral_limit")
    pid_interval = _controller_parameter("pid_interval")
    var_target = _controller_parameter("var_target")
    var_alpha = _controller_parameter("var_alpha")
    T_min = _controller_parameter("T_min")
    T_max = _controller_parameter("T_max")
    
    def __init__(
        self,
        code: str,
        E: float = 200.0,
        T: float = 0.5,
        tau: float = 0.1,
        theta: float = 5.0,
        w: int = 8,
        tape_size: int = 65536,
        seed: Optional[int] = None,
        # PID controller parameters
        use_pid: bool = True,
        kp: float = 0.1,
        ki: float = 0.01,
        kd: float = 0.05,
        pid_interval: int = 50,
        # Variance shaping parameters
        use_variance_shaping: bool = True,
        gamma: float = 0.02,
        var_target: float = 0.05,
        var_alpha: float = 0.01,
        # Temperature bounds
        T_min: float = 0.01,
        T_max: float = 2.0,
        # Mutation parameters
        grammar_aware: bool = True,
        wild_mutation_rate: float = 0.1,
        adaptive_mutation: bool = True,
        # Learning parameters
        learning_cap: float = 0.5,
        learning_rate_limit: float = 0.05,
        # Leak parameters
        leak_max: float = 10.0,
        # Lambda estimation
        lambda_window: int = 200,
        # Metropolis parameters
        use_metropolis: bool = False,
        # Lyapunov estimation
        track_lyapunov: bool = False,
        verbose: bool = False,
        quiet: Optional[bool] = None,
        cost_policy: int = COST_POLICY,
        anti_windup: bool = True,
        branch_target: float = 0.60,
        integral_limit: float = 10.0,
        mutation_radius: float = 0.1,
        observe_mutation=None,
        observe_write=None,
    ):
        """Initialize ChaosBF v3.0. Library runs are silent unless verbose or quiet=False."""
        
        # Set random seed for reproducibility
        self.seed = seed if seed is not None else secrets.randbits(32)
        self.rng = random.Random(self.seed)
        
        self.code = list(code)
        self.ip = 0
        self.stack = []
        
        # Memory tape
        self.M = [0] * tape_size
        self.p = 0
        self.tape_size = tape_size
        
        # Output buffer
        self.O = ""
        self.bytes_emitted = 0
        
        # Thermodynamic state
        if type(cost_policy) is not int or cost_policy not in _COST_POLICIES:
            raise ValueError(f"Unknown cost policy: {cost_policy!r}")
        self.cost_policy = cost_policy
        self.observe_write = observe_write
        self.write_energy_credit = 0.0
        self.write_energy_debit = 0.0
        self.E = E
        self.E_initial = E
        self.T = T
        self.S = 0.0
        self.tau = tau
        self.theta = theta
        self.w = w
        self.leak_max = leak_max
        
        # Evolution state
        self.G = []
        self.elite = []
        
        # Each opening brace contributes exactly one trial, even on a miss.
        if not isinstance(lambda_window, int) or lambda_window < 1:
            raise ValueError("lambda_window must be a positive integer")
        self.lambda_window = lambda_window
        self.branch_children = deque(maxlen=lambda_window)
        self.branch_trials = 0
        self.branch_hits = 0
        self._last_pid_trial = 0
        self.lambda_history = deque(maxlen=lambda_window)
        
        # Local entropy cache
        self.slocal = 0.0
        
        # PID controller state
        self.use_pid = use_pid
        if not isfinite(T):
            raise ValueError("T must be finite")
        self._controller = ControllerConfig(
            kp=kp, ki=ki, kd=kd, gamma=gamma, anti_windup=anti_windup,
            branch_target=branch_target, integral_limit=integral_limit,
            pid_interval=pid_interval, var_target=var_target, var_alpha=var_alpha,
            T_min=T_min, T_max=T_max,
        )
        self.pid_integral = 0.0
        self.pid_prev_error = 0.0
        self.pid_p = 0.0
        self.pid_i = 0.0
        self.pid_d = 0.0
        
        # Variance shaping (dual-loop control)
        self.use_variance_shaping = use_variance_shaping
        self.var_ema = 0.0
        self.pid_variance = 0.0
        
        # Retain the grammar settings for API compatibility. VM proposals
        # now always preserve structural instructions, even with the gate off.
        self.grammar_aware = grammar_aware
        self.wild_mutation_rate = wild_mutation_rate
        self.adaptive_mutation = adaptive_mutation
        
        # Learning parameters
        if not 0 <= learning_rate_limit <= 0.05:
            raise ValueError("learning_rate_limit must be between 0 and 0.05")
        if not 0 <= learning_cap:
            raise ValueError("learning_cap must be nonnegative")
        self.learning_cap = learning_cap
        self.learning_rate_limit = learning_rate_limit
        self.learning_credit_total = 0.0
        self._start_learning_window(0)
        
        # Metropolis acceptance
        self.use_metropolis = use_metropolis
        self.metropolis_accepts = 0
        self.metropolis_rejects = 0
        self.metropolis_target_acceptance = (0.23, 0.30)
        self.mutation_radius = mutation_radius
        self.mutation_radius_updates = 0
        self.observe_mutation = observe_mutation
        self.last_mutation_size = 0
        self._window_accepts = 0
        self._window_decisions = 0
        
        # Lyapunov estimation
        self.track_lyapunov = track_lyapunov
        self.lyapunov_estimate = 0.0
        
        # Statistics
        self.steps_executed = 0
        self.mutations = 0
        self.mutations_wild = 0
        self.replications = 0
        self.crossovers = 0
        self.learns = 0
        self.pid_updates = 0
        
        # Temporal derivatives with EMA smoothing
        self.prev_S = 0.0
        self.prev_K = 0.0
        self.dS_dt_ema = 0.0
        self.dK_dt_ema = 0.0
        self.entropy_slope_alpha = 0.2
        
        # Energy window for descriptor computation
        self.E_window_start = E
        self.E_window_steps = 100
        self.E_window_used = 0.0
        
        self.quiet = not verbose if quiet is None else quiet
        self.verbose = verbose and not self.quiet
    
    def sense_entropy(self) -> float:
        """Calculate local entropy using Shannon entropy."""
        a = max(0, self.p - self.w)
        b = min(len(self.M), self.p + self.w + 1)
        window = self.M[a:b]
        
        if not window:
            return 0.0
        
        total = len(window)
        hist = {}
        for v in window:
            hist[v] = hist.get(v, 0) + 1
        
        # Every histogram bin has a positive count. Sensing consumes no VM draws.
        H = 0.0
        for count in hist.values():
            p = count / total
            H -= p * log2(p)
        return H
    
    @staticmethod
    def _window_entropy(window):
        from collections import Counter
        counts = Counter(window)
        return -sum((count / len(window)) * log2(count / len(window))
                    for count in counts.values()) if window else 0.0

    def landauer_cost_exact(self, window_before: List[int], window_after: List[int]) -> float:
        """Compute the dimensionless entropy adjustment for two fixed windows."""
        delta = self._window_entropy(window_after) - self._window_entropy(window_before)
        return min(self.T * delta, 0.5)

    def write_cell(self, value: int, *, legacy_charge: bool = True):
        """Apply one tape write and its policy-specific energy adjustment."""
        old = self.M[self.p]
        if self.cost_policy == WINDOW_ENTROPY_POLICY:
            start = max(0, self.p - 8)
            end = min(len(self.M), self.p + 9)
            before = self.M[start:end]
            after = before.copy()
            after[self.p - start] = value
            delta_entropy = self._window_entropy(after) - self._window_entropy(before)
            adjustment = min(self.T * delta_entropy, 0.5)
        else:
            delta_entropy = None
            adjustment = self.landauer_cost(old, value) if legacy_charge else 0.0
        self.M[self.p] = value
        self.E += adjustment
        self.write_energy_credit += max(0.0, adjustment)
        self.write_energy_debit += max(0.0, -adjustment)
        if self.observe_write is not None:
            self.observe_write({"tick": self.steps_executed, "address": self.p,
                                "before": old, "after": value, "delta_entropy": delta_entropy,
                                "adjustment": adjustment})

    def landauer_cost(self, cell_value_before: int, cell_value_after: int) -> float:
        """Apply the fixed nonzero-to-zero write charge under policies 1 and 2."""
        return -0.5 if cell_value_before != 0 and cell_value_after == 0 else 0.0

    def deltaE(self, op: str, depth: int = 0) -> float:
        """Signed base change including depth, excluding write and learning effects."""
        leak = min(self.leak_max, 1.0 + depth / 3.0) if op in '[]{}' else 0.0
        return _COST_POLICIES[self.cost_policy].get(op, 0) - leak

    def local_deltaE_map(self, code: List[str]) -> np.ndarray:
        """
        Compute local energy cost map for energy-aware crossover.
        
        Returns array of local ΔE costs for each position in code.
        """
        costs = np.zeros(len(code))
        depth = 0
        
        for i, op in enumerate(code):
            if op == '[' or op == '{':
                depth += 1
            elif op == ']' or op == '}':
                depth = max(0, depth - 1)
            
            costs[i] = abs(self.deltaE(op, depth))
        
        return costs
    
    @property
    def mutation_radius(self) -> float:
        return self._mutation_radius

    @mutation_radius.setter
    def mutation_radius(self, value: float):
        self._mutation_radius = min(0.5, max(0.01, value))

    @property
    def metropolis_acceptance_rate(self) -> Optional[float]:
        decisions = self.metropolis_accepts + self.metropolis_rejects
        return self.metropolis_accepts / decisions if decisions else None

    def mutate_one(self) -> Optional[bool]:
        """Decide one complete proposal. Return None if no edit is possible."""
        eligible = [i for i, op in enumerate(self.code) if op in MUTATION_CHOICES]
        if not eligible:
            return None

        k = max(1, round(len(eligible) * self.mutation_radius))
        candidate = self.code.copy()
        for i in self.rng.sample(eligible, k):
            candidate[i] = self.rng.choice(MUTATION_CHOICES[self.code[i]])

        # A heuristic on static instruction costs. Editing code does not
        # itself change the tape, energy or entropy.
        accepted = True
        if self.use_metropolis:
            delta = self._estimate_energy_cost(candidate) - self._estimate_energy_cost(self.code)
            if delta > 0:
                accepted = self.T > 0 and self.rng.random() < exp(-delta / self.T)

        self.last_mutation_size = k
        if accepted:
            self.code = candidate
            self.mutations += 1
            self.metropolis_accepts += 1
        else:
            self.metropolis_rejects += 1

        radius_before = self.mutation_radius
        if self.use_metropolis and self.adaptive_mutation:
            self._window_decisions += 1
            self._window_accepts += int(accepted)
            if self._window_decisions == 100:
                self._tune_mutation_radius()
        if self.observe_mutation is not None:
            self.observe_mutation(k, accepted, radius_before != self.mutation_radius)
        return accepted

    def crossover_energy_aware(self, mate_code: str):
        """
        Energy-aware crossover: cut at minimal ΔE valleys.
        
        This dramatically improves offspring viability.
        """
        if not mate_code or not self.code:
            return
        
        mate = list(mate_code)
        k = min(len(self.code), len(mate))
        
        if k < 3:
            # Fallback to random cut
            cut = self.rng.randint(1, k - 1) if k > 1 else 1
        else:
            # Compute local cost map
            costs = self.local_deltaE_map(self.code[:k])
            
            # Smooth with simple moving average
            window = min(9, k // 3)
            if window >= 3:
                smoothed = np.convolve(costs, np.ones(window)/window, mode='valid')
                # Find minimum in smoothed costs
                cut = np.argmin(smoothed) + window // 2
                cut = max(1, min(cut, k - 1))
            else:
                cut = np.argmin(costs)
                cut = max(1, min(cut, k - 1))
        
        self.code = self.code[:cut] + mate[cut:]
        self.crossovers += 1
    
    def crossover(self):
        """Standard crossover (kept for compatibility)."""
        if not self.G or not self.code:
            return
        
        mate = self.rng.choice(self.G)
        self.crossover_energy_aware(mate)
    
    def replicate(self) -> Optional[str]:
        """Bank a pre-burst copy above the resource threshold, then propose edits."""
        if not self.code or self.free_energy() <= self.theta:
            return None

        genome = ''.join(self.code)
        self.G.append(genome)
        self.replications += 1
        for _ in range(max(1, int(self.T * 3))):
            self.mutate_one()
        return genome

    def _start_learning_window(self, tick: int):
        """Fix the allowance before the first instruction of each window."""
        self.learning_window_start = tick
        self.learning_budget = self.learning_rate_limit * max(0.0, self.E)
        self.learning_energy_gained = 0.0

    def learn(self):
        """Remove cancelling pairs and credit only the available allowance."""
        before = ''.join(self.code)
        after = before.replace('+-', '').replace('-+', '')
        after = after.replace('><', '').replace('<>', '')
        if before == after:
            return

        self.code = list(after)
        available = self.learning_budget - self.learning_energy_gained
        if available <= 0:
            return

        saved = self._estimate_energy_cost(before) - self._estimate_energy_cost(after)
        complexity_loss = max(0.0, K(before) - K(after)) * 0.1
        credit = min(self.learning_cap * (saved - self.T * complexity_loss), available)
        if credit > 0:
            self.E += credit
            self.learning_energy_gained += credit
            self.learning_credit_total += credit
            self.learns += 1

    def _estimate_energy_cost(self, code: Sequence[str]) -> float:
        """Static sum of absolute instruction costs under the active policy."""
        cost = 0.0
        depth = 0
        for c in code:
            if c == '[' or c == '{':
                depth += 1
            elif c == ']' or c == '}':
                depth = max(0, depth - 1)
            cost += abs(self.deltaE(c, depth))
        return cost

    def _tune_mutation_radius(self):
        """Update once per disjoint block of 100 gated decisions."""
        low, high = self.metropolis_target_acceptance
        rate = self._window_accepts / self._window_decisions
        if rate < low:
            self.mutation_radius *= 0.9
        elif rate > high:
            self.mutation_radius *= 1.1
        self.mutation_radius_updates += 1
        self._window_accepts = self._window_decisions = 0

    def configure_controller(self, **changes):
        """Validate a set of changes atomically and bound any existing integral."""
        self._controller = replace(self._controller, **changes)
        self.pid_integral = max(-self.integral_limit, min(self.pid_integral, self.integral_limit))

    def free_energy(self) -> float:
        """Compute free energy F = E - T*S."""
        return self.E - self.T * self.S

    def branching_factor(self) -> Optional[float]:
        """Legacy name for the observed hit fraction in the latest branch trials."""
        if not self.branch_children:
            return None
        return sum(self.branch_children) / len(self.branch_children)

    def _branch_summary(self) -> str:
        rate = self.branching_factor()
        return "n/a (0 trials)" if rate is None else f"{rate:.3f} ({len(self.branch_children)} trials)"

    def lambda_volatility_estimate(self) -> float:
        """Standard deviation of the rates sampled by PID updates."""
        if len(self.lambda_history) < 2:
            return 0.0
        return float(np.std(self.lambda_history))

    def update_pid_controller(self):
        """Apply one correction per fresh observation, skipping empty or stale windows."""
        if not self.use_pid or self.branch_trials == self._last_pid_trial:
            return
        rate = self.branching_factor()
        if rate is None:
            return
        self._last_pid_trial = self.branch_trials
        self.lambda_history.append(rate)

        # Higher temperatures increase the probability of a hit.
        error = self.branch_target - rate
        self.pid_p = self.kp * error
        self.pid_d = self.kd * (error - self.pid_prev_error)
        self.pid_variance = 0.0
        if self.use_variance_shaping:
            self.var_ema = ema(error ** 2, self.var_ema, self.var_alpha)
            self.pid_variance = self.gamma * (self.var_target - self.var_ema)

        # Freeze only an integral increment that would deepen saturation.
        # Using the change in the I term handles either sign of ki.
        candidate = max(-self.integral_limit, min(self.integral_limit, self.pid_integral + error))
        base = self.T + self.pid_p + self.pid_d + self.pid_variance
        proposed = base + self.ki * candidate
        increment = self.ki * (candidate - self.pid_integral)
        pushes_outward = ((proposed > self.T_max and increment > 0) or
                          (proposed < self.T_min and increment < 0))
        if not self.anti_windup or not pushes_outward:
            self.pid_integral = candidate
        self.pid_i = self.ki * self.pid_integral
        self.T = max(self.T_min, min(self.T_max, base + self.pid_i))

        self.pid_prev_error = error
        self.pid_updates += 1
        if self.verbose:
            print(f"PID: hit rate={self._branch_summary()}, target={self.branch_target:.3f}, "
                  f"T={self.T:.3f}, variance correction={self.pid_variance:.4f}")

    def update_temporal_derivatives(self):
        """Update dS/dt and dK/dt with EMA smoothing."""
        current_K = K(self.O)
        
        # Raw derivatives
        dS_raw = self.S - self.prev_S
        dK_raw = current_K - self.prev_K
        
        # EMA smoothing
        self.dS_dt_ema = ema(dS_raw, self.dS_dt_ema, self.entropy_slope_alpha)
        self.dK_dt_ema = ema(dK_raw, self.dK_dt_ema, self.entropy_slope_alpha)
        
        self.prev_S = self.S
        self.prev_K = current_K
    
    def compute_descriptors(self) -> Dict[str, Optional[float]]:
        """Read descriptors for the last completed tick without advancing the window."""
        # Complexity of current output
        K_output = K(self.O)
        
        # Fitness v1: signed complexity EMA over absolute window energy change.
        info_per_energy = self.dK_dt_ema / max(1.0, self.E_window_used / self.E_window_steps)
        
        # Entropy slope (EMA-smoothed)
        entropy_slope = self.dS_dt_ema
        
        # No deviation can be computed before the first trial.
        rate = self.branching_factor()
        lambda_dev = abs(rate - self.branch_target) if rate is not None else None
        
        # Volatility
        volatility = self.lambda_volatility_estimate()
        
        return {
            'lambda_dev': lambda_dev,
            'info_per_energy': info_per_energy,
            'entropy_slope': entropy_slope,
            'volatility': volatility,
            'K_output': K_output
        }
    
    def step(self) -> bool:
        """Finish one instruction, or return False without changing a halted VM."""
        if self.E <= 0 or not self.code:
            return False
        
        self.ip = self.ip % len(self.code)
        op = self.code[self.ip]
        depth = len(self.stack)
        
        # Update local entropy if needed
        if op == ':':
            self.slocal = self.sense_entropy()
        
        # Apply energy cost
        self.E += self.deltaE(op, depth)
        
        # Execute operation
        if op == '>':
            self.p = (self.p + 1) % self.tape_size
            
        elif op == '<':
            self.p = (self.p - 1) % self.tape_size
            
        elif op == '+':
            new_val = (self.M[self.p] + 1) & 0xFF
            self.write_cell(new_val)
            
        elif op == '-':
            new_val = (self.M[self.p] - 1) & 0xFF
            self.write_cell(new_val)
            
        elif op == '.':
            self.O += chr(self.M[self.p])
            self.bytes_emitted += 1
            
        elif op == ',':
            new_val = 0
            self.write_cell(new_val)
            
        elif op == '[':
            if self.M[self.p] == 0:
                bal = 1
                while bal and self.ip + 1 < len(self.code):
                    self.ip += 1
                    c = self.code[self.ip]
                    if c == '[':
                        bal += 1
                    elif c == ']':
                        bal -= 1
            else:
                self.stack.append(self.ip)
                
        elif op == ']':
            if self.M[self.p] != 0 and self.stack:
                self.ip = self.stack[-1]
            else:
                if self.stack:
                    self.stack.pop()
                    
        elif op == '^':
            self.T += self.tau
            self.T = min(self.T_max, self.T)
            
        elif op == 'v':
            self.T = max(self.T_min, self.T - self.tau)
            
        elif op == ':':
            pass
            
        elif op == ';':
            self.S += self.slocal
            
        elif op == '?':
            p_mut = min(0.95, 0.2 + 0.6 * self.T)
            if self.rng.random() < p_mut:
                self.mutate_one()
                
        elif op == '*':
            self.replicate()
                
        elif op == '@':
            self.crossover()
            
        elif op == '=':
            self.learn()
            
        elif op == '!':
            # Elite score: reward output complexity per unit of energy *spent*.
            # Energy spent is (E_initial - E); clamp to avoid div-by-zero or
            # crediting energy gains.  The old formula used |E - E_initial| in
            # the denominator which made the score ~0 as soon as any energy was
            # consumed (denominator ~200 while K_output << 200).  The fix uses
            # energy_spent in the *denominator divisor* so spending energy is
            # expected and only the *efficiency* matters, with a much lower
            # promotion bar (0.01 instead of 1.0).
            energy_spent = max(1.0, self.E_initial - self.E)
            score = K(self.O) / (1 + energy_spent / self.E_initial)
            if score > 0.01:
                self.elite.append(''.join(self.code))
                
        elif op == '{':
            p_branch = min(0.9, 0.3 + 0.4 * self.T)
            hit = int(self.rng.random() < p_branch)
            if hit:
                self.write_cell(self.M[self.p] ^ 1, legacy_charge=False)
            self.branch_children.append(hit)
            self.branch_trials += 1
            self.branch_hits += hit
            
        elif op == '}':
            pass
            
        elif op == '#' and not self.quiet:
            F = self.free_energy()
            print(f"E={self.E:.1f} T={self.T:.2f} S={self.S:.2f} F={F:.2f} "
                  f"branch hit rate={self._branch_summary()}")
            
        elif op == '%':
            if not self.quiet:
                print(self.O)
            # Sample the output before clearing the buffer.
            self.update_temporal_derivatives()
            self.O = ""
            
        elif op == '~':
            if self.free_energy() < 0 and self.elite:
                self.code = list(self.rng.choice(self.elite))
                self.T *= 0.8
        
        self.ip = self.ip + 1
        self.steps_executed += 1
        if self.steps_executed % LEARNING_WINDOW == 0:
            self._start_learning_window(self.steps_executed)
        
        # PID controller update
        if self.use_pid and self.steps_executed % self.pid_interval == 0:
            self.update_pid_controller()
        
        # Update temporal derivatives periodically
        if self.steps_executed % 10 == 0:
            self.update_temporal_derivatives()

        # Keep the completed window's usage visible on the boundary tick.
        # The next step measures a fresh partial window from this baseline.
        self.E_window_used = abs(self.E_window_start - self.E)
        if self.steps_executed % self.E_window_steps == 0:
            self.E_window_start = self.E
        
        return True
    
    def run(self, steps: int = 20000, halt_at_end: bool = False, *, observe_tick=None, stride: int = 10):
        """Run the interpreter."""
        if self.verbose:
            print(f"Starting ChaosBF v3.0")
            print(f"  Seed: {self.seed}")
            print(f"  E={self.E}, T={self.T}")
            print(f"  PID: {'enabled' if self.use_pid else 'disabled'}")
            print(f"  Variance shaping: {'enabled' if self.use_variance_shaping else 'disabled'}")
            print(f"  Metropolis: {'enabled' if self.use_metropolis else 'disabled'}")
            print()
        
        if observe_tick is None:
            for _ in range(steps):
                if halt_at_end and self.ip >= len(self.code):
                    break
                if not self.step():
                    break
        else:
            # Match range(steps) before the observer sees any state.
            self._run_observed(index(steps), halt_at_end, observe_tick, stride)

        if not self.quiet:
            print("\n=== HALT ===")
            self.print_stats()
            if self.O:
                print(f"\nFinal Output: {self.O}")
        
        return self.O
    
    def _run_observed(self, steps, halt_at_end, observe_tick, stride):
        if type(stride) is not int or stride < 1:
            raise ValueError("stride must be a positive integer")
        completed = 0
        while True:
            if self.E <= 0:
                reason = "energy_exhausted"
            elif not self.code:
                reason = "empty_genome"
            elif halt_at_end and self.ip >= len(self.code):
                reason = "end_of_program"
            elif completed >= steps:
                reason = "step_cap"
            else:
                reason = None
            if completed % stride == 0 or reason:
                observe_tick(self, reason)
            if reason or not self.step():
                break
            completed += 1

    def print_stats(self):
        """Print final statistics."""
        print(f"Final state:")
        print(f"  Seed: {self.seed}")
        print(f"  Cost policy: {self.cost_policy}")
        print(f"  Energy: {self.E:.2f}")
        print(f"  Learning credit: {self.learning_credit_total:.2f}")
        print(f"  Temperature: {self.T:.2f}")
        print(f"  Entropy: {self.S:.2f}")
        print(f"  Free Energy: {self.free_energy():.2f}")
        print(f"  Branch hit rate: {self._branch_summary()}")
        print(f"  Branch rate volatility: {self.lambda_volatility_estimate():.4f}")
        print(f"  Steps: {self.steps_executed}")
        print(f"  Mutations: {self.mutations}")
        print(f"  Replications: {self.replications}")
        print(f"  Crossovers: {self.crossovers}")
        print(f"  Learns: {self.learns}")
        print(f"  PID Updates: {self.pid_updates}")
        print(f"  Mutation decisions: {self.metropolis_accepts} accepts, {self.metropolis_rejects} rejects")
        print(f"  Mutation radius: {self.mutation_radius:.4f} ({self.mutation_radius_updates} updates)")
        print(f"  Genome Bank Size: {len(self.G)}")
        print(f"  Elite Count: {len(self.elite)}")
        print(f"  Output Complexity: {K(self.O):.2f}")
        print(f"  dS/dt (EMA): {self.dS_dt_ema:.3f}")
        print(f"  dK/dt (EMA): {self.dK_dt_ema:.3f}")
    
    def get_stats(self) -> dict:
        """Return current statistics."""
        descriptors = self.compute_descriptors()
        rate = self.branching_factor()
        
        return {
            'seed': self.seed,
            'cost_policy': self.cost_policy,
            'write_energy_credit': self.write_energy_credit,
            'write_energy_debit': self.write_energy_debit,
            'fitness_version': FITNESS_VERSION,
            'energy': self.E,
            'learning_credit_total': self.learning_credit_total,
            'learning_window_start': self.learning_window_start,
            'learning_budget': self.learning_budget,
            'learning_energy_gained': self.learning_energy_gained,
            'temperature': self.T,
            'entropy': self.S,
            'free_energy': self.free_energy(),
            'branching_factor': rate,
            'branch_rate': rate,
            'branch_count': len(self.branch_children),
            'branch_trials': self.branch_trials,
            'branch_hits': self.branch_hits,
            'branch_target': self.branch_target,
            'lambda_volatility': descriptors['volatility'],
            'steps': self.steps_executed,
            'mutations': self.mutations,
            'mutations_wild': self.mutations_wild,
            'replications': self.replications,
            'crossovers': self.crossovers,
            'learns': self.learns,
            'pid_updates': self.pid_updates,
            'use_metropolis': self.use_metropolis,
            'metropolis_acceptance_rate': self.metropolis_acceptance_rate,
            'mutation_radius': self.mutation_radius,
            'mutation_radius_updates': self.mutation_radius_updates,
            'last_mutation_size': self.last_mutation_size,
            'metropolis_accepts': self.metropolis_accepts,
            'metropolis_rejects': self.metropolis_rejects,
            'genome_bank_size': len(self.G),
            'elite_count': len(self.elite),
            'output_length': len(self.O),
            'output_complexity': descriptors['K_output'],
            'dS_dt_ema': self.dS_dt_ema,
            'dK_dt_ema': self.dK_dt_ema,
            'pid_p': self.pid_p,
            'pid_i': self.pid_i,
            'pid_d': self.pid_d,
            'pid_integral': self.pid_integral,
            'pid_variance': self.pid_variance,
            'var_ema': self.var_ema,
            **descriptors
        }
    
    def snapshot(self) -> dict:
        """Create a complete snapshot."""
        return {
            'code': ''.join(self.code),
            'ip': self.ip,
            'tape': self.M[:100],
            'pointer': self.p,
            'output': self.O,
            'stats': self.get_stats(),
            'genome_bank': self.G.copy(),
            'elite': self.elite.copy()
        }


def main():
    """Command-line interface for ChaosBF v3.0."""
    import argparse
    
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('code', help='Program code')
    parser.add_argument('--energy', type=float, default=200.0)
    parser.add_argument('--cost-policy', type=int, choices=sorted(_COST_POLICIES),
                        default=COST_POLICY, help='1 uses legacy rewards, 2 is the baseline, 3 adds experimental window entropy accounting')
    parser.add_argument('--temp', type=float, default=0.5)
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--no-pid', action='store_true')
    parser.add_argument('--no-variance', action='store_true')
    parser.add_argument('--metropolis', action='store_true')
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--verbose', action='store_true')
    output.add_argument('--quiet', action='store_true', help='Suppress all VM output')
    output.add_argument('--json', action='store_true', help='Print only the final stats as JSON')
    
    args = parser.parse_args()
    
    cbf = ChaosBFv3(
        args.code,
        E=args.energy,
        cost_policy=args.cost_policy,
        T=args.temp,
        seed=args.seed,
        use_pid=not args.no_pid,
        use_variance_shaping=not args.no_variance,
        use_metropolis=args.metropolis,
        verbose=args.verbose,
        quiet=args.quiet or args.json
    )
    
    cbf.run(steps=args.steps)
    if args.json:
        print(json.dumps(cbf.get_stats(), allow_nan=False))


if __name__ == '__main__':
    main()

