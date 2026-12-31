#![allow(dead_code)]

use crate::rng::Rng;
use crate::ops::{Op, op_from_byte, delta_e, proposal_cost, MUTATION_OPS};
use crate::thermo::{local_entropy, WriteLedger};
use std::collections::VecDeque;

const MAX_MEM: usize = 65536;
const MAX_CODE: usize = 4096;
const MAX_STACK: usize = 256;
const MAX_BANK: usize = 100;
const MAX_ELITE: usize = 50;
const MAX_BRANCH_HIST: usize = 200;
const MAX_OUTPUT: usize = 16384;

/// ChaosBF v4.0 simulation state with all advanced features
pub struct SimState {
    // Memory
    pub mem: [u8; MAX_MEM],
    pub mem_size: usize,
    pub ptr: usize,

    // Program
    pub code: [u8; MAX_CODE],
    pub code_len: usize,
    pub ip: usize,

    // Loop stack
    stack: [usize; MAX_STACK],
    stack_ptr: usize,

    // Thermodynamics
    pub e: f32,            // Energy
    pub t: f32,            // Temperature
    pub s: f32,            // Entropy accumulator
    pub f: f32,            // Free energy (E - T*S)

    // Evolution
    genome_bank: [[u8; MAX_CODE]; MAX_BANK],
    genome_lens: [usize; MAX_BANK],
    pub bank_size: usize,

    elite: [[u8; MAX_CODE]; MAX_ELITE],
    elite_lens: [usize; MAX_ELITE],
    elite_size: usize,

    // Criticality tracking
    pub lambda_hat: f32,
    branch_hist: [u32; MAX_BRANCH_HIST],
    pub branch_trials: u64,
    pub branch_count: usize,
    last_pid_trial: u64,
    lambda_history: VecDeque<f32>,
    pub lambda_volatility: f32,

    pub steps: u32,

    // Settings
    pub tau: f32,              // Temperature adjustment
    pub theta_rep: f32,        // Replication threshold
    pub write_ledger: WriteLedger,

    // Initial energy (for relative elite scoring)
    pub e_initial: f32,

    // Local entropy cache
    pub slocal: f32,

    // PID controller state
    pub use_pid: bool,
    pub pid_kp: f32,
    pub pid_ki: f32,
    pub pid_kd: f32,
    pid_interval: u32,
    t_min: f32,
    t_max: f32,
    pid_integral: f64,
    pid_prev_error: f64,
    pid_updates: u32,

    // Variance shaping (dual-loop control)
    pub use_variance_shaping: bool,
    pub variance_gamma: f32,
    var_target: f32,
    var_alpha: f32,
    var_ema: f64,

    // Metropolis acceptance
    pub use_metropolis: bool,
    pub metropolis_accepts: u32,
    pub metropolis_rejects: u32,
    pub mutation_radius: f64,
    pub mutation_radius_updates: u32,
    pub last_mutation_size: usize,
    window_decisions: u32,
    window_accepts: u32,

    // Learning parameters
    learning_cap: f32,
    learning_rate_limit: f32,
    learning_energy_gained: f32,
    learning_window_start: u32,

    // Mutation parameters
    grammar_aware: bool,
    wild_mutation_rate: f32,
    adaptive_mutation: bool,

    // Leak parameters
    leak_max: f32,

    // Temporal derivatives (EMA)
    prev_s: f32,
    prev_k: f32,
    pub ds_dt_ema: f32,
    pub dk_dt_ema: f32,
    entropy_slope_alpha: f32,

    // Stats
    pub mutations: u32,
    mutations_wild: u32,
    pub replications: u32,
    pub crossovers: u32,
    pub learns: u32,

    // Output buffer
    pub output_buffer: [u8; MAX_OUTPUT],
    pub output_len: usize,

    // Complexity tracking
    pub complexity_estimate: f32,
    pub info_per_energy: f32,

    // RNG
    pub rng: Rng,
    pub seed: u64,
}

impl SimState {
    pub fn new(seed: u64, width: usize, height: usize, code: Vec<u8>) -> Self {
        let rng = Rng::from_seed(seed);
        let cells = width.saturating_mul(height);
        let code_len = code.len().min(MAX_CODE);

        let mut state = Self {
            mem: [0; MAX_MEM],
            mem_size: cells.clamp(1, MAX_MEM),
            ptr: 0,
            code: [0; MAX_CODE],
            code_len,
            ip: 0,
            stack: [0; MAX_STACK],
            stack_ptr: 0,
            e: 200.0,
            t: 0.6,
            s: 0.0,
            f: 200.0,
            genome_bank: [[0; MAX_CODE]; MAX_BANK],
            genome_lens: [0; MAX_BANK],
            bank_size: 0,
            elite: [[0; MAX_CODE]; MAX_ELITE],
            elite_lens: [0; MAX_ELITE],
            elite_size: 0,
            lambda_hat: 1.0,
            branch_hist: [0; MAX_BRANCH_HIST],
            branch_trials: 0,
            branch_count: 0,
            last_pid_trial: 0,
            lambda_history: VecDeque::with_capacity(200),
            lambda_volatility: 0.0,
            steps: 0,
            tau: 0.1,
            theta_rep: 6.0,
            write_ledger: WriteLedger::default(),
            e_initial: 200.0,
            slocal: 0.0,
            use_pid: true,
            pid_kp: 0.1,
            pid_ki: 0.01,
            pid_kd: 0.05,
            pid_interval: 50,
            t_min: 0.01,
            t_max: 2.0,
            pid_integral: 0.0,
            pid_prev_error: 0.0,
            pid_updates: 0,
            use_variance_shaping: true,
            variance_gamma: 0.02,
            var_target: 0.05,
            var_alpha: 0.01,
            var_ema: 0.0,
            use_metropolis: false,
            metropolis_accepts: 0,
            metropolis_rejects: 0,
            mutation_radius: 0.1,
            mutation_radius_updates: 0,
            last_mutation_size: 0,
            window_decisions: 0,
            window_accepts: 0,
            learning_cap: 0.5,
            learning_rate_limit: 0.05,
            learning_energy_gained: 0.0,
            learning_window_start: 0,
            grammar_aware: true,
            wild_mutation_rate: 0.1,
            adaptive_mutation: true,
            leak_max: 10.0,
            prev_s: 0.0,
            prev_k: 0.0,
            ds_dt_ema: 0.0,
            dk_dt_ema: 0.0,
            entropy_slope_alpha: 0.2,
            mutations: 0,
            mutations_wild: 0,
            replications: 0,
            crossovers: 0,
            learns: 0,
            output_buffer: [0; MAX_OUTPUT],
            output_len: 0,
            complexity_estimate: 0.0,
            info_per_energy: 0.0,
            rng,
            seed,
        };

        // Copy code
        state.code[..code_len].copy_from_slice(&code[..code_len]);

        state
    }

    #[inline]
    pub fn branching_factor(&self) -> f32 {
        if self.branch_count == 0 {
            return 1.0;
        }
        let sum: u32 = self.branch_hist[..self.branch_count].iter().sum();
        sum as f32 / self.branch_count as f32
    }

    #[inline]
    pub fn sense_entropy(&self) -> f32 {
        let w = 8;
        let a = self.ptr.saturating_sub(w);
        let b = (self.ptr + w + 1).min(self.mem_size);
        local_entropy(&self.mem[a..b])
    }

    #[inline]
    pub fn update_free_energy(&mut self) {
        self.f = self.e - self.t * self.s;
    }

    #[inline]
    fn update_lambda_volatility(&mut self) {
        if self.lambda_history.len() >= 2 {
            // Compute rolling std dev
            let mean: f32 = self.lambda_history.iter().sum::<f32>() / self.lambda_history.len() as f32;
            let variance: f32 = self.lambda_history.iter()
                .map(|x| (x - mean).powi(2))
                .sum::<f32>() / self.lambda_history.len() as f32;
            self.lambda_volatility = variance.sqrt();
        }
    }

    pub fn configure_pid(&mut self, kp: f32, ki: f32, kd: f32, enable: bool) {
        if [kp, ki, kd].iter().all(|gain| gain.is_finite()) {
            self.pid_kp = kp;
            self.pid_ki = ki;
            self.pid_kd = kd;
            self.use_pid = enable;
            self.guard_integral_gain();
        }
    }

    pub fn configure_variance(&mut self, gamma: f32, enable: bool) {
        if gamma.is_finite() {
            self.variance_gamma = gamma;
            self.use_variance_shaping = enable;
            self.guard_integral_gain();
        }
    }

    fn guard_integral_gain(&mut self) {
        if self.variance_gamma >= 0.4 && self.pid_ki < 0.0 {
            self.pid_ki = 0.0;
        }
    }

    fn pid_update(&mut self) {
        if !self.use_pid || self.last_pid_trial == self.branch_trials {
            return;
        }

        self.last_pid_trial = self.branch_trials;
        if self.lambda_history.len() == MAX_BRANCH_HIST {
            self.lambda_history.pop_front();
        }
        self.lambda_history.push_back(self.lambda_hat);
        self.update_lambda_volatility();

        // Widen gain products so any finite f32 gain remains finite.
        let error = 0.60_f64 - f64::from(self.lambda_hat);
        let mut base = f64::from(self.t) + f64::from(self.pid_kp) * error
            + f64::from(self.pid_kd) * (error - self.pid_prev_error);
        if self.use_variance_shaping {
            let alpha = f64::from(self.var_alpha);
            self.var_ema = alpha * error.powi(2) + (1.0 - alpha) * self.var_ema;
            base += f64::from(self.variance_gamma) * (f64::from(self.var_target) - self.var_ema);
        }

        let ki = f64::from(self.pid_ki);
        let min = f64::from(self.t_min);
        let max = f64::from(self.t_max);
        let candidate = (self.pid_integral + error).clamp(-10.0, 10.0);
        let proposed = base + ki * candidate;
        let increment = ki * (candidate - self.pid_integral);
        if !((proposed > max && increment > 0.0) || (proposed < min && increment < 0.0)) {
            self.pid_integral = candidate;
        }
        self.t = (base + ki * self.pid_integral).clamp(min, max) as f32;
        self.pid_prev_error = error;
        self.pid_updates += 1;
    }

    /// Update temporal derivatives
    fn update_derivatives(&mut self) {
        if self.steps > 0 {
            let ds = self.s - self.prev_s;
            let dk = self.complexity_estimate - self.prev_k;

            // EMA smoothing
            self.ds_dt_ema = self.entropy_slope_alpha * ds
                + (1.0 - self.entropy_slope_alpha) * self.ds_dt_ema;
            self.dk_dt_ema = self.entropy_slope_alpha * dk
                + (1.0 - self.entropy_slope_alpha) * self.dk_dt_ema;
        }

        self.prev_s = self.s;
        self.prev_k = self.complexity_estimate;
    }

    pub fn halt_reason(&self) -> u32 {
        if self.code_len == 0 {
            1
        } else if self.e <= 0.0 {
            2
        } else {
            0
        }
    }

    pub fn set_metropolis(&mut self, enable: bool) {
        if self.use_metropolis != enable {
            self.window_decisions = 0;
            self.window_accepts = 0;
        }
        self.use_metropolis = enable;
    }

    pub fn mutation_attempts(&self) -> u64 {
        u64::from(self.metropolis_accepts) + u64::from(self.metropolis_rejects)
    }

    pub fn acceptance_rate(&self) -> Option<f64> {
        let attempts = self.mutation_attempts();
        (attempts > 0).then(|| f64::from(self.metropolis_accepts) / attempts as f64)
    }

    fn mutate_one(&mut self) -> Option<bool> {
        let mut eligible: Vec<_> = self.code[..self.code_len].iter().enumerate()
            .filter_map(|(i, op)| MUTATION_OPS.contains(op).then_some(i))
            .collect();
        if eligible.is_empty() {
            return None;
        }

        let count = (eligible.len() as f64 * self.mutation_radius).round_ties_even() as usize;
        let count = count.max(1);
        let mut edits = Vec::with_capacity(count);
        for i in 0..count {
            let pick = self.rng.gen_range(i, eligible.len());
            eligible.swap(i, pick);
            let position = eligible[i];
            let old = MUTATION_OPS.iter().position(|&op| op == self.code[position]).unwrap();
            let replacement = self.rng.gen_range(0, MUTATION_OPS.len() - 1);
            let replacement = replacement + usize::from(replacement >= old);
            edits.push((position, MUTATION_OPS[replacement]));
        }
        Some(self.decide_mutation(&edits, Rng::gen_f64))
    }

    fn decide_mutation(&mut self, edits: &[(usize, u8)], draw: impl FnOnce(&mut Rng) -> f64) -> bool {
        // Structural positions are unchanged, so their depth costs cancel.
        let delta: i32 = edits.iter().map(|&(i, op)| {
            proposal_cost(op) - proposal_cost(self.code[i])
        }).sum();
        let accepted = !self.use_metropolis || delta <= 0 ||
            (self.t > 0.0 && draw(&mut self.rng) < (-f64::from(delta) / f64::from(self.t)).exp());

        self.last_mutation_size = edits.len();
        if accepted {
            for &(i, op) in edits {
                self.code[i] = op;
            }
            self.metropolis_accepts += 1;
            self.mutations += 1;
        } else {
            self.metropolis_rejects += 1;
        }

        if self.use_metropolis && self.adaptive_mutation {
            self.window_decisions += 1;
            self.window_accepts += u32::from(accepted);
            if self.window_decisions == 100 {
                if self.window_accepts < 23 {
                    self.mutation_radius *= 0.9;
                } else if self.window_accepts > 30 {
                    self.mutation_radius *= 1.1;
                }
                self.mutation_radius = self.mutation_radius.clamp(0.01, 0.5);
                self.mutation_radius_updates += 1;
                self.window_decisions = 0;
                self.window_accepts = 0;
            }
        }
        accepted
    }

    /// Execute a single step
    pub fn step(&mut self) {
        if self.halt_reason() != 0 {
            return;
        }

        self.ip = self.ip % self.code_len;
        let op_byte = self.code[self.ip];
        let op = op_from_byte(op_byte);

        // Sense entropy for ':' operator
        if op == Op::Colon {
            self.slocal = self.sense_entropy();
        }

        // Energy cost
        let de = delta_e(op, self.stack_ptr, self.slocal);
        self.e += de;

        // Execute operator
        self.execute_op(op);

        self.ip += 1;
        self.steps += 1;

        if self.steps % self.pid_interval == 0 {
            self.pid_update();
        }
        self.update_free_energy();

        // Update derivatives
        if self.steps % 100 == 0 {
            self.update_derivatives();
        }
    }

    /// Choose one policy for the entire run. ID 0 is the original WASM behavior.
    pub fn set_cost_policy(&mut self, policy: f64) -> bool {
        if self.steps != 0 || (policy != 0.0 && policy != 3.0) {
            return false;
        }
        self.write_ledger.window_entropy = policy == 3.0;
        true
    }

    fn write_cell(&mut self, value: u8) {
        self.e += self.write_ledger.write(&mut self.mem[..self.mem_size], self.ptr, value, self.t);
    }

    fn execute_op(&mut self, op: Op) {
        let mem_size = self.mem_size;

        match op {
            Op::Gt => self.ptr = (self.ptr + 1) % mem_size,
            Op::Lt => self.ptr = (self.ptr + mem_size - 1) % mem_size,
            Op::Plus => self.write_cell(self.mem[self.ptr].wrapping_add(1)),
            Op::Minus => self.write_cell(self.mem[self.ptr].wrapping_sub(1)),
            Op::Dot => {
                if self.output_len < MAX_OUTPUT {
                    self.output_buffer[self.output_len] = self.mem[self.ptr];
                    self.output_len += 1;
                }
            },
            Op::Comma => self.write_cell(0),

            Op::LBr => {
                if self.mem[self.ptr] == 0 {
                    let mut bal = 1usize;
                    while bal > 0 && self.ip + 1 < self.code_len {
                        self.ip += 1;
                        match self.code[self.ip] {
                            b'[' => bal += 1,
                            b']' => bal -= 1,
                            _ => {}
                        }
                    }
                } else if self.stack_ptr < MAX_STACK {
                    self.stack[self.stack_ptr] = self.ip;
                    self.stack_ptr += 1;
                }
            }

            Op::RBr => {
                if self.mem[self.ptr] != 0 && self.stack_ptr > 0 {
                    self.ip = self.stack[self.stack_ptr - 1];
                } else if self.stack_ptr > 0 {
                    self.stack_ptr -= 1;
                }
            }

            Op::Caret => self.t = (self.t + self.tau).min(2.0),
            Op::Vee => self.t = (self.t - self.tau).max(0.01),
            Op::Colon => {},
            Op::Semi => self.s += self.slocal,

            Op::Q => self.mutate_op(),
            Op::Star => self.replicate_op(),
            Op::At => self.crossover_op(),
            Op::Eq => self.learn_op(),
            Op::Bang => self.elite_save_op(),
            Op::Tilde => self.elite_load_op(),

            Op::LCurly => self.branch_op(),
            Op::RCurly => {},

            Op::Hash => self.complexity_op(),
            Op::Percent => self.info_per_energy_op(),

            Op::Unknown => {}
        }
    }

    fn mutate_op(&mut self) {
        let p_mut = (0.2 + 0.6 * self.t).min(0.95);
        if self.rng.gen_f32() < p_mut {
            self.mutate_one();
        }
    }

    fn replicate_op(&mut self) {
        if self.e - self.t * self.s > self.theta_rep && self.bank_size < MAX_BANK {
            self.genome_bank[self.bank_size][..self.code_len].copy_from_slice(&self.code[..self.code_len]);
            self.genome_lens[self.bank_size] = self.code_len;
            self.bank_size += 1;

            let burst = (self.t * 3.0).clamp(1.0, 6.0) as usize;
            for _ in 0..burst {
                self.mutate_one();
            }
            self.replications += 1;
        }
    }

    fn crossover_op(&mut self) {
        if self.bank_size > 0 && self.code_len > 2 {
            let idx = self.rng.gen_range(0, self.bank_size);
            let mate_len = self.genome_lens[idx];
            let k = self.code_len.min(mate_len);

            if k > 2 {
                let cut = self.rng.gen_range(1, k);
                self.code[cut..k].copy_from_slice(&self.genome_bank[idx][cut..k]);
            }

            self.crossovers += 1;
        }
    }

    fn learn_op(&mut self) {
        let mut opt = [0u8; MAX_CODE];
        let mut opt_len = 0;
        let mut i = 0;

        while i < self.code_len {
            if i + 1 < self.code_len {
                let pair = (self.code[i], self.code[i + 1]);
                match pair {
                    (b'+', b'-') | (b'-', b'+') | (b'>', b'<') | (b'<', b'>') => {
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
            }
            if opt_len < MAX_CODE {
                opt[opt_len] = self.code[i];
                opt_len += 1;
            }
            i += 1;
        }

        let saved = self.code_len.saturating_sub(opt_len);
        if saved > 0 {
            self.code[..opt_len].copy_from_slice(&opt[..opt_len]);
            self.code_len = opt_len;
            self.e += (saved as f32) * 0.5;
            self.learns += 1;
        }
    }

    fn elite_save_op(&mut self) {
        // Old gate: `e > 50.0 && s > 1.0` — energy drains monotonically via
        // operation costs, so this became unsatisfiable within ~100 steps for
        // most genomes (E starts at 200, costs ~2/step).  The fix uses a
        // relative energy condition (retain at least 5% of initial E) so the
        // gate stays reachable throughout the run, plus a lower entropy bar
        // (s > 0.1) since even modest computation produces *some* entropy.
        let e_floor = self.e_initial * 0.05;
        if self.e > e_floor && self.s > 0.1 && self.elite_size < MAX_ELITE {
            self.elite[self.elite_size][..self.code_len].copy_from_slice(&self.code[..self.code_len]);
            self.elite_lens[self.elite_size] = self.code_len;
            self.elite_size += 1;
        }
    }

    fn elite_load_op(&mut self) {
        if self.e - self.t * self.s < 0.0 && self.elite_size > 0 {
            let idx = self.rng.gen_range(0, self.elite_size);
            let elite_len = self.elite_lens[idx];
            self.code[..elite_len].copy_from_slice(&self.elite[idx][..elite_len]);
            self.code_len = elite_len;
            self.t *= 0.8;
            self.ip = 0;
            self.stack_ptr = 0;
        }
    }

    fn branch_op(&mut self) {
        let p_branch = (0.3 + 0.4 * self.t).min(0.9);
        let hit = self.rng.gen_f32() < p_branch;
        if hit {
            self.write_cell(self.mem[self.ptr] ^ 1);
        }
        self.record_branch(hit);
    }

    fn record_branch(&mut self, hit: bool) {
        let index = (self.branch_trials % MAX_BRANCH_HIST as u64) as usize;
        self.branch_hist[index] = u32::from(hit);
        self.branch_trials += 1;
        self.branch_count = (self.branch_count + 1).min(MAX_BRANCH_HIST);
        self.lambda_hat = self.branching_factor();
    }

    fn complexity_op(&mut self) {
        // Approximate Kolmogorov complexity via output length
        if self.output_len > 0 {
            self.complexity_estimate = self.output_len as f32;
        }
    }

    fn info_per_energy_op(&mut self) {
        if self.e > 0.0 {
            self.info_per_energy = self.complexity_estimate / self.e;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() <= 1e-5, "{actual} vs {expected}");
    }

    #[test]
    fn matches_python_window_fixture_and_legacy_wasm_energies() {
        let mut sim = SimState::new(0, 2, 1, b"+,".to_vec());
        sim.t = 1.0;
        assert!(sim.set_cost_policy(3.0));
        for invalid in [2.0, -1.0, 3.1, f64::INFINITY, f64::NAN] {
            assert!(!sim.set_cost_policy(invalid));
        }
        let fixture = include_str!("../../chaosbf/tests/fixtures/window_entropy.csv");
        for row in fixture.lines().filter(|row| row.starts_with("3,")) {
            // The comma instruction is a quoted CSV field.
            let fields = row.replace("\",\"", "comma");
            let fields: Vec<_> = fields.split(',').collect();
            let expected = |i: usize| fields[i].parse::<f64>().unwrap();
            let start = sim.e;
            sim.step();
            let ledger = sim.write_ledger;
            assert_eq!(ledger.writes, expected(1) as u64);
            close(ledger.after_bits - ledger.before_bits, expected(4));
            close(ledger.adjustment, expected(5));
            close(f64::from(sim.e - start) - ledger.adjustment, expected(3));
            close(f64::from(sim.e), expected(8));
            assert!(!sim.set_cost_policy(0.0));
        }
        assert_eq!(sim.steps, 2);
        assert_eq!((sim.write_ledger.credit, sim.write_ledger.debit), (0.5, 1.0));

        let mut legacy = SimState::new(0, 2, 1, b"+,".to_vec());
        legacy.t = 1.0;
        for energy in [198.0, 197.0] {
            legacy.step();
            assert_eq!(legacy.e, energy);
            assert_eq!(legacy.write_ledger.adjustment, 0.0);
        }
    }

    #[test]
    fn clips_window_in_bits_and_preserves_sensor_in_nats() {
        for (address, n) in [(0, 9.0), (9, 17.0), (19, 9.0)] {
            let mut sim = SimState::new(0, 20, 1, b"-:.".to_vec());
            assert!(sim.set_cost_policy(3.0));
            sim.ptr = address;
            sim.t = 0.25;
            sim.step();
            assert_eq!(sim.mem[address], 255);
            let p: f64 = 1.0 / n;
            let bits = -p * p.log2() - (1.0 - p) * (1.0 - p).log2();
            let ledger = sim.write_ledger;
            close(ledger.before_bits, 0.0);
            close(ledger.after_bits, bits);
            close(ledger.adjustment, 0.25 * bits);
            sim.step();
            close(f64::from(sim.slocal), bits * std::f64::consts::LN_2);
            sim.step();
            assert_eq!(sim.write_ledger, ledger);
        }
    }

    #[test]
    fn counts_noops_and_successful_xor_only() {
        for (seed, hit) in [(0, true), (3, false)] {
            let mut sim = SimState::new(seed, 2, 1, b",{".to_vec());
            assert!(sim.set_cost_policy(3.0));
            sim.t = 1.0;
            sim.step();
            assert_eq!(sim.write_ledger.writes, 1);
            assert_eq!(sim.write_ledger.adjustment, 0.0);
            sim.step();
            assert_eq!(sim.mem[0], u8::from(hit));
            assert_eq!(sim.write_ledger.writes, 1 + u64::from(hit));
            assert_eq!(sim.write_ledger.credit, if hit { 0.5 } else { 0.0 });
        }
    }

    #[test]
    fn rolls_branch_observations_and_skips_stale_controller_updates() {
        let mut sim = SimState::new(0, 1, 1, vec![b'+']);
        assert_eq!(sim.branch_count, 0);
        sim.pid_update();
        assert_eq!(sim.pid_updates, 0);

        for _ in 0..200 {
            sim.record_branch(false);
        }
        assert_eq!(sim.branching_factor(), 0.0);
        sim.configure_variance(0.0, false);
        sim.configure_pid(10.0, 1.0, 0.0, true);
        sim.pid_update();
        assert_eq!(sim.t, sim.t_max);
        assert_eq!(sim.pid_integral, 0.0);
        sim.pid_update();
        assert_eq!(sim.pid_updates, 1);

        for _ in 0..200 {
            sim.record_branch(true);
        }
        assert_eq!(sim.branch_count, 200);
        assert_eq!(sim.lambda_hat, 1.0);
        sim.configure_pid(1.0, -0.1, 0.0, true);
        assert_eq!(sim.pid_ki, -0.1);
        sim.configure_variance(0.4, true);
        assert_eq!(sim.pid_ki, 0.0);
        sim.configure_pid(1.0, -0.1, 0.0, true);
        assert_eq!(sim.pid_ki, 0.0);
        sim.configure_pid(f32::NAN, 9.0, 0.0, false);
        assert!(sim.use_pid);
        assert_eq!(sim.pid_kp, 1.0);

        sim.steps = 49;
        sim.s = 2.0;
        sim.step();
        assert!(sim.t < sim.t_max && sim.t > sim.t_min);
        assert_eq!(sim.f, sim.e - sim.t * sim.s);
        assert_eq!(sim.pid_updates, 2);
    }

    #[test]
    fn forced_proposals_match_shared_python_fixture() {
        for row in include_str!("../tests/mutation_decisions.csv").lines().skip(1) {
            let fields: Vec<_> = row.split(',').collect();
            let mut sim = SimState::new(42, 1, 1, b"[::::]".to_vec());
            sim.set_metropolis(fields[0] == "1");
            sim.t = fields[1].parse().unwrap();
            let draw = fields[2].parse().unwrap();
            let expected = fields[3] == "1";
            assert_eq!(sim.decide_mutation(&[(1, b'>'), (2, b'>')], |_| draw), expected);
            assert_eq!(&sim.code[..6], if expected { b"[>>::]" } else { b"[::::]" });
            assert_eq!(sim.metropolis_accepts, u32::from(expected));
            assert_eq!(sim.metropolis_rejects, u32::from(!expected));
            assert_eq!(sim.last_mutation_size, 2);
            assert_eq!(sim.e, 200.0);
            assert_eq!(sim.s, 0.0);
            assert_eq!(sim.mem[0], 0);
        }
    }

    #[test]
    fn adapts_only_after_complete_gated_windows() {
        let mut sim = SimState::new(0, 1, 1, b":".to_vec());
        sim.set_metropolis(true);
        sim.t = 1.0;
        for (window, (accepts, radius)) in [
            (22, 0.09), (23, 0.09), (30, 0.09), (31, 0.099), (0, 0.0891),
        ].into_iter().enumerate() {
            for i in 0..100 {
                sim.code[0] = b':';
                assert_eq!(sim.mutation_radius_updates, window as u32);
                let draw = if i < accepts { 0.0 } else { 0.9 };
                assert_eq!(sim.decide_mutation(&[(0, b'>')], |_| draw), i < accepts);
            }
            assert_eq!(sim.mutation_radius_updates, window as u32 + 1);
            assert!((sim.mutation_radius - radius).abs() < 1e-12);
        }
        assert_eq!(sim.mutation_attempts(), 500);
        assert_eq!(sim.acceptance_rate(), Some(106.0 / 500.0));
    }

    #[test]
    fn preserves_structural_and_unknown_bytes_and_replays_seed_zero() {
        let program = b"[{x:::::::::::::::::::::::::}]";
        let mut sim = SimState::new(0, 1, 1, program.to_vec());
        let mut replay = SimState::new(0, 1, 1, program.to_vec());
        // 25 editable cells at radius 0.1 round to two, ties to even.
        for _ in 0..20 {
            let before = sim.code;
            assert_eq!(sim.mutate_one(), Some(true));
            replay.mutate_one();
            assert_eq!(sim.code, replay.code);
            assert_eq!(&sim.code[..3], b"[{x");
            assert_eq!(&sim.code[sim.code_len - 2..sim.code_len], b"}]");
            assert_eq!(before.iter().zip(sim.code.iter()).filter(|(a, b)| a != b).count(), 2);
        }

        let mut empty = SimState::new(0, 1, 1, b"[{x}]".to_vec());
        assert_eq!(empty.mutate_one(), None);
        assert_eq!(empty.acceptance_rate(), None);
    }

    #[test]
    fn replication_banks_the_original_and_gates_each_burst_edit() {
        let mut sim = SimState::new(42, 1, 1, b"*".to_vec());
        sim.t = 0.0;
        sim.set_metropolis(true);
        sim.step();
        assert_eq!(sim.replications, 1);
        assert_eq!(sim.genome_bank[0][0], b'*');
        assert_ne!(sim.code[0], b'*');
        assert_eq!(sim.acceptance_rate(), Some(1.0));

        sim.code[0] = b'*';
        sim.e = sim.theta_rep + 10.0;
        sim.step();
        assert_eq!(sim.replications, 1);
        assert_eq!(sim.mutation_attempts(), 1);
    }
}
