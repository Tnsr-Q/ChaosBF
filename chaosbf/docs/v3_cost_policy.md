# Python v3 simulated energy

The interpreter defaults to policy 2. Pass `cost_policy=1` to `ChaosBFv3` or
`--cost-policy 1` on the CLI to reproduce the old **base rewards**. This
switch does not restore historical controller, learning or RNG behavior.
Stats and the JSONL manifest from `ReproSpine.start_run` record the numeric
`cost_policy`. A missing version on an older manifest means policy 1.

Both `step()` and `run()` stop before a new instruction if code is empty or
energy is nonpositive. The final instruction completes, so the balance can
end below zero. A legacy run can still gain energy and needs a step limit.

## Reproduce the accounting

From the repository root with the Python dependencies installed, run

```sh
python chaosbf/tests/test_cost_policy.py -v
python chaosbf/src/chaosbf_v3.py '-' --seed 42 --energy 200 --steps 1000 --json
python chaosbf/src/chaosbf_v3.py '-' --seed 42 --energy 200 --steps 1000 --cost-policy 1 --json
```

The repeated-instruction fixtures start with 200 units, a zeroed tape, an
empty elite bank and seed 42. Each requests 1,000 instructions.

| Program | Policy | Ticks executed | Base change per tick | Additional charges | Final energy |
| --- | --- | ---: | ---: | --- | ---: |
| `-` | 2 | 100 | −2 | None | 0 |
| `~` | 2 | 200 | −1 | None | 0 |
| `-` | 1 | 1,000 | +1 | −0.5 when the byte returns to zero on ticks 256, 512 and 768 | 1,198.5 |
| `~` | 1 | 1,000 | +5 | None | 5,200 |

The fixed charge for writing a nonzero cell to zero applies in both versions.
For `+:;` on two zeroed cells with the controllers off, `+` costs 2 and
`:` caches one bit of Shannon entropy at zero cost. At T = 0.5, `;` adds one
to S, leaves energy at 198 and reduces F by 0.5. The sensor consumes no
random draws. Window entropy change costing remains separate Phase 2 work.

## Learning ledger

Only `=` optimizations earn learning credits. The VM removes adjacent
cancelling pairs and computes the reduction in static cost (sum of absolute
instruction costs including depth), less a temperature-scaled complexity
penalty. The default credit is half the positive result, capped by the
remaining allowance. A code reduction can still occur without credit.

The first 1,000 ticks share an allowance of 5% of initial energy. The rate
can be reduced with `learning_rate_limit`. At each 1,000-tick boundary the VM
sets `learning_window_start` to the completed tick count, computes the new
`learning_budget` from nonnegative remaining energy and clears
`learning_energy_gained` for the next window. `learning_credit_total` is
cumulative and excludes unrelated gains, including legacy rewards.

The boundary fixture spends 2 on `+` before a large optimization credits
10 of the initial 200. A second optimization earns zero in the same window.
The remaining `=` instructions cost zero. After tick 1,000 the new allowance
is 5% of 208, so the next large optimization credits 10.4, bringing the
balance to 218.4 and cumulative credits to 20.4.

## Experimental window entropy policy 3

Policy 3 retains policy 2 opcode, depth and learning terms. Each increment,
decrement, reset, and successful branch XOR uses the same clipped inclusive
radius-8 window before and after the write. The dimensionless adjustment is
`min(T * (H_after - H_before), 0.5)`, using clean Shannon entropy in bits.
The noisy sensor and entropy accumulator remain separate. The write-energy
credit and debit totals appear in VM stats, and `observe_write` accepts an
optional per-write callback with the address, bytes, entropy delta and energy
adjustment. These values are a model policy and do not measure physical heat.

Choose `--cost-policy 3` for either grid runner or the VM. Archive contracts
record the chosen policy. Policies 1 and 2 retain their historical write costs.
With two initially zero cells, T=1 and `+,`, policy 3 produces energies
198.5 and 196.5, while policy 2 produces 198 and 196.5.
