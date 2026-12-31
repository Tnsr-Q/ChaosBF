# Python v3 mutation decisions

Each `mutate_one()` call proposes one candidate. The `?` instruction makes
a call only when its trigger fires. A successful `*` copies the original
genome to the bank when free energy exceeds the resource threshold, then
calls the same proposal code for each burst edit. Rejected edits leave the
bank copy and active program intact.

## Proposal and gate

The VM samples distinct editable positions uniformly without replacement.
It preserves `[]{}` and ignores unknown characters. Each selected instruction
changes to a different nonstructural opcode chosen uniformly. The edit count
is `max(1, round(eligible_count * mutation_radius))`, using Python's
ties-to-even rounding. At a fixed radius every edit has an equally likely
reverse. The older `grammar_aware` and `wild_mutation_rate` arguments remain
accepted for compatibility. Neither permits edits to structural instructions.

Without eligible positions the call returns `None` and consumes no decision.
Otherwise it returns `True` on commit or `False` on rejection. The optional
`--metropolis` gate compares the candidate's static estimated cost with
the original's, summing absolute instruction costs under the selected
policy. It accepts equal or lower costs. For a positive cost increase Δ,
it accepts when a uniform draw in [0, 1) is below `exp(-Δ/T)` at positive
temperature, and rejects at zero or below. This heuristic ignores runtime
loop counts and tape-dependent costs. Editing alone spends no VM energy.

## Measurement and adaptation

`metropolis_accepts` and `metropolis_rejects` count complete proposals.
`metropolis_acceptance_rate` is their cumulative acceptance fraction, or
`null` before the first decision. `last_mutation_size` records the proposed
edit count even on rejection. `mutations` counts committed proposals.

With the gate off, all eligible proposals commit and the radius stays
fixed. When gating and `adaptive_mutation` are both enabled, the VM tunes
once per disjoint window of 100 decisions. It multiplies the radius by
0.9 below 23 accepts, by 1.1 above 30 accepts, and holds otherwise.
The radius stays within [0.01, 0.5]. `mutation_radius_updates` counts
completed windows including holds.

## Seed 42 fixture

Run these commands from the repository root. The sweep prints the full
per-window JSON for each temperature.

```sh
git rev-parse HEAD
python chaosbf/tests/test_mutation_policy.py -v
python chaosbf/tests/mutation_sweep.py
```

Each row starts a fresh VM with cost policy 2, 48 plus signs, seed 42,
initial radius 0.1 and the gate enabled. Temperature stays fixed because
the sweep calls the mutation method directly without executing instructions.

| T | Accepted / 1,000 | Rejected | Rate | Updates | Edits per proposal in successive 100-decision windows |
|---:|---:|---:|---:|---:|---|
| 0.1 | 97 | 903 | 0.097 | 10 | 5 5 5 4 4 3 3 3 3 2 |
| 0.5 | 133 | 867 | 0.133 | 10 | 5 5 5 4 4 3 3 3 3 2 |
| 1 | 246 | 754 | 0.246 | 10 | 5 5 5 4 4 4 4 3 3 3 |
| 2 | 324 | 676 | 0.324 | 10 | 5 5 5 6 6 6 6 6 7 7 |

The tuning band controls the next radius change. Rounding can keep the
edit size constant across several updates, and observed rates can remain
outside the band.
