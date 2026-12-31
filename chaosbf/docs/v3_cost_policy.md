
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
