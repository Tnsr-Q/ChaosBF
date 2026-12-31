use crate::state::SimState;

/// Calculate local Shannon entropy over a byte window
pub fn local_entropy(bytes: &[u8]) -> f32 {
    if bytes.is_empty() {
        return 0.0;
    }

    // Build histogram
    let mut hist = [0u16; 256];
    for &b in bytes {
        hist[b as usize] = hist[b as usize].saturating_add(1);
    }

    let n = bytes.len() as f32;
    let mut h = 0.0;

    for &count in hist.iter() {
        if count == 0 { continue; }
        let p = (count as f32) / n;
        h -= p * p.ln(); // nats (natural log)
    }

    h
}

/// Landauer window-based entropy cost update
pub fn landauer_update(
    state: &mut SimState,
    old_win: &[u8],
    new_win: &[u8],
    credit_factor: f32
) {
    let h0 = local_entropy(old_win);
    let h1 = local_entropy(new_win);
    let dh = h1 - h0;

    if dh < 0.0 {
        // Erasure cost → energy penalty proportional to |ΔH|
        state.e += dh * state.t;
    } else {
        // Partial credit for entropy increase
        state.e += credit_factor * dh * state.t;
    }
}

/// Controlled write accounting is separate from the legacy sensor in nats.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WriteLedger {
    pub window_entropy: bool,
    pub writes: u64,
    pub credit: f64,
    pub debit: f64,
    pub before_bits: f64,
    pub after_bits: f64,
    pub adjustment: f64,
}

impl WriteLedger {
    pub fn write(&mut self, tape: &mut [u8], ptr: usize, value: u8, temperature: f32) -> f32 {
        self.writes += 1;
        if !self.window_entropy {
            tape[ptr] = value;
            return 0.0;
        }

        let start = ptr.saturating_sub(8);
        let end = (ptr + 9).min(tape.len());
        let window = &mut tape[start..end];
        self.before_bits = window_bits(window);
        window[ptr - start] = value;
        self.after_bits = window_bits(window);
        self.adjustment = (f64::from(temperature) * (self.after_bits - self.before_bits)).min(0.5);
        self.credit += self.adjustment.max(0.0);
        self.debit += (-self.adjustment).max(0.0);
        self.adjustment as f32
    }
}

fn window_bits(window: &[u8]) -> f64 {
    // At most 17 cells. A count always fits in one byte.
    let mut counts = [0u8; 256];
    for &byte in window {
        counts[byte as usize] += 1;
    }
    let mut bits = 0.0;
    for count in counts {
        if count != 0 {
            let p = f64::from(count) / window.len() as f64;
            bits -= p * p.log2();
        }
    }
    bits
}
