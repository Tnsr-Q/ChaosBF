/// Version 1 was the unversioned, biased generator. Its seeds are incompatible.
pub const RNG_STREAM_VERSION: u32 = 2;

/// PCG-XSH-RR 64/32, following pcg32_srandom_r and pcg32_random_r from
/// <https://github.com/imneme/pcg-c-basic>. Use the reference demo's sequence
/// selector (54) for every seed. The caller supplies the full 64-bit initstate.
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn from_seed(seed: u64) -> Self {
        let mut rng = Self { state: 0 };
        rng.next_u32();
        rng.state = rng.state.wrapping_add(seed);
        rng.next_u32();
        rng
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6364136223846793005)
            .wrapping_add((54 << 1) | 1);
        // Truncation before rotation is part of XSH-RR.
        let word = (((old >> 18) ^ old) >> 27) as u32;
        word.rotate_right((old >> 59) as u32)
    }

    /// Concatenate two consecutive outputs, high word first.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        (u64::from(self.next_u32()) << 32) | u64::from(self.next_u32())
    }

    /// Generate f32 in [0, 1)
    #[inline]
    pub fn gen_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16777216.0
    }

    /// Generate f64 in [0, 1)
    #[inline]
    pub fn gen_f64(&mut self) -> f64 {
        let upper = (self.next_u64() >> 11) as f64;
        upper / 9007199254740992.0
    }

    /// Generate usize in range [min, max)
    #[inline]
    pub fn gen_range(&mut self, min: usize, max: usize) -> usize {
        if max <= min {
            return min;
        }
        // Use the same 32-bit stream on native and WASM for common bounds.
        // Reject the short prefix so the accepted interval is a multiple of range.
        let range = max - min;
        if let Ok(bound) = u32::try_from(range) {
            let threshold = bound.wrapping_neg() % bound;
            loop {
                let r = self.next_u32();
                if r >= threshold {
                    return min + (r % bound) as usize;
                }
            }
        }

        let threshold = range.wrapping_neg() % range;
        loop {
            let r = self.next_u64() as usize;
            if r >= threshold {
                return min + r % range;
            }
        }
    }

    /// Generate bool with given probability
    #[inline]
    pub fn gen_bool(&mut self, p: f32) -> bool {
        self.gen_f32() < p
    }

    /// Fill slice with random bytes
    pub fn fill_bytes(&mut self, dest: &mut [u8]) {
        let mut left = dest.len();
        let mut i = 0;

        while left >= 8 {
            let val = self.next_u64();
            dest[i..i + 8].copy_from_slice(&val.to_le_bytes());
            left -= 8;
            i += 8;
        }

        if left > 0 {
            let val = self.next_u64();
            dest[i..].copy_from_slice(&val.to_le_bytes()[..left]);
        }
    }

    /// Shuffle a slice
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let len = slice.len();
        for i in (1..len).rev() {
            let j = self.gen_range(0, i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Generated with pcg-c-basic bc39cd76, pcg32_srandom(seed, 54).
    #[test]
    fn reference_words() {
        for (seed, words) in [
            (
                0,
                [
                    0x47c28b93, 0xb98f6a27, 0x7d3dcb1e, 0xf0761116, 0x9cc33f5b, 0xbe0e744d,
                ],
            ),
            (
                42,
                [
                    0xa15c02b7, 0x7b47f409, 0xba1d3330, 0x83d2f293, 0xbfa4784b, 0xcbed606e,
                ],
            ),
            (
                u64::MAX,
                [
                    0x11526277, 0xe6d82672, 0xaf1798ba, 0xd0751021, 0xa734cdb8, 0xad4f9760,
                ],
            ),
        ] {
            let mut rng = Rng::from_seed(seed);
            for word in words {
                assert_eq!(rng.next_u32(), word);
            }
            let mut wide = Rng::from_seed(seed);
            for pair in words.chunks_exact(2) {
                let value = wide.next_u64();
                assert_eq!((value >> 32) as u32, pair[0]);
                assert_eq!(value as u32, pair[1]);
            }
        }
    }

    #[test]
    fn repeatable_and_all_bits_active() {
        let mut a = Rng::from_seed(42);
        let mut b = Rng::from_seed(42);
        let mut ones = 0;
        let mut zeros = 0;
        for _ in 0..256 {
            let value = a.next_u64();
            assert_eq!(value, b.next_u64());
            ones |= value;
            zeros |= !value;
        }
        assert_eq!(ones & zeros, u64::MAX);
    }

    #[test]
    fn bounded_sampling() {
        // pcg32_boundedrand(2^31 + 1) rejects almost half the draws.
        let mut rng = Rng::from_seed(0);
        for expected in [
            965700134, 1886785813, 482557786, 1041134668, 1374017043, 1454863441,
        ] {
            assert_eq!(rng.gen_range(0, (1 << 31) + 1), expected);
        }
        let mut counts = [0; 7];
        for _ in 0..70_000 {
            counts[rng.gen_range(10, 17) - 10] += 1;
        }
        assert!(counts.iter().all(|&n| (9500..10500).contains(&n)));
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn bounds_above_u32() {
        let mut rng = Rng::from_seed(0);
        assert_eq!(rng.gen_range(0, 1 << 32), 0xb98f6a27);
        assert_eq!(rng.gen_range(0, 1 << 40), 0x1ef0761116);
    }

    #[test]
    fn half_open_floats() {
        let mut rng = Rng::from_seed(42);
        assert_eq!(rng.gen_f32(), 0xa15c02 as f32 / 16777216.0);
        assert_eq!(
            rng.gen_f64(),
            (0x7b47f409ba1d3330u64 >> 11) as f64 / 9007199254740992.0
        );
        for _ in 0..10_000 {
            assert!((0.0..1.0).contains(&rng.gen_f32()));
            assert!((0.0..1.0).contains(&rng.gen_f64()));
        }
    }
}
