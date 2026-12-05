//! Seeded host PRNG for weight init and env initial states (explicit entropy, no global RNG).

/// `xoshiro256++` (Blackman & Vigna), seeded through `SplitMix64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Xoshiro256PlusPlus {
    state: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// Expands a 64-bit seed into the full state with `SplitMix64`.
    #[must_use]
    pub const fn seed_from_u64(mut seed: u64) -> Self {
        let mut state = [0; 4];
        let mut i = 0;
        while i < 4 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            state[i] = z ^ (z >> 31);
            i += 1;
        }
        Self { state }
    }

    /// Next 64-bit word.
    pub const fn next_u64(&mut self) -> u64 {
        let s = &mut self.state;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform `f32` in `[low, high)` (24 random mantissa bits).
    pub fn uniform_f32(&mut self, low: f32, high: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        low + (high - low) * unit
    }
}

#[cfg(test)]
mod tests {
    use super::Xoshiro256PlusPlus;

    #[test]
    fn deterministic_and_in_range() {
        let (mut a, mut b) = (
            Xoshiro256PlusPlus::seed_from_u64(7),
            Xoshiro256PlusPlus::seed_from_u64(7),
        );
        for _ in 0..1000 {
            let x = a.uniform_f32(-0.04, 0.04);
            assert_eq!(x, b.uniform_f32(-0.04, 0.04));
            assert!((-0.04..0.04).contains(&x));
        }
        // Reference outputs of the previous `operant-core` implementation (identical init across the refactor).
        let mut r = Xoshiro256PlusPlus::seed_from_u64(0);
        assert_eq!(
            [r.next_u64(), r.next_u64()],
            [0x5317_5d61_490b_23df, 0x61da_6f3d_c380_d507]
        );
        let mut r = Xoshiro256PlusPlus::seed_from_u64(73);
        assert_eq!(r.uniform_f32(-1.0, 1.0).to_bits(), 1_064_433_712);
    }
}
