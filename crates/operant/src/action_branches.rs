//! Compact layout of independent categorical decisions within a policy head.

use crate::{Error, Result};

/// A multi-discrete action layout with 2–7 branches and at most 15 logits in total.
///
/// Each branch has at least two choices. The default empty layout represents a policy
/// with a scalar discrete action or a continuous action vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActionBranches(u32);

impl ActionBranches {
    /// Validates a list of branch sizes in the order in which actions are returned.
    pub fn new(sizes: &[usize]) -> Result<Self> {
        if !(2..=7).contains(&sizes.len())
            || sizes.iter().any(|&n| !(2..=15).contains(&n))
            || sizes.iter().sum::<usize>() > 15
        {
            return Err(Error::Config(
                "multi-discrete actions need 2–7 branches of at least two choices and at most 15 choices in total".into(),
            ));
        }
        let packed = sizes
            .iter()
            .enumerate()
            .fold(0, |bits, (i, &n)| bits | ((n as u32) << (i * 4)));
        Ok(Self(packed))
    }

    /// Number of independent action branches.
    #[must_use]
    pub const fn len(self) -> usize {
        (u32::BITS - self.0.leading_zeros()).div_ceil(4) as usize
    }

    /// Returns whether this is the empty layout.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Iterates through the number of choices in each branch.
    pub fn sizes(self) -> impl ExactSizeIterator<Item = usize> {
        (0..self.len()).map(move |i| ((self.0 >> (i * 4)) & 15) as usize)
    }

    pub(crate) fn logit_count(self) -> usize {
        self.sizes().sum()
    }

    pub(crate) const fn packed(self) -> u32 {
        self.0
    }

    pub(crate) fn from_packed(packed: u32) -> Result<Self> {
        let candidate = Self(packed);
        let mut sizes = [0; 8];
        for (dst, size) in sizes.iter_mut().zip(candidate.sizes()) {
            *dst = size;
        }
        Self::new(&sizes[..candidate.len()])
    }
}
