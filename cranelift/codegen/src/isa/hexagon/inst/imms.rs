//! Hexagon ISA definitions: immediate constants.

use core::fmt::{Debug, Display, Formatter, Result};

/// A signed 16-bit immediate.
#[derive(Copy, Clone, Debug, Default)]
pub struct Imm16 {
    bits: i16,
}

impl Imm16 {
    pub const ZERO: Self = Self { bits: 0 };

    pub fn maybe_from_i64(val: i64) -> Option<Self> {
        if val >= -32768 && val <= 32767 {
            Some(Self { bits: val as i16 })
        } else {
            None
        }
    }

    #[inline]
    pub fn from_i16(bits: i16) -> Self {
        Self { bits }
    }

    #[inline]
    pub fn as_i16(self) -> i16 {
        self.bits
    }

    #[inline]
    pub fn as_i32(self) -> i32 {
        self.bits as i32
    }

    #[inline]
    pub fn bits(&self) -> u32 {
        self.bits as u16 as u32
    }
}

impl Display for Imm16 {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        write!(f, "#{}", self.bits)
    }
}

/// An unsigned 5-bit immediate (for shift amounts, etc.).
#[derive(Copy, Clone, Debug, Default)]
pub struct UImm5 {
    bits: u8,
}

impl UImm5 {
    pub fn maybe_from_u64(val: u64) -> Option<Self> {
        if val <= 31 {
            Some(Self { bits: val as u8 })
        } else {
            None
        }
    }

    #[inline]
    pub fn as_u8(self) -> u8 {
        self.bits
    }

    #[inline]
    pub fn bits(&self) -> u32 {
        self.bits as u32
    }
}

impl Display for UImm5 {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        write!(f, "#{}", self.bits)
    }
}
