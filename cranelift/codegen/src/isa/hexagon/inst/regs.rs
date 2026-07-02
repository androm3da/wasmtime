//! Hexagon ISA definitions: registers.
//!
//! Hexagon has:
//! - 32 general-purpose 32-bit registers R0-R31
//!   R29 = SP, R30 = FP, R31 = LR
//! - 16 64-bit double registers D0-D15 (pairs: R1:R0, R3:R2, ... R31:R30)
//! - 4 predicate registers P0-P3
//! - 32 HVX vector registers V0-V31 (128 bytes each in HVX128 mode)
//! - 4 HVX vector predicate registers Q0-Q3
//! - 16 HVX double vector registers W0-W15 (pairs: V1:V0, V3:V2, ...)

use crate::machinst::{Reg, Writable};
use regalloc2::{PReg, RegClass, VReg};

/// Get an integer register by hardware encoding (0-31).
#[inline]
pub const fn gpr(enc: usize) -> Reg {
    let p = PReg::new(enc, RegClass::Int);
    let v = VReg::new(p.index(), p.class());
    Reg::from_virtual_reg(v)
}

/// Get a PReg for integer register.
#[inline]
pub const fn pgpr(enc: usize) -> PReg {
    PReg::new(enc, RegClass::Int)
}

// Argument registers
#[inline]
pub const fn r0() -> Reg {
    gpr(0)
}
#[inline]
pub const fn r1() -> Reg {
    gpr(1)
}
#[inline]
pub fn r2() -> Reg {
    gpr(2)
}
#[inline]
pub fn r3() -> Reg {
    gpr(3)
}
#[inline]
pub fn r4() -> Reg {
    gpr(4)
}
#[inline]
pub fn r5() -> Reg {
    gpr(5)
}

#[inline]
pub fn writable_r0() -> Writable<Reg> {
    Writable::from_reg(r0())
}
#[inline]
pub fn writable_r1() -> Writable<Reg> {
    Writable::from_reg(r1())
}

/// Stack pointer register (R29).
#[inline]
pub fn stack_reg() -> Reg {
    gpr(29)
}

/// Writable stack pointer.
#[inline]
pub fn writable_stack_reg() -> Writable<Reg> {
    Writable::from_reg(stack_reg())
}

/// Frame pointer register (R30).
#[inline]
pub fn fp_reg() -> Reg {
    gpr(30)
}

/// Writable frame pointer.
#[inline]
pub fn writable_fp_reg() -> Writable<Reg> {
    Writable::from_reg(fp_reg())
}

/// Link register (R31).
#[inline]
pub fn link_reg() -> Reg {
    gpr(31)
}

/// Writable link register.
#[inline]
pub fn writable_link_reg() -> Writable<Reg> {
    Writable::from_reg(link_reg())
}

/// Spill temporary register. We use R28 which is caller-saved and not an
/// argument register.
#[inline]
pub fn spilltmp_reg() -> Reg {
    gpr(28)
}

/// Writable spill temporary.
#[inline]
pub fn writable_spilltmp_reg() -> Writable<Reg> {
    Writable::from_reg(spilltmp_reg())
}

/// Second spill temporary register. We use R27 for this purpose.
/// Note: R27 is normally callee-saved, but reserving it as a spill temp
/// means it won't be used for allocation.
#[inline]
pub fn spilltmp_reg2() -> Reg {
    gpr(27)
}

/// Writable second spill temporary.
#[inline]
pub fn writable_spilltmp_reg2() -> Writable<Reg> {
    Writable::from_reg(spilltmp_reg2())
}

// ==========================================================================
// HVX Vector registers (V0-V31)
// ==========================================================================

/// Get an HVX vector register by hardware encoding (0-31).
#[inline]
pub const fn hvx_vreg(enc: usize) -> Reg {
    let p = PReg::new(enc, RegClass::Vector);
    let v = VReg::new(p.index(), p.class());
    Reg::from_virtual_reg(v)
}

/// Get a PReg for HVX vector register.
#[inline]
pub const fn pvec(enc: usize) -> PReg {
    PReg::new(enc, RegClass::Vector)
}

/// Pretty-print a register name.
pub fn pretty_print_reg(reg: Reg) -> alloc::string::String {
    use alloc::format;
    match reg.to_real_reg() {
        Some(real) => match real.class() {
            RegClass::Int => match real.hw_enc() {
                29 => "sp".into(),
                30 => "fp".into(),
                31 => "lr".into(),
                n => format!("r{n}"),
            },
            RegClass::Float => format!("f{}", real.hw_enc()),
            RegClass::Vector => format!("v{}", real.hw_enc()),
        },
        None => {
            format!("{reg:?}")
        }
    }
}
