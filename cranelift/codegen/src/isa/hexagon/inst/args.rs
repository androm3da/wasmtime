//! Hexagon ISA definitions: instruction arguments.

use super::*;

/// An addressing mode for load/store instructions.
#[derive(Clone, Debug, Copy)]
pub enum AMode {
    /// Register plus immediate offset: Rd = mem(Rs + #imm).
    RegOffset(Reg, i32),
    /// Offset from the stack pointer.
    SPOffset(i64),
    /// Offset from the frame pointer.
    FPOffset(i64),
    /// Offset into the slot area of the stack.
    SlotOffset(i64),
    /// Offset into the incoming argument area.
    IncomingArg(i64),
    /// A reference to a constant.
    Const(VCodeConstant),
    /// A reference to a label.
    Label(MachLabel),
}

impl AMode {
    /// Add the registers referenced by this AMode to `collector`.
    pub(crate) fn get_operands(&mut self, collector: &mut impl OperandVisitor) {
        match self {
            AMode::RegOffset(reg, ..) => collector.reg_use(reg),
            AMode::SPOffset(..)
            | AMode::FPOffset(..)
            | AMode::SlotOffset(..)
            | AMode::IncomingArg(..)
            | AMode::Const(..)
            | AMode::Label(..) => {}
        }
    }

    pub(crate) fn get_base_register(&self) -> Option<Reg> {
        match self {
            &AMode::RegOffset(reg, ..) => Some(reg),
            &AMode::SPOffset(..) => Some(stack_reg()),
            &AMode::FPOffset(..) => Some(fp_reg()),
            &AMode::SlotOffset(..) => Some(stack_reg()),
            &AMode::IncomingArg(..) => Some(stack_reg()),
            &AMode::Const(..) | AMode::Label(..) => None,
        }
    }

    pub(crate) fn get_offset_with_state(&self, state: &EmitState) -> i64 {
        match self {
            &AMode::SlotOffset(offset) => {
                offset + i64::from(state.frame_layout().outgoing_args_size)
            }
            &AMode::IncomingArg(offset) => {
                let frame_layout = state.frame_layout();
                let sp_offset = frame_layout.tail_args_size
                    + frame_layout.setup_area_size
                    + frame_layout.clobber_size
                    + frame_layout.fixed_frame_storage_size
                    + frame_layout.outgoing_args_size;
                i64::from(sp_offset) - offset
            }
            &AMode::SPOffset(offset) => offset,
            &AMode::FPOffset(offset) => offset,
            &AMode::RegOffset(_, offset) => offset as i64,
            &AMode::Const(..) | &AMode::Label(..) => 0,
        }
    }
}

impl From<StackAMode> for AMode {
    fn from(amode: StackAMode) -> Self {
        match amode {
            // Code-review fix (item #9): `offset` (from `compute_arg_locs`)
            // increases with each successive stack-passed argument, with 0
            // at the *lowest* address in the incoming-args area (nearest the
            // callee's own frame). `get_offset_with_state` below computes
            // the final SP-relative offset as `sp_offset - amode_offset`,
            // where `sp_offset` is the fixed SP-relative offset to that
            // area's lowest-address boundary; for the final offset to
            // *increase* (move to higher, later addresses) as `offset`
            // increases, as it must, the value stored here has to
            // *decrease* as `offset` increases, i.e. it must be inverted to
            // `stack_args_size - offset` (matching riscv64). Passing
            // `offset` straight through, as before, made the final offset
            // decrease as `offset` increases, reversing the order of all
            // stack-passed arguments.
            StackAMode::IncomingArg(offset, stack_args_size) => {
                AMode::IncomingArg(i64::from(stack_args_size) - offset)
            }
            StackAMode::Slot(offset) => AMode::SlotOffset(offset),
            StackAMode::OutgoingArg(offset) => AMode::SPOffset(offset),
        }
    }
}

impl core::fmt::Display for AMode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            AMode::RegOffset(reg, offset) => {
                let reg_name = pretty_print_reg(*reg);
                write!(f, "{reg_name}+#{offset}")
            }
            AMode::SPOffset(offset) => write!(f, "sp+#{offset}"),
            AMode::FPOffset(offset) => write!(f, "fp+#{offset}"),
            AMode::SlotOffset(offset) => write!(f, "slot+#{offset}"),
            AMode::IncomingArg(offset) => write!(f, "incoming+#{offset}"),
            AMode::Const(c) => write!(f, "const({c:?})"),
            AMode::Label(l) => write!(f, "label({l:?})"),
        }
    }
}
