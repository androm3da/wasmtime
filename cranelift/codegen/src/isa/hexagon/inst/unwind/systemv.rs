//! Unwind information for System V ABI (Hexagon).

use crate::isa::hexagon::inst::regs;
use crate::isa::unwind::systemv::RegisterMappingError;
use crate::machinst::Reg;
use gimli::{Encoding, Format, Register, write::CommonInformationEntry};
use regalloc2::RegClass;

/// Creates a new Hexagon common information entry (CIE).
pub fn create_cie() -> CommonInformationEntry {
    use gimli::write::CallFrameInstruction;

    let mut entry = CommonInformationEntry::new(
        Encoding {
            address_size: 4, // Hexagon is 32-bit architecture
            format: Format::Dwarf32,
            version: 1,
        },
        4,  // Code alignment factor (4-byte instruction alignment)
        -8, // Data alignment factor (stack grows down, 8-byte alignment)
        Register(
            regs::link_reg()
                .to_real_reg()
                .expect("link register must have real register mapping")
                .hw_enc() as u16,
        ),
    );

    // Every frame will start with the call frame address (CFA) at SP
    let sp = Register(
        regs::stack_reg()
            .to_real_reg()
            .expect("stack register must have real register mapping")
            .hw_enc() as u16,
    );
    entry.add_instruction(CallFrameInstruction::Cfa(sp, 0));

    entry
}

/// Map Cranelift registers to their corresponding DWARF register numbers.
///
/// Hexagon DWARF register mapping:
/// - R0-R31: General purpose registers (DWARF register 0-31)
/// - For floating point, we'll use a higher offset to avoid conflicts
/// - Vector registers get an even higher offset
pub fn map_reg(reg: Reg) -> Result<Register, RegisterMappingError> {
    let reg_offset = match reg.class() {
        RegClass::Int => 0,     // R0-R31 map to DWARF registers 0-31
        RegClass::Float => 32,  // Float registers start at DWARF register 32
        RegClass::Vector => 64, // Vector registers start at DWARF register 64
    };

    let reg = reg
        .to_real_reg()
        .expect("register must have real register mapping for DWARF")
        .hw_enc() as u16;
    Ok(Register(reg_offset + reg))
}

pub(crate) struct RegisterMapper;

impl crate::isa::unwind::systemv::RegisterMapper<Reg> for RegisterMapper {
    fn map(&self, reg: Reg) -> Result<u16, RegisterMappingError> {
        Ok(map_reg(reg)?.0)
    }

    fn fp(&self) -> Option<u16> {
        // R30 is the frame pointer in Hexagon (R29 is the stack pointer).
        regs::fp_reg().to_real_reg().map(|rr| rr.hw_enc() as u16)
    }

    fn lr(&self) -> Option<u16> {
        // R31 is the link register in Hexagon
        regs::link_reg().to_real_reg().map(|rr| rr.hw_enc() as u16)
    }

    fn lr_offset(&self) -> Option<u32> {
        // `gen_prologue_frame_setup` stores the FP:LR pair as
        // `mem[sp+0] = fp; mem[sp+4] = lr`, matching real Hexagon
        // hardware's `allocframe`/`deallocframe` instructions (which
        // store/load the LR:FP register pair as a single little-endian
        // doubleword) and matching the generic unwind framework's
        // hardcoded assumption that FP is saved at the pushed area's base
        // (`+0`). LR is therefore 4 bytes above the saved FP.
        Some(4)
    }
}

#[cfg(test)]
mod tests {
    use crate::Context;
    use crate::cursor::{Cursor, FuncCursor};
    use crate::ir::{Function, InstBuilder, Signature, StackSlotData, StackSlotKind, UserFuncName};
    use crate::isa::{CallConv, lookup};
    use crate::settings::{Flags, builder};
    use gimli::write::Address;
    use target_lexicon::triple;

    #[test]
    fn test_simple_func() {
        let isa = lookup(triple!("hexagon-unknown-linux-musl"))
            .expect("expect hexagon ISA")
            .finish(Flags::new(builder()))
            .expect("Creating compiler backend");

        let mut context = Context::for_function(create_function(
            CallConv::SystemV,
            Some(StackSlotData::new(StackSlotKind::ExplicitSlot, 32, 0)),
        ));

        let code = context
            .compile(&*isa, &mut Default::default())
            .expect("expected compilation");

        let fde = match code
            .create_unwind_info(isa.as_ref())
            .expect("can create unwind info")
        {
            Some(crate::isa::unwind::UnwindInfo::SystemV(info)) => {
                info.to_fde(Address::Constant(1234))
            }
            _ => panic!("expected unwind information"),
        };

        // Basic test to ensure FDE can be created
        assert!(format!("{fde:?}").contains("FrameDescriptionEntry"));
    }

    fn create_function(call_conv: CallConv, stack_slot: Option<StackSlotData>) -> Function {
        let mut func =
            Function::with_name_signature(UserFuncName::user(0, 0), Signature::new(call_conv));

        let block0 = func.dfg.make_block();
        let mut pos = FuncCursor::new(&mut func);
        pos.insert_block(block0);
        pos.ins().return_(&[]);

        if let Some(stack_slot) = stack_slot {
            func.sized_stack_slots.push(stack_slot);
        }

        func
    }
}
