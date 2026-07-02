//! ISLE integration glue code for Hexagon lowering.

// Pull in the ISLE generated code.
pub mod generated_code;
use generated_code::MInst;

use crate::isa::hexagon::HexagonBackend;
use crate::machinst::isle::*;
use crate::machinst::{CallInfo, MachInst, Reg};
use crate::machinst::{VCodeConstant, VCodeConstantData};
use crate::{
    ir::{
        BlockCall, ExternalName, Inst, InstructionData, MemFlags, Opcode, StackSlot, TrapCode,
        Value, ValueList, condcodes::FloatCC, immediates::*, types::*,
    },
    isa::hexagon::inst::*,
    machinst::{ArgPair, CallArgList, CallRetList, InstOutput, Sig, TryCallInfo},
};
use alloc::boxed::Box;
use alloc::vec::Vec;
use regalloc2::PReg;

type BoxCallInfo = Box<CallInfo<ExternalName>>;
type BoxCallIndInfo = Box<CallInfo<Reg>>;
type BoxReturnCallInfo = Box<ReturnCallInfo<ExternalName>>;
type BoxReturnCallIndInfo = Box<ReturnCallInfo<Reg>>;
type BoxExternalName = Box<ExternalName>;
type VecMachLabel = Vec<MachLabel>;
type VecArgPair = Vec<ArgPair>;

/// The main entry point for lowering with ISLE.
pub(crate) fn lower(
    lower_ctx: &mut Lower<MInst>,
    backend: &HexagonBackend,
    inst: Inst,
) -> Option<InstOutput> {
    let mut isle_ctx = IsleContext { lower_ctx, backend };
    generated_code::constructor_lower(&mut isle_ctx, inst)
}

/// The main entry point for branch lowering with ISLE.
pub(crate) fn lower_branch(
    lower_ctx: &mut Lower<MInst>,
    backend: &HexagonBackend,
    branch: Inst,
    targets: &[MachLabel],
) -> Option<()> {
    let mut isle_ctx = IsleContext { lower_ctx, backend };
    generated_code::constructor_lower_branch(&mut isle_ctx, branch, targets)
}

impl generated_code::Context for IsleContext<'_, '_, MInst, HexagonBackend> {
    isle_lower_prelude_methods!();

    fn emit(&mut self, arg0: &MInst) -> Unit {
        self.lower_ctx.emit(arg0.clone());
    }

    fn u64_as_i32(&mut self, val: u64) -> i32 {
        val as i32
    }

    fn u64_hi_as_i32(&mut self, val: u64) -> i32 {
        (val >> 32) as i32
    }

    fn gen_reg_offset_amode(&mut self, base: Reg, offset: i32) -> AMode {
        AMode::RegOffset(base, offset)
    }

    fn hex_amode_offset4(&mut self, addr: Value, offset: Offset32) -> AMode {
        let base = self.put_in_reg(addr);
        let off = i64::from(offset) as i32;
        AMode::RegOffset(base, off + 4)
    }

    fn gen_stack_slot_amode(&mut self, ss: StackSlot, offset: i64) -> AMode {
        let stack_off = self.lower_ctx.abi().sized_stackslot_offsets()[ss] as i64;
        let sp_off = stack_off + offset;
        AMode::SlotOffset(sp_off)
    }

    fn gen_label_amode(&mut self, label: MachLabel) -> AMode {
        AMode::Label(label)
    }

    fn fp_preg(&mut self) -> PReg {
        regs::pgpr(30)
    }

    fn sp_preg(&mut self) -> PReg {
        regs::pgpr(29)
    }

    fn lr_preg(&mut self) -> PReg {
        regs::pgpr(31)
    }

    fn hex_u32_as_i32(&mut self, val: u32) -> i32 {
        val as i32
    }

    fn gen_stack_addr(&mut self, slot: StackSlot, offset: Offset32) -> Reg {
        let result = self.temp_writable_reg(I32);
        let inst =
            self.lower_ctx
                .abi()
                .sized_stackslot_addr(slot, i64::from(offset) as u32, result);
        self.emit(&inst);
        result.to_reg()
    }

    fn gen_call_info(
        &mut self,
        sig: Sig,
        dest: ExternalName,
        uses: CallArgList,
        defs: CallRetList,
        try_call_info: Option<TryCallInfo>,
        patchable: bool,
    ) -> BoxCallInfo {
        let stack_ret_space = self.lower_ctx.sigs()[sig].sized_stack_ret_space();
        let stack_arg_space = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_outgoing_args_size(stack_ret_space + stack_arg_space);

        Box::new(
            self.lower_ctx
                .gen_call_info(sig, dest, uses, defs, try_call_info, patchable),
        )
    }

    fn gen_call_ind_info(
        &mut self,
        sig: Sig,
        dest: Reg,
        uses: CallArgList,
        defs: CallRetList,
        try_call_info: Option<TryCallInfo>,
    ) -> BoxCallIndInfo {
        let stack_ret_space = self.lower_ctx.sigs()[sig].sized_stack_ret_space();
        let stack_arg_space = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_outgoing_args_size(stack_ret_space + stack_arg_space);

        Box::new(
            self.lower_ctx
                .gen_call_info(sig, dest, uses, defs, try_call_info, false),
        )
    }

    fn gen_return_call_info(
        &mut self,
        sig: Sig,
        dest: ExternalName,
        uses: CallArgList,
    ) -> BoxReturnCallInfo {
        let new_stack_arg_size = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_tail_args_size(new_stack_arg_size);

        Box::new(ReturnCallInfo {
            dest,
            uses,
            new_stack_arg_size,
        })
    }

    fn gen_return_call_ind_info(
        &mut self,
        sig: Sig,
        dest: Reg,
        uses: CallArgList,
    ) -> BoxReturnCallIndInfo {
        let new_stack_arg_size = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_tail_args_size(new_stack_arg_size);

        Box::new(ReturnCallInfo {
            dest,
            uses,
            new_stack_arg_size,
        })
    }
}
