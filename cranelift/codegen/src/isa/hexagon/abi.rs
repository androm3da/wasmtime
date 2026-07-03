//! Implementation of the Hexagon ABI.
//!
//! Hexagon calling convention:
//! - Arguments in R0-R5 (6 registers, 32-bit each)
//! - 64-bit values in even-odd pairs: R1:R0, R3:R2, R5:R4
//! - Return values in R0 (32-bit) or R1:R0 (64-bit)
//! - Callee-saved: R16-R27
//! - R29 = SP, R30 = FP, R31 = LR
//! - Stack aligned to 8 bytes
//! - Frame setup: allocframe instruction

use crate::ir;
use crate::ir::types::*;

use crate::isa;
use crate::isa::hexagon::inst::*;
use crate::machinst::*;

use crate::CodegenResult;
use crate::ir::LibCall;
use crate::ir::Signature;
use crate::isa::hexagon::settings::Flags as HexagonFlags;
use crate::isa::unwind::UnwindInst;
use crate::settings;
use alloc::boxed::Box;
use alloc::vec::Vec;
use regalloc2::{MachineEnv, PRegSet};
use smallvec::{SmallVec, smallvec};

/// Support for the Hexagon ABI from the callee side.
pub(crate) type HexagonCallee = Callee<HexagonMachineDeps>;

/// Hexagon-specific ABI behavior.
pub struct HexagonMachineDeps;

impl IsaFlags for HexagonFlags {}

impl ABIMachineSpec for HexagonMachineDeps {
    type I = Inst;
    type F = HexagonFlags;

    const STACK_ARG_RET_SIZE_LIMIT: u32 = 128 * 1024 * 1024;

    fn word_bits() -> u32 {
        32
    }

    fn stack_align(_call_conv: isa::CallConv) -> u32 {
        8
    }

    fn compute_arg_locs(
        call_conv: isa::CallConv,
        flags: &settings::Flags,
        params: &[ir::AbiParam],
        args_or_rets: ArgsOrRets,
        add_ret_area_ptr: bool,
        mut args: ArgsAccumulator,
    ) -> CodegenResult<(u32, Option<usize>)> {
        // Hexagon uses R0-R5 for arguments (6 registers).
        let (x_start, x_end) = match args_or_rets {
            ArgsOrRets::Args => (0, 5),
            ArgsOrRets::Rets => (0, 1),
        };
        let mut next_x_reg = x_start;
        let mut next_stack: u32 = 0;

        let ret_area_ptr = if add_ret_area_ptr {
            assert!(ArgsOrRets::Args == args_or_rets);
            next_x_reg += 1;
            Some(ABIArg::reg(
                gpr(x_start).to_real_reg().unwrap(),
                I32,
                ir::ArgumentExtension::None,
                ir::ArgumentPurpose::Normal,
            ))
        } else {
            None
        };

        for param in params {
            if let ir::ArgumentPurpose::StructArgument(_) = param.purpose {
                panic!("StructArgument not supported on Hexagon");
            }

            let (rcs, reg_tys) = Inst::rc_for_type(param.value_type)?;

            // Code-review fix (item #7): Hexagon's calling convention places
            // multi-register (64-bit and wider) integer values in even-odd
            // register pairs (R1:R0, R3:R2, R5:R4), but a preceding 32-bit
            // argument can leave `next_x_reg` on an odd register. Round up
            // to the next even register before assigning this param's first
            // register so a 64-bit value never starts on an odd register.
            // The skipped odd register (if any) is simply left unused, per
            // the documented convention.
            if rcs.len() > 1 && next_x_reg % 2 != 0 {
                next_x_reg += 1;
            }

            let mut slots = ABIArgSlotVec::new();
            for (rc, reg_ty) in rcs.iter().zip(reg_tys.iter()) {
                let next_reg = if next_x_reg <= x_end && *rc == RegClass::Int {
                    let reg = Some(gpr(next_x_reg));
                    next_x_reg += 1;
                    reg
                } else {
                    None
                };

                if let Some(reg) = next_reg {
                    slots.push(ABIArgSlot::Reg {
                        reg: reg.to_real_reg().unwrap(),
                        ty: *reg_ty,
                        extension: param.extension,
                    });
                } else {
                    if args_or_rets == ArgsOrRets::Rets && !flags.enable_multi_ret_implicit_sret() {
                        return Err(crate::CodegenError::Unsupported(alloc::format!(
                            "Too many/too large return values to fit in registers \
                            (R0-R1 only; Hexagon has no register-based vector or \
                            wide-aggregate return path). Use a StructReturn argument \
                            instead."
                        )));
                    }

                    let size = reg_ty.bits() / 8;
                    let size = core::cmp::max(size, 4);
                    debug_assert!(size.is_power_of_two());
                    next_stack = align_to(next_stack, size);
                    slots.push(ABIArgSlot::Stack {
                        offset: next_stack as i64,
                        ty: *reg_ty,
                        extension: param.extension,
                    });
                    next_stack += size;
                }
            }
            args.push(ABIArg::Slots {
                slots,
                purpose: param.purpose,
            });
        }

        let pos = if let Some(ret_area_ptr) = ret_area_ptr {
            args.push_non_formal(ret_area_ptr);
            Some(args.args().len() - 1)
        } else {
            None
        };

        next_stack = align_to(next_stack, Self::stack_align(call_conv));
        Ok((next_stack, pos))
    }

    fn gen_load_stack(mem: StackAMode, into_reg: Writable<Reg>, ty: Type) -> Inst {
        if ty.is_vector() {
            Inst::VecLoad {
                dst: into_reg,
                mem: mem.into(),
            }
        } else {
            Inst::gen_load(into_reg, mem.into(), ty, MemFlagsData::trusted())
        }
    }

    fn gen_store_stack(mem: StackAMode, from_reg: Reg, ty: Type) -> Inst {
        if ty.is_vector() {
            Inst::VecStore {
                src: from_reg,
                mem: mem.into(),
            }
        } else {
            Inst::gen_store(mem.into(), from_reg, ty, MemFlagsData::trusted())
        }
    }

    fn gen_move(to_reg: Writable<Reg>, from_reg: Reg, ty: Type) -> Inst {
        Inst::gen_move(to_reg, from_reg, ty)
    }

    fn gen_extend(
        to_reg: Writable<Reg>,
        from_reg: Reg,
        signed: bool,
        from_bits: u8,
        to_bits: u8,
    ) -> Inst {
        assert!(from_bits < to_bits);
        Inst::Extend {
            rd: to_reg,
            rn: from_reg,
            signed,
            from_bits,
            to_bits,
        }
    }

    fn get_ext_mode(
        _call_conv: isa::CallConv,
        specified: ir::ArgumentExtension,
    ) -> ir::ArgumentExtension {
        specified
    }

    fn gen_args(args: Vec<ArgPair>) -> Inst {
        Inst::Args { args }
    }

    fn gen_rets(rets: Vec<RetPair>) -> Inst {
        Inst::Rets { rets }
    }

    fn get_stacklimit_reg(_call_conv: isa::CallConv) -> Reg {
        spilltmp_reg()
    }

    fn gen_add_imm(
        _call_conv: isa::CallConv,
        into_reg: Writable<Reg>,
        from_reg: Reg,
        imm: u32,
    ) -> SmallInstVec<Inst> {
        let mut insts = SmallInstVec::new();
        insts.push(Inst::AluRRI {
            alu_op: AluOpImm::Add,
            rd: into_reg,
            rs: from_reg,
            imm: imm as i32,
        });
        insts
    }

    fn gen_stack_lower_bound_trap(limit_reg: Reg) -> SmallInstVec<Inst> {
        let mut insts = SmallVec::new();
        insts.push(Inst::TrapIf {
            rs: stack_reg(),
            rt: limit_reg,
            cc: IntCC::UnsignedLessThan,
            trap_code: ir::TrapCode::STACK_OVERFLOW,
        });
        insts
    }

    fn gen_get_stack_addr(mem: StackAMode, into_reg: Writable<Reg>) -> Inst {
        Inst::LoadAddr {
            rd: into_reg,
            mem: mem.into(),
        }
    }

    fn gen_load_base_offset(into_reg: Writable<Reg>, base: Reg, offset: i32, ty: Type) -> Inst {
        let mem = AMode::RegOffset(base, offset);
        if ty.is_vector() {
            Inst::VecLoad { dst: into_reg, mem }
        } else {
            Inst::gen_load(into_reg, mem, ty, MemFlagsData::trusted())
        }
    }

    fn gen_store_base_offset(base: Reg, offset: i32, from_reg: Reg, ty: Type) -> Inst {
        let mem = AMode::RegOffset(base, offset);
        if ty.is_vector() {
            Inst::VecStore { src: from_reg, mem }
        } else {
            Inst::gen_store(mem, from_reg, ty, MemFlagsData::trusted())
        }
    }

    fn gen_sp_reg_adjust(amount: i32) -> SmallInstVec<Inst> {
        let mut insts = SmallVec::new();
        if amount == 0 {
            return insts;
        }
        insts.push(Inst::AluRRI {
            alu_op: AluOpImm::Add,
            rd: writable_stack_reg(),
            rs: stack_reg(),
            imm: amount,
        });
        insts
    }

    fn gen_prologue_frame_setup(
        _call_conv: isa::CallConv,
        flags: &settings::Flags,
        _isa_flags: &HexagonFlags,
        frame_layout: &FrameLayout,
    ) -> SmallInstVec<Inst> {
        let mut insts = SmallVec::new();

        if frame_layout.setup_area_size > 0 {
            // allocframe equivalent:
            // sp = sp - 8
            // mem[sp+0] = fp
            // mem[sp+4] = lr
            // fp = sp
            //
            // This matches real Hexagon hardware's `allocframe`/`deallocframe`
            // instructions, which store/load the LR:FP register pair as a
            // single 64-bit doubleword (per the Hexagon PRM's stack-structure
            // description): on this little-endian target that places FP (the
            // pair's low register) at the lower address (+0, where the FP
            // register itself points) and LR (the pair's high register) at
            // +4. It also matches the generic Cranelift unwind framework's
            // hardcoded assumption (`isa/unwind/systemv.rs`) that FP is saved
            // at the base (+0) of the pushed setup area; only LR's offset is
            // adjustable per-target (via `RegisterMapper::lr_offset`).
            insts.extend(Self::gen_sp_reg_adjust(-8));
            insts.push(Inst::gen_store(
                AMode::SPOffset(0),
                fp_reg(),
                I32,
                MemFlagsData::trusted(),
            ));
            insts.push(Inst::gen_store(
                AMode::SPOffset(4),
                link_reg(),
                I32,
                MemFlagsData::trusted(),
            ));

            if flags.unwind_info() {
                insts.push(Inst::Unwind {
                    inst: UnwindInst::PushFrameRegs {
                        offset_upward_to_caller_sp: frame_layout.setup_area_size,
                    },
                });
            }

            insts.push(Inst::Mov {
                rd: writable_fp_reg(),
                rm: stack_reg(),
                ty: I32,
            });
        }

        insts
    }

    fn gen_epilogue_frame_restore(
        call_conv: isa::CallConv,
        _flags: &settings::Flags,
        _isa_flags: &HexagonFlags,
        frame_layout: &FrameLayout,
    ) -> SmallInstVec<Inst> {
        let mut insts = SmallVec::new();

        if frame_layout.setup_area_size > 0 {
            // deallocframe equivalent:
            // fp = mem[sp+0]
            // lr = mem[sp+4]
            // sp = sp + 8
            insts.push(Inst::gen_load(
                writable_fp_reg(),
                AMode::SPOffset(0),
                I32,
                MemFlagsData::trusted(),
            ));
            insts.push(Inst::gen_load(
                writable_link_reg(),
                AMode::SPOffset(4),
                I32,
                MemFlagsData::trusted(),
            ));
            insts.extend(Self::gen_sp_reg_adjust(8));
        }

        if call_conv == isa::CallConv::Tail && frame_layout.tail_args_size > 0 {
            insts.extend(Self::gen_sp_reg_adjust(
                frame_layout.tail_args_size.try_into().unwrap(),
            ));
        }

        insts
    }

    fn gen_return(
        _call_conv: isa::CallConv,
        _isa_flags: &HexagonFlags,
        _frame_layout: &FrameLayout,
    ) -> SmallInstVec<Inst> {
        smallvec![Inst::Ret]
    }

    fn gen_probestack(_insts: &mut SmallInstVec<Self::I>, _frame_size: u32) {
        // TODO: implement probestack for Hexagon, if ever required by a
        // consumer that enables the shared `enable_probestack` setting.
        unimplemented!("Stack probing is unimplemented on Hexagon");
    }

    fn gen_clobber_save(
        _call_conv: isa::CallConv,
        flags: &settings::Flags,
        frame_layout: &FrameLayout,
    ) -> SmallVec<[Inst; 16]> {
        let mut insts = SmallVec::new();
        let setup_frame = frame_layout.setup_area_size > 0;

        let incoming_args_diff = frame_layout.tail_args_size - frame_layout.incoming_args_size;
        if incoming_args_diff > 0 {
            insts.extend(Self::gen_sp_reg_adjust(-(incoming_args_diff as i32)));

            if setup_frame {
                // Write the lr position on the stack again, as it hasn't
                // changed since it was pushed in `gen_prologue_frame_setup`.
                insts.push(Inst::gen_store(
                    AMode::SPOffset(4),
                    link_reg(),
                    I32,
                    MemFlagsData::trusted(),
                ));
                // `gen_prologue_frame_setup` saves FP at the setup area's
                // `+0` offset and LR at `+4` (matching real Hexagon
                // hardware's `allocframe`/`deallocframe`, which store/load
                // the LR:FP register pair as a single little-endian
                // doubleword, and matching riscv64's `+0`=FP layout that
                // this was adapted from). The old FP must therefore be
                // reloaded from `incoming_args_diff + 0`, not
                // `incoming_args_diff + 4` (which is where the old *LR*
                // lives); using the latter would silently install the old
                // LR value as the new FP.
                insts.push(Inst::gen_load(
                    writable_fp_reg(),
                    AMode::SPOffset(i64::from(incoming_args_diff)),
                    I32,
                    MemFlagsData::trusted(),
                ));
                insts.push(Inst::gen_store(
                    AMode::SPOffset(0),
                    fp_reg(),
                    I32,
                    MemFlagsData::trusted(),
                ));
                insts.push(Inst::gen_move(writable_fp_reg(), stack_reg(), I32));
            }
        }

        if flags.unwind_info() && setup_frame {
            insts.push(Inst::Unwind {
                inst: UnwindInst::DefineNewFrame {
                    offset_downward_to_clobbers: frame_layout.clobber_size,
                    offset_upward_to_caller_sp: frame_layout.setup_area_size,
                },
            });
        }

        let stack_size = frame_layout.clobber_size
            + frame_layout.fixed_frame_storage_size
            + frame_layout.outgoing_args_size;

        if stack_size > 0 {
            insts.extend(Self::gen_sp_reg_adjust(-(stack_size as i32)));

            let mut cur_offset = 0u32;
            for reg in &frame_layout.clobbered_callee_saves {
                let r_reg = reg.to_reg();
                match r_reg.class() {
                    RegClass::Int | RegClass::Float => {
                        cur_offset = align_to(cur_offset, 4);
                        insts.push(Inst::gen_store(
                            AMode::SPOffset(i64::from(stack_size - cur_offset - 4)),
                            Reg::from(r_reg),
                            I32,
                            MemFlagsData::trusted(),
                        ));

                        if flags.unwind_info() {
                            insts.push(Inst::Unwind {
                                inst: UnwindInst::SaveReg {
                                    clobber_offset: frame_layout.clobber_size - cur_offset - 4,
                                    reg: r_reg,
                                },
                            });
                        }

                        cur_offset += 4;
                    }
                    RegClass::Vector => {
                        // Save 16 bytes (wasm v128) of a vector register using
                        // a VecStore pseudo-instruction.
                        cur_offset = align_to(cur_offset, 16);
                        let base_sp_offset = i64::from(stack_size - cur_offset - 16);
                        insts.push(Inst::VecStore {
                            src: Reg::from(r_reg),
                            mem: AMode::SPOffset(base_sp_offset),
                        });
                        cur_offset += 16;
                    }
                }
            }
        }
        insts
    }

    fn gen_clobber_restore(
        _call_conv: isa::CallConv,
        _flags: &settings::Flags,
        frame_layout: &FrameLayout,
    ) -> SmallVec<[Inst; 16]> {
        let mut insts = SmallVec::new();

        let stack_size = frame_layout.clobber_size
            + frame_layout.fixed_frame_storage_size
            + frame_layout.outgoing_args_size;
        let mut cur_offset = 0u32;

        for reg in &frame_layout.clobbered_callee_saves {
            let r_reg = reg.to_reg();
            match r_reg.class() {
                RegClass::Int | RegClass::Float => {
                    cur_offset = align_to(cur_offset, 4);
                    insts.push(Inst::gen_load(
                        reg.map(Reg::from),
                        AMode::SPOffset(i64::from(stack_size - cur_offset - 4)),
                        I32,
                        MemFlagsData::trusted(),
                    ));
                    cur_offset += 4;
                }
                RegClass::Vector => {
                    // Restore 16 bytes (wasm v128) of a vector register.
                    cur_offset = align_to(cur_offset, 16);
                    let base_sp_offset = i64::from(stack_size - cur_offset - 16);
                    insts.push(Inst::VecLoad {
                        dst: reg.map(Reg::from),
                        mem: AMode::SPOffset(base_sp_offset),
                    });
                    cur_offset += 16;
                }
            }
        }

        if stack_size > 0 {
            insts.extend(Self::gen_sp_reg_adjust(stack_size as i32));
        }

        insts
    }

    fn gen_memcpy<F: FnMut(Type) -> Writable<Reg>>(
        call_conv: isa::CallConv,
        dst: Reg,
        src: Reg,
        size: usize,
        mut alloc_tmp: F,
    ) -> SmallVec<[Self::I; 8]> {
        let mut insts = SmallVec::new();
        let arg0 = Writable::from_reg(gpr(0));
        let arg1 = Writable::from_reg(gpr(1));
        let arg2 = Writable::from_reg(gpr(2));
        let tmp = alloc_tmp(Self::word_type());
        insts.extend(Inst::load_constant_u32(tmp, size as u64));
        insts.push(Inst::Call {
            info: Box::new(CallInfo {
                dest: ExternalName::LibCall(LibCall::Memcpy),
                uses: smallvec![
                    CallArgPair {
                        vreg: dst,
                        preg: arg0.to_reg(),
                    },
                    CallArgPair {
                        vreg: src,
                        preg: arg1.to_reg(),
                    },
                    CallArgPair {
                        vreg: tmp.to_reg(),
                        preg: arg2.to_reg(),
                    },
                ],
                defs: smallvec![],
                clobbers: Self::get_regs_clobbered_by_call(call_conv, false),
                caller_conv: call_conv,
                callee_conv: call_conv,
                callee_pop_size: 0,
                try_call_info: None,
                patchable: false,
            }),
        });
        insts
    }

    fn get_number_of_spillslots_for_value(
        rc: RegClass,
        _target_vector_bytes: u32,
        _isa_flags: &HexagonFlags,
    ) -> u32 {
        // We allocate in terms of 4-byte slots (32-bit).
        match rc {
            RegClass::Int => 1,
            RegClass::Float => 1,
            RegClass::Vector => 4, // 128-bit vector = 4 slots
        }
    }

    fn get_machine_env(_flags: &settings::Flags, _call_conv: isa::CallConv) -> &MachineEnv {
        static MACHINE_ENV: MachineEnv = create_reg_environment();
        &MACHINE_ENV
    }

    fn get_regs_clobbered_by_call(
        call_conv_of_callee: isa::CallConv,
        _is_exception: bool,
    ) -> PRegSet {
        match call_conv_of_callee {
            _ => DEFAULT_CLOBBERS,
        }
    }

    fn compute_frame_layout(
        _call_conv: isa::CallConv,
        flags: &settings::Flags,
        _sig: &Signature,
        regs: &[Writable<RealReg>],
        function_calls: FunctionCalls,
        incoming_args_size: u32,
        tail_args_size: u32,
        stackslots_size: u32,
        fixed_frame_storage_size: u32,
        outgoing_args_size: u32,
    ) -> FrameLayout {
        let mut regs: Vec<Writable<RealReg>> = regs
            .iter()
            .cloned()
            .filter(|r| DEFAULT_CALLEE_SAVES.contains(r.to_reg().into()))
            .collect();
        regs.sort_unstable();

        let clobber_size = compute_clobber_size(&regs);

        let setup_area_size = if flags.preserve_frame_pointers()
            || function_calls != FunctionCalls::None
            || incoming_args_size > 0
            || clobber_size > 0
            || fixed_frame_storage_size > 0
        {
            8 // FP + LR (4 bytes each)
        } else {
            0
        };

        FrameLayout {
            word_bytes: 4,
            incoming_args_size,
            tail_args_size,
            setup_area_size,
            clobber_size,
            fixed_frame_storage_size,
            stackslots_size,
            outgoing_args_size,
            clobbered_callee_saves: regs,
            function_calls,
        }
    }

    fn gen_inline_probestack(
        _insts: &mut SmallInstVec<Self::I>,
        _call_conv: isa::CallConv,
        _frame_size: u32,
        _guard_size: u32,
    ) {
        // TODO: implement inline probestack for Hexagon, if ever required by
        // a consumer that enables the shared `enable_probestack` setting.
        unimplemented!("Inline stack probing is unimplemented on Hexagon");
    }

    fn retval_temp_reg(_call_conv_of_callee: isa::CallConv) -> Writable<Reg> {
        // Use R6 as temp: caller-saved, not a retval.
        Writable::from_reg(gpr(6))
    }

    fn exception_payload_regs(call_conv: isa::CallConv) -> &'static [Reg] {
        const PAYLOAD_REGS: &[Reg] = &[regs::r0(), regs::r1()];
        match call_conv {
            isa::CallConv::SystemV | isa::CallConv::Tail | isa::CallConv::PreserveAll => {
                PAYLOAD_REGS
            }
            _ => &[],
        }
    }
}

/// Helper to generate a load from AMode.
impl Inst {
    pub(crate) fn gen_load(rd: Writable<Reg>, mem: AMode, ty: Type, _flags: MemFlagsData) -> Inst {
        let op = match ty {
            I8 => LoadOp::Lb,
            I16 => LoadOp::Lh,
            I32 | F32 => LoadOp::Lw,
            _ => LoadOp::Lw,
        };
        Inst::Load { op, rd, mem }
    }

    pub(crate) fn gen_store(mem: AMode, src: Reg, ty: Type, _flags: MemFlagsData) -> Inst {
        let op = match ty {
            I8 => StoreOp::Sb,
            I16 => StoreOp::Sh,
            I32 | F32 => StoreOp::Sw,
            _ => StoreOp::Sw,
        };
        Inst::Store { op, mem, src }
    }
}

// Callee-saved registers: R16-R27 (minus R27 which we use as spilltmp2), V8-V31
const DEFAULT_CALLEE_SAVES: PRegSet = PRegSet::empty()
    .with(pgpr(16))
    .with(pgpr(17))
    .with(pgpr(18))
    .with(pgpr(19))
    .with(pgpr(20))
    .with(pgpr(21))
    .with(pgpr(22))
    .with(pgpr(23))
    .with(pgpr(24))
    .with(pgpr(25))
    .with(pgpr(26))
    .with(pvec(8))
    .with(pvec(9))
    .with(pvec(10))
    .with(pvec(11))
    .with(pvec(12))
    .with(pvec(13))
    .with(pvec(14))
    .with(pvec(15))
    .with(pvec(16))
    .with(pvec(17))
    .with(pvec(18))
    .with(pvec(19))
    .with(pvec(20))
    .with(pvec(21))
    .with(pvec(22))
    .with(pvec(23))
    .with(pvec(24))
    .with(pvec(25))
    .with(pvec(26))
    .with(pvec(27))
    .with(pvec(28))
    .with(pvec(29))
    .with(pvec(30))
    .with(pvec(31));

fn compute_clobber_size(clobbers: &[Writable<RealReg>]) -> u32 {
    let mut clobbered_size = 0u32;
    for reg in clobbers {
        let r = reg.to_reg();
        match r.class() {
            RegClass::Int | RegClass::Float => {
                clobbered_size = align_to(clobbered_size, 4);
                clobbered_size += 4;
            }
            // v128 (wasm SIMD) uses 16 bytes of each HVX register
            RegClass::Vector => {
                clobbered_size = align_to(clobbered_size, 16);
                clobbered_size += 16;
            }
        }
    }
    align_to(clobbered_size, 16)
}

// Caller-saved registers (clobbered by calls): R0-R15, R28, V0-V7
const DEFAULT_CLOBBERS: PRegSet = PRegSet::empty()
    .with(pgpr(0))
    .with(pgpr(1))
    .with(pgpr(2))
    .with(pgpr(3))
    .with(pgpr(4))
    .with(pgpr(5))
    .with(pgpr(6))
    .with(pgpr(7))
    .with(pgpr(8))
    .with(pgpr(9))
    .with(pgpr(10))
    .with(pgpr(11))
    .with(pgpr(12))
    .with(pgpr(13))
    .with(pgpr(14))
    .with(pgpr(15))
    .with(pgpr(28))
    .with(pvec(0))
    .with(pvec(1))
    .with(pvec(2))
    .with(pvec(3))
    .with(pvec(4))
    .with(pvec(5))
    .with(pvec(6))
    .with(pvec(7));

/// Create the register environment for the Hexagon backend.
///
/// Allocatable registers:
/// - R0-R26, R28 (GPRs, minus R27=spilltmp2, R29=SP, R30=FP, R31=LR)
/// - V0-V31 (HVX vector registers; V0-V7 caller-saved, V8-V31 callee-saved)
const fn create_reg_environment() -> MachineEnv {
    // Preferred: caller-saved registers
    let preferred_regs_by_class: [PRegSet; 3] = [
        // Int: R0-R15, R28 (caller-saved GPRs)
        PRegSet::empty()
            .with(pgpr(0))
            .with(pgpr(1))
            .with(pgpr(2))
            .with(pgpr(3))
            .with(pgpr(4))
            .with(pgpr(5))
            .with(pgpr(6))
            .with(pgpr(7))
            .with(pgpr(8))
            .with(pgpr(9))
            .with(pgpr(10))
            .with(pgpr(11))
            .with(pgpr(12))
            .with(pgpr(13))
            .with(pgpr(14))
            .with(pgpr(15))
            .with(pgpr(28)),
        // Float regs: none on Hexagon (floats use GPRs).
        PRegSet::empty(),
        // Vector: V0-V7 (caller-saved HVX vector registers)
        PRegSet::empty()
            .with(pvec(0))
            .with(pvec(1))
            .with(pvec(2))
            .with(pvec(3))
            .with(pvec(4))
            .with(pvec(5))
            .with(pvec(6))
            .with(pvec(7)),
    ];

    // Non-preferred: callee-saved registers
    let non_preferred_regs_by_class: [PRegSet; 3] = [
        // Int: R16-R26 (callee-saved GPRs)
        PRegSet::empty()
            .with(pgpr(16))
            .with(pgpr(17))
            .with(pgpr(18))
            .with(pgpr(19))
            .with(pgpr(20))
            .with(pgpr(21))
            .with(pgpr(22))
            .with(pgpr(23))
            .with(pgpr(24))
            .with(pgpr(25))
            .with(pgpr(26)),
        PRegSet::empty(),
        // Vector: V8-V31 (callee-saved HVX vector registers)
        PRegSet::empty()
            .with(pvec(8))
            .with(pvec(9))
            .with(pvec(10))
            .with(pvec(11))
            .with(pvec(12))
            .with(pvec(13))
            .with(pvec(14))
            .with(pvec(15))
            .with(pvec(16))
            .with(pvec(17))
            .with(pvec(18))
            .with(pvec(19))
            .with(pvec(20))
            .with(pvec(21))
            .with(pvec(22))
            .with(pvec(23))
            .with(pvec(24))
            .with(pvec(25))
            .with(pvec(26))
            .with(pvec(27))
            .with(pvec(28))
            .with(pvec(29))
            .with(pvec(30))
            .with(pvec(31)),
    ];

    MachineEnv {
        preferred_regs_by_class,
        non_preferred_regs_by_class,
        fixed_stack_slots: vec![],
        scratch_by_class: [None, None, None],
    }
}
