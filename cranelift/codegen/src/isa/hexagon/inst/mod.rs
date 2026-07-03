//! This module defines Hexagon-specific machine instruction types.

use crate::binemit::{Addend, CodeOffset, Reloc};
pub use crate::ir::condcodes::IntCC;
use crate::ir::types::{self, F32, F64, I8, I16, I32};
pub use crate::ir::{ExternalName, MemFlags, MemFlagsData, Type};
use crate::isa::FunctionAlignment;
use crate::machinst::abi::{CallArgPair, RetPair};
use crate::machinst::*;
use crate::{CodegenError, CodegenResult, settings};

use alloc::boxed::Box;
use alloc::vec::Vec;
use regalloc2::{PRegSet, RegClass};
use smallvec::smallvec;

pub mod regs;
pub use self::regs::*;
pub mod args;
pub mod imms;
pub use self::args::*;
pub mod emit;
pub use self::emit::*;
pub mod encode;
pub use self::encode::*;
pub mod unwind;

use crate::isa::hexagon::abi::HexagonMachineDeps;

//=============================================================================
// Instructions (top level): definition

pub use crate::isa::hexagon::lower::isle::generated_code::{
    AluOp, AluOpImm, CmpOp, DfAluOp, DfCmpOp, GprToPairConvertOp, LoadOp, MInst as Inst,
    PairToGprConvertOp, PairToPairConvertOp, SfAluOp, SfCmpOp, SfConvertOp, StoreOp, VecAluOp,
    VecLaneType, VecShiftOp, VecUnaryOp,
};

/// Additional information for `return_call[_ind]` instructions.
#[derive(Clone, Debug)]
pub struct ReturnCallInfo<T> {
    pub dest: T,
    pub uses: CallArgList,
    pub new_stack_arg_size: u32,
}

type BoxCallInfo = Box<CallInfo<ExternalName>>;
type BoxCallIndInfo = Box<CallInfo<Reg>>;
type BoxReturnCallInfo = Box<ReturnCallInfo<ExternalName>>;
type BoxReturnCallIndInfo = Box<ReturnCallInfo<Reg>>;
type BoxVecMachLabel = Box<Vec<MachLabel>>;
type VecMachLabel = Vec<MachLabel>;

impl Inst {
    pub(crate) fn load_constant_u32(rd: Writable<Reg>, value: u64) -> SmallInstVec<Inst> {
        let lo = value as i32;
        smallvec![Inst::LoadImm { rd, imm: lo }]
    }
}

/// Hexagon label/branch fixup types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelUse {
    /// 21-bit PC-relative branch (for conditional branches).
    Branch21,
    /// 24-bit PC-relative branch (for unconditional jumps and calls).
    Jump24,
}

impl MachInstLabelUse for LabelUse {
    const ALIGN: CodeOffset = 4;

    fn max_pos_range(self) -> CodeOffset {
        match self {
            // 15-bit signed word offset: +(2^14 - 1) words = +(2^16 - 4) bytes
            LabelUse::Branch21 => (1 << 16) - 4,
            // 22-bit signed word offset: +(2^21 - 1) words = +(2^23 - 4) bytes
            LabelUse::Jump24 => (1 << 23) - 4,
        }
    }

    fn max_neg_range(self) -> CodeOffset {
        match self {
            // 15-bit signed word offset: -2^14 words = -2^16 bytes
            LabelUse::Branch21 => 1 << 16,
            // 22-bit signed word offset: -2^21 words = -2^23 bytes
            LabelUse::Jump24 => 1 << 23,
        }
    }

    fn patch_size(self) -> CodeOffset {
        4
    }

    fn patch(self, buffer: &mut [u8], use_offset: CodeOffset, label_offset: CodeOffset) {
        let pc_rel = (label_offset as i64) - (use_offset as i64);
        let pc_rel_shifted = pc_rel >> 2;

        let mut insn = u32::from_le_bytes([buffer[0], buffer[1], buffer[2], buffer[3]]);

        match self {
            LabelUse::Branch21 => {
                // Conditional branch: 15-bit word-offset in split fields
                // (Enc_daea09): Inst{23:22}, Inst{20:16}, Inst{13}, Inst{7:1}
                // imm is word-offset (byte_offset >> 2), so tablegen bit
                // indices shift down by 2.
                let mask: u32 = 0x00df_20fe;
                let imm = (pc_rel_shifted as u32) & 0x7FFF; // 15-bit word offset
                let b14_13 = (imm >> 13) & 0x3;
                let b12_8 = (imm >> 8) & 0x1F;
                let b7 = (imm >> 7) & 0x1;
                let b6_0 = imm & 0x7F;
                let packed = (b14_13 << 22) | (b12_8 << 16) | (b7 << 13) | (b6_0 << 1);
                insn = (insn & !mask) | packed;
            }
            LabelUse::Jump24 => {
                // Call/jump: 22-bit word-offset in split fields
                // (Enc_81ac1d): Inst{24:16}, Inst{13:1}
                // imm is word-offset (byte_offset >> 2), so tablegen bit
                // indices shift down by 2.
                let mask: u32 = 0x01ff_3ffe;
                let imm = (pc_rel_shifted as u32) & 0x3FFFFF; // 22-bit word offset
                let upper = (imm >> 13) & 0x1FF;
                let lower = imm & 0x1FFF;
                let packed = (upper << 16) | (lower << 1);
                insn = (insn & !mask) | packed;
            }
        }

        buffer[0..4].copy_from_slice(&insn.to_le_bytes());
    }

    fn supports_veneer(self) -> bool {
        false
    }

    fn veneer_size(self) -> CodeOffset {
        0
    }

    fn worst_case_veneer_size() -> CodeOffset {
        0
    }

    fn generate_veneer(self, _buffer: &mut [u8], _veneer_offset: CodeOffset) -> (CodeOffset, Self) {
        unreachable!("veneers not supported")
    }

    fn from_reloc(_reloc: Reloc, _addend: Addend) -> Option<Self> {
        // `Reloc::HexagonB22PCRel` always targets an external `ExternalName`
        // (calls/jumps to a symbol resolved by the linker), never a local
        // `MachLabel` within this buffer, so it always goes through a full
        // relocation record rather than being locally patched as a `LabelUse`.
        // (`LabelUse::Jump24` is a distinct mechanism for intra-function
        // local-label patching and is unrelated to this reloc.)
        None
    }
}

//=============================================================================
// MachInst implementation

fn hexagon_get_operands(inst: &mut Inst, collector: &mut impl OperandVisitor) {
    match inst {
        Inst::Nop0 | Inst::Nop4 => {}
        Inst::AluRRR { rd, rs, rt, .. } => {
            collector.reg_def(rd);
            collector.reg_use(rs);
            collector.reg_use(rt);
        }
        Inst::AluRRI { rd, rs, .. } => {
            collector.reg_def(rd);
            collector.reg_use(rs);
        }
        Inst::LoadImm { rd, .. } => {
            collector.reg_def(rd);
        }
        Inst::Load { rd, mem, .. } => {
            collector.reg_def(rd);
            mem.get_operands(collector);
        }
        Inst::Store { mem, src, .. } => {
            mem.get_operands(collector);
            collector.reg_use(src);
        }
        Inst::CmpRR { rd, rs, rt, .. } => {
            collector.reg_def(rd);
            collector.reg_use(rs);
            collector.reg_use(rt);
        }
        Inst::CmpRI { rd, rs, .. } => {
            collector.reg_def(rd);
            collector.reg_use(rs);
        }
        Inst::CondBr { pred, .. } => {
            // Only `pred` is a register operand; the labels are not.
            collector.reg_use(pred);
        }
        Inst::Jump { .. } => {}
        Inst::Call { info } => {
            let CallInfo { uses, defs, .. } = &mut **info;
            for CallArgPair { vreg, preg } in uses {
                collector.reg_fixed_use(vreg, *preg);
            }
            for CallRetPair { vreg, location } in defs {
                match location {
                    RetLocation::Reg(preg, ..) => collector.reg_fixed_def(vreg, *preg),
                    RetLocation::Stack(..) => collector.any_def(vreg),
                }
            }
            collector.reg_clobbers(info.clobbers);
            if let Some(try_call_info) = &mut info.try_call_info {
                try_call_info.collect_operands(collector);
            }
        }
        Inst::CallInd { info } => {
            let CallInfo {
                dest, uses, defs, ..
            } = &mut **info;
            collector.reg_use(dest);
            for CallArgPair { vreg, preg } in uses {
                collector.reg_fixed_use(vreg, *preg);
            }
            for CallRetPair { vreg, location } in defs {
                match location {
                    RetLocation::Reg(preg, ..) => collector.reg_fixed_def(vreg, *preg),
                    RetLocation::Stack(..) => collector.any_def(vreg),
                }
            }
            collector.reg_clobbers(info.clobbers);
            if let Some(try_call_info) = &mut info.try_call_info {
                try_call_info.collect_operands(collector);
            }
        }
        Inst::Ret => {}
        Inst::Mov { rd, rm, .. } => {
            collector.reg_def(rd);
            collector.reg_use(rm);
        }
        Inst::Extend { rd, rn, .. } => {
            collector.reg_def(rd);
            collector.reg_use(rn);
        }
        Inst::LoadAddr { rd, mem } => {
            collector.reg_def(rd);
            mem.get_operands(collector);
        }
        Inst::Args { args } => {
            for ArgPair { vreg, preg } in args {
                collector.reg_fixed_def(vreg, *preg);
            }
        }
        Inst::Rets { rets } => {
            for RetPair { vreg, preg } in rets {
                collector.reg_fixed_use(vreg, *preg);
            }
        }
        Inst::DummyUse { reg } => {
            collector.reg_use(reg);
        }
        Inst::Udf { .. } => {}
        Inst::Unwind { .. } => {}
        Inst::VirtualSPOffsetAdj { .. } => {}
        Inst::ReturnCall { info } => {
            for CallArgPair { vreg, preg } in &mut info.uses {
                collector.reg_fixed_use(vreg, *preg);
            }
        }
        Inst::ReturnCallInd { info } => {
            collector.reg_use(&mut info.dest);
            for CallArgPair { vreg, preg } in &mut info.uses {
                collector.reg_fixed_use(vreg, *preg);
            }
        }
        Inst::BrTable { ridx, targets } => {
            collector.reg_use(ridx);
            // targets is a Vec of labels, no register operands.
            let _ = targets;
        }
        Inst::PredToGpr { rd, ps } => {
            collector.reg_def(rd);
            collector.reg_use(ps);
        }
        Inst::GprToPred { rd, rs } => {
            collector.reg_def(rd);
            collector.reg_use(rs);
        }
        Inst::TrapIf { rs, rt, .. } => {
            collector.reg_use(rs);
            collector.reg_use(rt);
        }
        Inst::LoadInlineConst { rd, .. } => {
            collector.reg_def(rd);
        }
        Inst::BitNot { rd, rs } => {
            collector.reg_def(rd);
            collector.reg_use(rs);
        }
        Inst::Neg { rd, rs } => {
            collector.reg_def(rd);
            collector.reg_use(rs);
        }
        Inst::MovFromPReg { rd, .. } => {
            collector.reg_def(rd);
        }
        Inst::Clz { rd, rs }
        | Inst::Ctz { rd, rs }
        | Inst::Popcnt { rd, rs }
        | Inst::Brev { rd, rs }
        | Inst::Bswap { rd, rs } => {
            collector.reg_def(rd);
            collector.reg_use(rs);
        }
        Inst::Mpy64 {
            rd_lo,
            rd_hi,
            rs,
            rt,
            ..
        } => {
            // Code-review fix (item #5): the emission sequence for this
            // instruction (see `emit.rs`) reads `rs`/`rt` twice (once for
            // the low-word `Mul`, again for the upper-word `mpy_up`/
            // `mpyu_up`), so if `rd_lo`/`rd_hi` were allowed to alias `rs`/
            // `rt` (as plain `reg_def` would permit), the first write would
            // clobber an input before the second read of it. `reg_early_def`
            // guarantees regalloc never assigns `rd_lo`/`rd_hi` the same
            // physical register as any `reg_use` input.
            collector.reg_early_def(rd_lo);
            collector.reg_early_def(rd_hi);
            collector.reg_use(rs);
            collector.reg_use(rt);
        }
        Inst::SfAlu { rd, rs, rt, .. } => {
            collector.reg_def(rd);
            collector.reg_use(rs);
            collector.reg_use(rt);
        }
        Inst::SfCmp { rd, rs, rt, .. } => {
            collector.reg_def(rd);
            collector.reg_use(rs);
            collector.reg_use(rt);
        }
        Inst::SfConvert { rd, rs, .. } => {
            collector.reg_def(rd);
            collector.reg_use(rs);
        }
        Inst::Udiv32 {
            rd_quot,
            rd_rem,
            rs_num,
            rt_denom,
            tmp1,
            tmp2,
            tmp3,
            tmp4,
        } => {
            collector.reg_def(rd_quot);
            collector.reg_def(rd_rem);
            collector.reg_use(rs_num);
            collector.reg_use(rt_denom);
            collector.reg_early_def(tmp1);
            collector.reg_early_def(tmp2);
            collector.reg_early_def(tmp3);
            collector.reg_early_def(tmp4);
        }
        Inst::DfAlu {
            rd_lo,
            rd_hi,
            rs_lo,
            rs_hi,
            rt_lo,
            rt_hi,
            ..
        } => {
            // Pin to fixed register pairs: source1 = R7:R6, source2 = R9:R8.
            // Result overwrites R7:R6.
            collector.reg_fixed_use(rs_lo, regs::pgpr(6).into());
            collector.reg_fixed_use(rs_hi, regs::pgpr(7).into());
            collector.reg_fixed_use(rt_lo, regs::pgpr(8).into());
            collector.reg_fixed_use(rt_hi, regs::pgpr(9).into());
            collector.reg_fixed_def(rd_lo, regs::pgpr(6).into());
            collector.reg_fixed_def(rd_hi, regs::pgpr(7).into());
            let mut clobbers = PRegSet::empty();
            clobbers.add(regs::pgpr(8));
            clobbers.add(regs::pgpr(9));
            collector.reg_clobbers(clobbers);
        }
        Inst::DfMul {
            rd_lo,
            rd_hi,
            rs_lo,
            rs_hi,
            rt_lo,
            rt_hi,
        } => {
            // Pin sources to fixed pairs; uses R11:R10 as extra temp.
            collector.reg_fixed_use(rs_lo, regs::pgpr(6).into());
            collector.reg_fixed_use(rs_hi, regs::pgpr(7).into());
            collector.reg_fixed_use(rt_lo, regs::pgpr(8).into());
            collector.reg_fixed_use(rt_hi, regs::pgpr(9).into());
            collector.reg_fixed_def(rd_lo, regs::pgpr(6).into());
            collector.reg_fixed_def(rd_hi, regs::pgpr(7).into());
            let mut clobbers = PRegSet::empty();
            clobbers.add(regs::pgpr(8));
            clobbers.add(regs::pgpr(9));
            clobbers.add(regs::pgpr(10));
            clobbers.add(regs::pgpr(11));
            collector.reg_clobbers(clobbers);
        }
        Inst::DfCmp {
            rd,
            rs_lo,
            rs_hi,
            rt_lo,
            rt_hi,
            ..
        } => {
            collector.reg_fixed_use(rs_lo, regs::pgpr(6).into());
            collector.reg_fixed_use(rs_hi, regs::pgpr(7).into());
            collector.reg_fixed_use(rt_lo, regs::pgpr(8).into());
            collector.reg_fixed_use(rt_hi, regs::pgpr(9).into());
            collector.reg_def(rd);
            let mut clobbers = PRegSet::empty();
            clobbers.add(regs::pgpr(6));
            clobbers.add(regs::pgpr(7));
            clobbers.add(regs::pgpr(8));
            clobbers.add(regs::pgpr(9));
            collector.reg_clobbers(clobbers);
        }
        Inst::ConvertGprToPair {
            rd_lo, rd_hi, rs, ..
        } => {
            collector.reg_use(rs);
            collector.reg_fixed_def(rd_lo, regs::pgpr(6).into());
            collector.reg_fixed_def(rd_hi, regs::pgpr(7).into());
        }
        Inst::ConvertPairToGpr {
            rd, rs_lo, rs_hi, ..
        } => {
            collector.reg_fixed_use(rs_lo, regs::pgpr(6).into());
            collector.reg_fixed_use(rs_hi, regs::pgpr(7).into());
            collector.reg_def(rd);
            let mut clobbers = PRegSet::empty();
            clobbers.add(regs::pgpr(6));
            clobbers.add(regs::pgpr(7));
            collector.reg_clobbers(clobbers);
        }
        Inst::ConvertPairToPair {
            rd_lo,
            rd_hi,
            rs_lo,
            rs_hi,
            ..
        } => {
            collector.reg_fixed_use(rs_lo, regs::pgpr(6).into());
            collector.reg_fixed_use(rs_hi, regs::pgpr(7).into());
            collector.reg_fixed_def(rd_lo, regs::pgpr(6).into());
            collector.reg_fixed_def(rd_hi, regs::pgpr(7).into());
        }
        Inst::SfDiv {
            rd,
            rs,
            rt,
            tmp1,
            tmp2,
            tmp3,
            tmp4,
            tmp5,
        } => {
            collector.reg_use(rs);
            collector.reg_use(rt);
            collector.reg_early_def(rd);
            collector.reg_early_def(tmp1);
            collector.reg_early_def(tmp2);
            collector.reg_early_def(tmp3);
            collector.reg_early_def(tmp4);
            collector.reg_early_def(tmp5);
        }
        Inst::SfSqrt {
            rd,
            rs,
            tmp1,
            tmp2,
            tmp3,
            tmp4,
            tmp5,
        } => {
            collector.reg_use(rs);
            collector.reg_early_def(rd);
            collector.reg_early_def(tmp1);
            collector.reg_early_def(tmp2);
            collector.reg_early_def(tmp3);
            collector.reg_early_def(tmp4);
            collector.reg_early_def(tmp5);
        }
        // ---- HVX vector instructions ----
        Inst::VecLoad { dst, mem } => {
            collector.reg_def(dst);
            mem.get_operands(collector);
        }
        Inst::VecStore { src, mem } => {
            collector.reg_use(src);
            mem.get_operands(collector);
        }
        Inst::VecMov { dst, src } => {
            collector.reg_def(dst);
            collector.reg_use(src);
        }
        Inst::VecAluRR {
            dst, src1, src2, ..
        } => {
            collector.reg_def(dst);
            collector.reg_use(src1);
            collector.reg_use(src2);
        }
        Inst::VecBitNot { dst, src } => {
            collector.reg_def(dst);
            collector.reg_use(src);
        }
        Inst::VecSplat { dst, src, .. } => {
            collector.reg_def(dst);
            collector.reg_use(src);
        }
        Inst::VecExtractLane { dst, src, .. } => {
            collector.reg_def(dst);
            collector.reg_use(src);
        }
        Inst::VecExtractLaneDyn { dst, src, byte_off } => {
            collector.reg_def(dst);
            collector.reg_use(src);
            collector.reg_use(byte_off);
        }
        Inst::VecInsertLane {
            dst,
            src_vec,
            src_scalar,
            ..
        } => {
            collector.reg_def(dst);
            collector.reg_use(src_vec);
            collector.reg_use(src_scalar);
        }
        Inst::VecConst { dst, .. } => {
            collector.reg_def(dst);
        }
        Inst::VecBuild4W {
            dst,
            w0,
            w1,
            w2,
            w3,
        } => {
            collector.reg_def(dst);
            collector.reg_use(w0);
            collector.reg_use(w1);
            collector.reg_use(w2);
            collector.reg_use(w3);
        }
        Inst::VecShuffle {
            dst, src1, src2, ..
        } => {
            collector.reg_def(dst);
            collector.reg_use(src1);
            collector.reg_use(src2);
        }
        Inst::VecUnary { dst, src, .. } => {
            collector.reg_def(dst);
            collector.reg_use(src);
        }
        Inst::VecShift { dst, src, amt, .. } => {
            collector.reg_def(dst);
            collector.reg_use(src);
            collector.reg_use(amt);
        }
    }
}

impl MachInst for Inst {
    type LabelUse = LabelUse;
    type ABIMachineSpec = HexagonMachineDeps;

    // Hexagon trap: all zeros is an illegal instruction.
    const TRAP_OPCODE: &'static [u8] = &[0; 4];

    fn gen_dummy_use(reg: Reg) -> Self {
        Inst::DummyUse { reg }
    }

    fn canonical_type_for_rc(rc: RegClass) -> Type {
        match rc {
            RegClass::Int => I32,
            RegClass::Float => F32,
            RegClass::Vector => types::I8X16,
        }
    }

    fn is_safepoint(&self) -> bool {
        matches!(self, Inst::Call { .. } | Inst::CallInd { .. })
    }

    fn get_operands(&mut self, collector: &mut impl OperandVisitor) {
        hexagon_get_operands(self, collector);
    }

    fn is_move(&self) -> Option<(Writable<Reg>, Reg)> {
        match self {
            Inst::Mov { rd, rm, .. } => Some((*rd, *rm)),
            Inst::VecMov { dst, src } => Some((*dst, *src)),
            _ => None,
        }
    }

    fn is_included_in_clobbers(&self) -> bool {
        !matches!(self, Inst::Args { .. })
    }

    fn is_trap(&self) -> bool {
        matches!(self, Inst::Udf { .. })
    }

    fn is_args(&self) -> bool {
        matches!(self, Inst::Args { .. })
    }

    fn call_type(&self) -> CallType {
        match self {
            Inst::Call { .. } | Inst::CallInd { .. } => CallType::Regular,
            Inst::ReturnCall { .. } | Inst::ReturnCallInd { .. } => CallType::TailCall,
            _ => CallType::None,
        }
    }

    fn is_term(&self) -> MachTerminator {
        match self {
            Inst::Jump { .. } => MachTerminator::Branch,
            Inst::CondBr { .. } => MachTerminator::Branch,
            Inst::Rets { .. } => MachTerminator::Ret,
            Inst::BrTable { .. } => MachTerminator::Branch,
            Inst::ReturnCall { .. } | Inst::ReturnCallInd { .. } => MachTerminator::RetCall,
            Inst::Call { info } if info.try_call_info.is_some() => MachTerminator::Branch,
            Inst::CallInd { info } if info.try_call_info.is_some() => MachTerminator::Branch,
            _ => MachTerminator::None,
        }
    }

    fn is_mem_access(&self) -> bool {
        matches!(
            self,
            Inst::Load { .. } | Inst::Store { .. } | Inst::VecLoad { .. } | Inst::VecStore { .. }
        )
    }

    fn gen_move(to_reg: Writable<Reg>, from_reg: Reg, ty: Type) -> Inst {
        if ty.is_vector() {
            Inst::VecMov {
                dst: to_reg,
                src: from_reg,
            }
        } else {
            Inst::Mov {
                rd: to_reg,
                rm: from_reg,
                ty,
            }
        }
    }

    fn gen_nop(preferred_size: usize) -> Inst {
        if preferred_size == 0 {
            return Inst::Nop0;
        }
        assert!(preferred_size >= 4);
        Inst::Nop4
    }

    fn gen_nop_units() -> Vec<Vec<u8>> {
        // Hexagon NOP: 0x7f00c000 in a single-instruction packet.
        vec![vec![0x00, 0xc0, 0x00, 0x7f]]
    }

    fn rc_for_type(ty: Type) -> CodegenResult<(&'static [RegClass], &'static [Type])> {
        match ty {
            I8 => Ok((&[RegClass::Int], &[I8])),
            I16 => Ok((&[RegClass::Int], &[I16])),
            I32 => Ok((&[RegClass::Int], &[I32])),
            F32 => Ok((&[RegClass::Int], &[I32])), // Hexagon doesn't have separate FP regs
            F64 => Ok((&[RegClass::Int, RegClass::Int], &[I32, I32])),
            types::I64 => Ok((&[RegClass::Int, RegClass::Int], &[I32, I32])),
            types::I128 => Ok((
                &[RegClass::Int, RegClass::Int, RegClass::Int, RegClass::Int],
                &[I32, I32, I32, I32],
            )),
            _ if ty.is_vector() && ty.bits() == 128 => {
                // Map wasm v128 (I8X16, I16X8, I32X4, I64X2, F32X4, F64X2)
                // to a single HVX vector register.
                Ok((&[RegClass::Vector], &[types::I8X16]))
            }
            _ => Err(CodegenError::Unsupported(alloc::format!(
                "Unexpected SSA-value type: {ty}"
            ))),
        }
    }

    fn gen_jump(target: MachLabel) -> Inst {
        Inst::Jump { target }
    }

    fn worst_case_size() -> CodeOffset {
        // Worst case: Udiv32 emits ~450 instructions (32 iterations × ~14 each).
        // VecLoad/VecStore emit ~8-12 instructions each.
        // VecConst emits up to ~16 instructions (4 words × up to 4 insns each).
        2048
    }

    fn worst_case_island_growth() -> CodeOffset {
        // Hexagon's LabelUse kinds (Branch21/Jump24) have wide enough range
        // that islands are never required, and instruction emission here
        // does not defer constants or traps into the MachBuffer's pending-
        // island state.
        0
    }

    fn ref_type_regclass(_settings: &settings::Flags) -> RegClass {
        RegClass::Int
    }

    fn function_alignment() -> FunctionAlignment {
        FunctionAlignment {
            minimum: 4,
            preferred: 16,
        }
    }
}
