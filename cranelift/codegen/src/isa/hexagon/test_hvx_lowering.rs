//! Tests for Hexagon HVX (vector) instruction lowering.
//!
//! The old version of this file was built entirely around a hand-written
//! `Inst` enum with `VMove`/`VLoad`/`VStore`/`VAdd`/`VSub`/`VMul`/`VAnd`/
//! `VOr`/`VXor`/`VNot`/`VSplat` (with an *immediate* operand)/`VExtract`/
//! `VInsert` variants, a `VectorElementSize` enum (`E8`/`E16`/`E32`/`E64`),
//! and a blanket assumption that every HVX instruction compiles to exactly
//! 4 bytes. None of that matches the current design: HVX ops are now
//! `VecAluRR`/`VecMov`/`VecBitNot`/`VecSplat`/`VecExtractLane(Dyn)`/
//! `VecInsertLane`/`VecUnary`/`VecShift`/`VecLoad`/`VecStore`/`VecConst`
//! (dispatching on `VecLaneType::{B,H,W}` rather than a separate
//! element-size enum, and `VecSplat` takes a scalar *register*, not an
//! immediate), and several of them -- `VecLoad`, `VecStore`, `VecConst`,
//! and parts of `VecExtractLane`/`VecInsertLane`/`VecUnary` -- are
//! pseudo-instructions that expand to multiple real Hexagon words at
//! emission time, not a single 4-byte instruction.

use crate::isa::hexagon::inst::*;
use crate::machinst::{MachBuffer, MachInst, MachInstEmit, Reg, VCodeConstants, Writable};
use alloc::vec::Vec;
use cranelift_control::ControlPlane;
use regalloc2::{OperandKind, RegClass, VReg};

/// Packet-end parse bits (bits{15:14} = 0b11), as applied by `emit_word` to
/// every single-instruction packet.
const PARSE_BITS_END: u32 = 0b11 << 14;

fn rgpr(n: usize) -> Reg {
    Reg::from_real_reg(pgpr(n))
}

fn rvec(n: usize) -> Reg {
    Reg::from_real_reg(pvec(n))
}

fn emit(inst: &Inst) -> Vec<u8> {
    let mut buffer = MachBuffer::new();
    let flags = crate::isa::hexagon::settings::Flags::new(
        &crate::settings::Flags::new(crate::settings::builder()),
        &crate::isa::hexagon::settings::builder(),
    );
    let emit_info = EmitInfo::new(flags);
    let mut state = EmitState::default();
    inst.emit(&mut buffer, &emit_info, &mut state);
    let constants = VCodeConstants::default();
    let mut ctrl_plane = ControlPlane::default();
    buffer.finish(&constants, &mut ctrl_plane).data.to_vec()
}

fn emit_u32(inst: &Inst) -> u32 {
    let bytes = emit(inst);
    assert_eq!(bytes.len(), 4, "expected a single 4-byte instruction");
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[test]
fn test_hvx_golden_encodings() {
    // Golden values from `llvm-mc -arch=hexagon -mcpu=hexagonv67 -mhvx
    // -show-encoding`.

    // v0.b = vadd(v1.b, v2.b)
    assert_eq!(
        emit_u32(&Inst::VecAluRR {
            op: VecAluOp::AddB,
            dst: Writable::from_reg(rvec(0)),
            src1: rvec(1),
            src2: rvec(2),
        }),
        0x1FA2_C1C0,
    );
    // v3 = v1
    assert_eq!(
        emit_u32(&Inst::VecMov {
            dst: Writable::from_reg(rvec(3)),
            src: rvec(1),
        }),
        0x1E03_E1E3,
    );
    // v3 = vnot(v1)
    assert_eq!(
        emit_u32(&Inst::VecBitNot {
            dst: Writable::from_reg(rvec(3)),
            src: rvec(1),
        }),
        0x1E00_C183,
    );
    // v5 = vsplat(r2)
    assert_eq!(
        emit_u32(&Inst::VecSplat {
            lane_ty: VecLaneType::W,
            dst: Writable::from_reg(rvec(5)),
            src: rgpr(2),
        }),
        0x19A2_C025,
    );
    // r4 = vextract(v6, r7)
    assert_eq!(
        emit_u32(&Inst::VecExtractLaneDyn {
            dst: Writable::from_reg(rgpr(4)),
            src: rvec(6),
            byte_off: rgpr(7),
        }),
        0x9207_C624,
    );

    // Sanity-check that the pure encoders agree with the round-trip output
    // (modulo the packet-end parse bits added by `Inst::emit`).
    assert_eq!(
        encode_vec_alu_rr(VecAluOp::AddB, 0, 1, 2) | PARSE_BITS_END,
        0x1FA2_C1C0
    );
    assert_eq!(encode_vec_mov(3, 1) | PARSE_BITS_END, 0x1E03_E1E3);
}

#[test]
fn test_hvx_operand_counts() {
    let vreg = |i: usize| Reg::from_virtual_reg(VReg::new(i, RegClass::Vector));
    let sreg = |i: usize| Reg::from_virtual_reg(VReg::new(i, RegClass::Int));

    let count_operands = |inst: &mut Inst| -> (usize, usize) {
        let mut defs = 0;
        let mut uses = 0;
        inst.get_operands(&mut |_reg: &mut Reg, _constraint, kind, _pos| match kind {
            OperandKind::Def => defs += 1,
            OperandKind::Use => uses += 1,
        });
        (defs, uses)
    };

    // VecAluRR: one def (dst), two uses (src1, src2).
    let mut alu = Inst::VecAluRR {
        op: VecAluOp::AddW,
        dst: Writable::from_reg(vreg(200)),
        src1: vreg(201),
        src2: vreg(202),
    };
    assert_eq!(count_operands(&mut alu), (1, 2));

    // VecMov / VecBitNot / VecSplat: one def, one use.
    let mut mov = Inst::VecMov {
        dst: Writable::from_reg(vreg(210)),
        src: vreg(211),
    };
    assert_eq!(count_operands(&mut mov), (1, 1));

    let mut not = Inst::VecBitNot {
        dst: Writable::from_reg(vreg(212)),
        src: vreg(213),
    };
    assert_eq!(count_operands(&mut not), (1, 1));

    let mut splat = Inst::VecSplat {
        lane_ty: VecLaneType::B,
        dst: Writable::from_reg(vreg(214)),
        src: sreg(215),
    };
    assert_eq!(count_operands(&mut splat), (1, 1));

    // VecShift / VecExtractLaneDyn / VecInsertLane: one def, two uses.
    let mut shift = Inst::VecShift {
        op: VecShiftOp::AsrW,
        dst: Writable::from_reg(vreg(220)),
        src: vreg(221),
        amt: sreg(222),
    };
    assert_eq!(count_operands(&mut shift), (1, 2));

    let mut extract_dyn = Inst::VecExtractLaneDyn {
        dst: Writable::from_reg(sreg(223)),
        src: vreg(224),
        byte_off: sreg(225),
    };
    assert_eq!(count_operands(&mut extract_dyn), (1, 2));

    let mut insert = Inst::VecInsertLane {
        lane_ty: VecLaneType::H,
        dst: Writable::from_reg(vreg(226)),
        src_vec: vreg(227),
        src_scalar: sreg(228),
        lane: 3,
    };
    assert_eq!(count_operands(&mut insert), (1, 2));

    // VecLoad: one def (dst), one use (the base register in `mem`).
    let mut load = Inst::VecLoad {
        dst: Writable::from_reg(vreg(230)),
        mem: AMode::RegOffset(sreg(231), 0),
    };
    assert_eq!(count_operands(&mut load), (1, 1));

    // VecStore: no defs, two uses (the base register in `mem`, and `src`).
    let mut store = Inst::VecStore {
        src: vreg(232),
        mem: AMode::RegOffset(sreg(233), 0),
    };
    assert_eq!(count_operands(&mut store), (0, 2));
}

/// `VecLoad`/`VecStore` are pseudo-instructions that expand to several real
/// Hexagon words (4 scalar loads/stores plus vector splat/insert/extract
/// glue), not a single 4-byte instruction -- unlike the assumption the old
/// version of this test file made.
#[test]
fn test_hvx_load_store_are_multi_word_pseudo_instructions() {
    let load = Inst::VecLoad {
        dst: Writable::from_reg(rvec(0)),
        mem: AMode::RegOffset(rgpr(1), 0),
    };
    // 4 scalar word loads + 1 vsplat + 3 vinsertwr = 8 words.
    assert_eq!(emit(&load).len(), 8 * 4);

    let store = Inst::VecStore {
        src: rvec(0),
        mem: AMode::RegOffset(rgpr(1), 0),
    };
    // 4 * (tfri + vextractw + store) = 12 words.
    assert_eq!(emit(&store).len(), 12 * 4);
}

#[test]
fn test_hvx_instruction_properties() {
    let mov = Inst::VecMov {
        dst: Writable::from_reg(rvec(0)),
        src: rvec(1),
    };
    assert!(mov.is_move().is_some());

    let alu = Inst::VecAluRR {
        op: VecAluOp::AddB,
        dst: Writable::from_reg(rvec(0)),
        src1: rvec(1),
        src2: rvec(2),
    };
    assert!(alu.is_move().is_none());

    let load = Inst::VecLoad {
        dst: Writable::from_reg(rvec(0)),
        mem: AMode::RegOffset(rgpr(1), 0),
    };
    let store = Inst::VecStore {
        src: rvec(0),
        mem: AMode::RegOffset(rgpr(1), 0),
    };
    assert!(load.is_mem_access());
    assert!(store.is_mem_access());
    assert!(!alu.is_mem_access());

    // Wasm v128 types are register-allocated out of a single HVX vector
    // register (RegClass::Vector), unlike I64/F64 which split into pairs of
    // I32 GPRs.
    let (reg_classes, types) = Inst::rc_for_type(crate::ir::types::I8X16).unwrap();
    assert_eq!(reg_classes, &[RegClass::Vector]);
    assert_eq!(types, &[crate::ir::types::I8X16]);
}
