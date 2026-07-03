//! Tests for Hexagon instruction binary encoding.
//!
//! These exercise the pure `encode_*` helpers in `inst::encode` directly
//! (each documented there as validated against `hexagon-llvm-mc`), plus a
//! couple of full `Inst::emit` round trips (which additionally wrap the
//! encoded word in a single-instruction packet, setting the parse bits at
//! word bits{15:14} to `0b11`).

use crate::isa::hexagon::inst::*;
use crate::machinst::{MachBuffer, MachInstEmit, VCodeConstants, Writable};
use alloc::boxed::Box;
use cranelift_control::ControlPlane;

/// Packet-end parse bits (bits{15:14} = 0b11), as applied by `emit_word` to
/// every single-instruction packet.
const PARSE_BITS_END: u32 = 0b11 << 14;

fn rreg(n: usize) -> crate::machinst::Reg {
    crate::machinst::Reg::from_real_reg(pgpr(n))
}

fn wreg(n: usize) -> Writable<crate::machinst::Reg> {
    Writable::from_reg(rreg(n))
}

fn emit_instruction_u32(inst: &Inst) -> u32 {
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
    let bytes = buffer.finish(&constants, &mut ctrl_plane).data.to_vec();
    assert_eq!(bytes.len(), 4);
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[test]
fn test_basic_arithmetic_encoding() {
    // r1 = add(r2,r3); validated against `llvm-mc -arch=hexagon`.
    let add_inst = Inst::AluRRR {
        alu_op: AluOp::Add,
        rd: wreg(1),
        rs: rreg(2),
        rt: rreg(3),
    };
    assert_eq!(
        emit_instruction_u32(&add_inst),
        encode_alu_rrr(AluOp::Add, 1, 2, 3) | PARSE_BITS_END
    );
}

#[test]
fn test_immediate_instruction_encoding() {
    // r5 = add(r10,#42); validated against `llvm-mc -arch=hexagon`.
    let addi_inst = Inst::AluRRI {
        alu_op: AluOpImm::Add,
        rd: wreg(5),
        rs: rreg(10),
        imm: 42,
    };
    assert_eq!(
        emit_instruction_u32(&addi_inst),
        encode_alu_rri(AluOpImm::Add, 5, 10, 42) | PARSE_BITS_END
    );

    // Negative immediate r6 = add(r7,#-1).
    let neg = Inst::AluRRI {
        alu_op: AluOpImm::Add,
        rd: wreg(6),
        rs: rreg(7),
        imm: -1,
    };
    assert_eq!(
        emit_instruction_u32(&neg),
        encode_alu_rri(AluOpImm::Add, 6, 7, -1) | PARSE_BITS_END
    );
}

#[test]
fn test_memory_instruction_encoding() {
    // r7 = memw(r15+#16)
    let load_inst = Inst::Load {
        op: LoadOp::Lw,
        rd: wreg(7),
        mem: AMode::RegOffset(rreg(15), 16),
    };
    assert_eq!(
        emit_instruction_u32(&load_inst),
        encode_load(LoadOp::Lw, 7, 15, 16) | PARSE_BITS_END
    );
}

#[test]
fn test_byte_memory_encoding() {
    // r3 = memub(r8+#25)
    let load_byte_inst = Inst::Load {
        op: LoadOp::Lb,
        rd: wreg(3),
        mem: AMode::RegOffset(rreg(8), 25),
    };
    assert_eq!(
        emit_instruction_u32(&load_byte_inst),
        encode_load(LoadOp::Lb, 3, 8, 25) | PARSE_BITS_END
    );
}

#[test]
fn test_store_instruction_encoding() {
    // memw(r6+#32) = r11
    let store_inst = Inst::Store {
        op: StoreOp::Sw,
        mem: AMode::RegOffset(rreg(6), 32),
        src: rreg(11),
    };
    assert_eq!(
        emit_instruction_u32(&store_inst),
        encode_store(StoreOp::Sw, 11, 6, 32) | PARSE_BITS_END
    );
}

#[test]
fn test_floating_point_encoding() {
    // r9 = sfadd(r13, r14)
    let fadd_inst = Inst::SfAlu {
        op: SfAluOp::Add,
        rd: wreg(9),
        rs: rreg(13),
        rt: rreg(14),
    };
    assert_eq!(
        emit_instruction_u32(&fadd_inst),
        encode_sf_alu(SfAluOp::Add, 9, 13, 14) | PARSE_BITS_END
    );
}

#[test]
fn test_nop_instruction_encoding() {
    assert_eq!(emit_instruction_u32(&Inst::Nop4), 0x7F00_C000);
}

#[test]
fn test_move_instruction_encoding() {
    // r8 = r9
    let move_inst = Inst::Mov {
        rd: wreg(8),
        rm: rreg(9),
        ty: crate::ir::types::I32,
    };
    assert_eq!(
        emit_instruction_u32(&move_inst),
        encode_tfr(8, 9) | PARSE_BITS_END
    );
}

#[test]
fn test_bitwise_operation_encoding() {
    // r2 = and(r5,r7) / or(r5,r7) / xor(r5,r7)
    for op in [AluOp::And, AluOp::Or, AluOp::Xor] {
        let inst = Inst::AluRRR {
            alu_op: op,
            rd: wreg(2),
            rs: rreg(5),
            rt: rreg(7),
        };
        assert_eq!(
            emit_instruction_u32(&inst),
            encode_alu_rrr(op, 2, 5, 7) | PARSE_BITS_END
        );
    }
}

#[test]
fn test_register_encoding_bounds() {
    // Test that all valid register numbers encode correctly as the `rs`
    // operand of a register move.
    for reg_num in 0..32 {
        let inst = Inst::Mov {
            rd: wreg(0),
            rm: rreg(reg_num),
            ty: crate::ir::types::I32,
        };

        let instruction = emit_instruction_u32(&inst);

        // Check that the register number is correctly encoded
        assert_eq!((instruction >> 16) & 0x1F, reg_num as u32);
    }
}

#[test]
fn test_immediate_value_encoding() {
    // A2_addi packs the s16 immediate as bits [8:0] at result<<5 and bits
    // [15:9] at result<<21. Verify the round-trip for the full signed range.
    let test_values = [
        0, 1, -1, 42, -42, 0x7F, -128, 255, 32767, -32768, 1000, -1000,
    ];

    for imm in test_values {
        let instruction = emit_instruction_u32(&Inst::AluRRI {
            alu_op: AluOpImm::Add,
            rd: wreg(1),
            rs: rreg(2),
            imm,
        });

        let low9 = (instruction >> 5) & 0x1FF;
        let high7 = (instruction >> 21) & 0x7F;
        let raw16 = (high7 << 9) | low9;
        let decoded = ((raw16 as i32) << 16) >> 16; // sign-extend 16 bits
        assert_eq!(decoded, imm, "addi imm round-trip failed for {imm}");
    }
}

#[test]
fn test_tfrimm_encoding() {
    // Rd = #s16 (A2_tfrsi), validated against `llvm-mc -arch=hexagon`.
    // This only exercises values that fit in a signed 16-bit immediate,
    // which `Inst::LoadImm` emits as a single `tfri`. For out-of-range
    // values, `Inst::LoadImm` instead emits a multi-instruction sequence
    // (see `test_review_fixes::test_load_imm_large_constants_not_truncated`)
    // rather than truncating the constant to 16 bits.
    for (rd, imm) in [(3, 1337), (2, -1), (5, 32767), (1, -32768)] {
        let inst = Inst::LoadImm { rd: wreg(rd), imm };
        assert_eq!(
            emit_instruction_u32(&inst),
            encode_tfri(rd as u32, imm) | PARSE_BITS_END
        );
    }
}

#[test]
fn test_control_flow_encoding() {
    // Unconditional jump emits the J2_jump placeholder; the offset is patched
    // later by label resolution. Validated against `llvm-mc -arch=hexagon`.
    let mut buffer = MachBuffer::<Inst>::new();
    let label = buffer.get_label();
    buffer.bind_label(label, &mut ControlPlane::default());
    let flags = crate::isa::hexagon::settings::Flags::new(
        &crate::settings::Flags::new(crate::settings::builder()),
        &crate::isa::hexagon::settings::builder(),
    );
    let emit_info = EmitInfo::new(flags);
    let mut state = EmitState::default();
    Inst::Jump { target: label }.emit(&mut buffer, &emit_info, &mut state);
    let constants = VCodeConstants::default();
    let mut ctrl_plane = ControlPlane::default();
    let bytes = buffer.finish(&constants, &mut ctrl_plane).data.to_vec();
    // Jump to the same address (offset 0): base instruction unchanged.
    assert_eq!(
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        encode_jump(0) | PARSE_BITS_END
    );

    // CallInd: validated `callr Rs` encoding.
    let callr = emit_instruction_u32(&Inst::CallInd {
        info: Box::new(crate::machinst::CallInfo::empty(
            rreg(5),
            crate::isa::CallConv::SystemV,
        )),
    });
    assert_eq!(callr, encode_callr(5) | PARSE_BITS_END);
}

#[test]
fn test_compare_encoding() {
    // Integer compares (Eq/Gt/Gtu/Lt/Ltu) write directly to a predicate-class
    // destination via `encode_cmp_rr`; all component encodings validated
    // against `llvm-mc -arch=hexagon`.
    for op in [CmpOp::Eq, CmpOp::Gt, CmpOp::Gtu, CmpOp::Lt, CmpOp::Ltu] {
        let inst = Inst::CmpRR {
            op,
            rd: wreg(0),
            rs: rreg(2),
            rt: rreg(3),
        };
        assert_eq!(
            emit_instruction_u32(&inst),
            encode_cmp_rr(op, 0, 2, 3) | PARSE_BITS_END
        );
    }

    // Float compare (SfCmp) emits `sfcmp.xx(...)` into P0 followed by a
    // predicate-to-GPR transfer materializing 0/1 into `rd`.
    let flt = {
        let mut buffer = MachBuffer::new();
        let flags = crate::isa::hexagon::settings::Flags::new(
            &crate::settings::Flags::new(crate::settings::builder()),
            &crate::isa::hexagon::settings::builder(),
        );
        let emit_info = EmitInfo::new(flags);
        let mut state = EmitState::default();
        Inst::SfCmp {
            op: SfCmpOp::Gt,
            rd: wreg(4),
            rs: rreg(3),
            rt: rreg(2),
        }
        .emit(&mut buffer, &emit_info, &mut state);
        let constants = VCodeConstants::default();
        let mut ctrl_plane = ControlPlane::default();
        buffer.finish(&constants, &mut ctrl_plane).data.to_vec()
    };
    let w0 = u32::from_le_bytes([flt[0], flt[1], flt[2], flt[3]]);
    let w1 = u32::from_le_bytes([flt[4], flt[5], flt[6], flt[7]]);
    assert_eq!(w0, encode_sf_cmp(SfCmpOp::Gt, 0, 3, 2) | PARSE_BITS_END);
    assert_eq!(w1, encode_pred_to_gpr(4, 0) | PARSE_BITS_END);
}

#[test]
fn test_memory_offset_encoding() {
    for offset in [0, 4, 8, 16, 32, 64, 128, 252] {
        let inst = Inst::Load {
            op: LoadOp::Lw,
            rd: wreg(1),
            mem: AMode::RegOffset(rreg(2), offset),
        };

        let instruction = emit_instruction_u32(&inst);
        assert_eq!(
            instruction,
            encode_load(LoadOp::Lw, 1, 2, offset) | PARSE_BITS_END
        );

        // Scaled offset is at bits[12:5] in the LD class encoding.
        let encoded_offset = (instruction >> 5) & 0xFF;
        assert_eq!(encoded_offset, (offset as u32) >> 2);
    }
}
