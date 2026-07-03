//! Regression tests for a past arithmetic-encoding defect: `Sub`'s register
//! fields are encoded with `Rt`/`Rs` swapped relative to `Add` (this is a
//! genuine quirk of the Hexagon `A2_sub` encoding, not a bug -- see
//! `encode_alu_rrr`'s doc comment -- but a naive copy-paste from `Add` would
//! silently emit `rs2 - rs1` instead of `rs1 - rs2`). These tests pin the
//! golden encodings (from `llvm-mc -arch=hexagon -mcpu=hexagonv67
//! -show-encoding`) so that a regression to the naive (unswapped) layout
//! would be caught.
//!
//! The other two issues originally covered here -- a `Sub64` multi-
//! instruction operand swap, and a fuzzer libcall dispatch table missing
//! some float libcalls -- don't have equivalents in the current backend:
//! there is no dedicated 64-bit `Sub64` pseudo-instruction (64-bit integer
//! ops are not yet lowered by this backend at all), and the fuzzer libcall
//! dispatch table lives outside `isa::hexagon` entirely.

use crate::isa::hexagon::inst::*;
use crate::machinst::{MachBuffer, MachInstEmit, VCodeConstants, Writable};
use cranelift_control::ControlPlane;

const PARSE_BITS_END: u32 = 0b11 << 14;

fn rreg(n: usize) -> crate::machinst::Reg {
    crate::machinst::Reg::from_real_reg(pgpr(n))
}

fn emit_u32(inst: &Inst) -> u32 {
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
    assert_eq!(bytes.len(), 4, "expected a single 4-byte instruction");
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn alu_rrr(op: AluOp, rd: usize, rs: usize, rt: usize) -> u32 {
    emit_u32(&Inst::AluRRR {
        alu_op: op,
        rd: Writable::from_reg(rreg(rd)),
        rs: rreg(rs),
        rt: rreg(rt),
    })
}

#[test]
fn test_sub_operand_encoding_matches_golden() {
    // r0 = sub(r1,r2); llvm-mc golden: 0xF322_C100.
    assert_eq!(alu_rrr(AluOp::Sub, 0, 1, 2), 0xF322_C100);
    // r5 = sub(r7,r3); llvm-mc golden: 0xF323_C705.
    assert_eq!(alu_rrr(AluOp::Sub, 5, 7, 3), 0xF323_C705);
}

#[test]
fn test_sub_operand_order_is_not_naively_swapped() {
    // A naive (buggy) encoder that placed `rs` at bits{20:16} and `rt` at
    // bits{12:8} -- mirroring `Add`'s layout instead of `Sub`'s actual,
    // swapped layout -- would produce a different word for the same
    // operands. Pin that the real encoder's output differs from that naive
    // computation, and that swapping the two source registers changes the
    // encoded instruction (i.e. the source operands are not being ignored
    // or conflated).
    let naive_rs_rt_layout =
        |rd: u32, rs: u32, rt: u32| (0xF3u32 << 24) | (rs << 16) | (rt << 8) | rd;

    let actual = alu_rrr(AluOp::Sub, 0, 1, 2);
    let naive = naive_rs_rt_layout(0, 1, 2) | PARSE_BITS_END;
    assert_ne!(
        actual, naive,
        "Sub's Rs/Rt fields are swapped relative to Add; a naive Add-style layout must not match"
    );

    let swapped = alu_rrr(AluOp::Sub, 0, 2, 1);
    assert_ne!(
        actual, swapped,
        "swapping the two source registers must change the encoded instruction"
    );
}

#[test]
fn test_arithmetic_instruction_encoding() {
    // Sanity check that basic AluRRR arithmetic ops all encode correctly
    // and don't collide with each other for the same operands.
    for op in [AluOp::Add, AluOp::Sub, AluOp::Mul] {
        let encoded = alu_rrr(op, 0, 1, 2);
        assert_eq!(
            encoded,
            encode_alu_rrr(op, 0, 1, 2) | PARSE_BITS_END,
            "{op:?} should match its pure encoder output"
        );

        let rs_or_rt_nonzero = ((encoded >> 16) & 0x1F) > 0 || ((encoded >> 8) & 0x1F) > 0;
        assert!(
            rs_or_rt_nonzero,
            "{op:?} should have a non-zero operand field"
        );
    }

    // r0=add(r1,r2); llvm-mc golden: 0xF301_C200.
    assert_eq!(alu_rrr(AluOp::Add, 0, 1, 2), 0xF301_C200);
    // r0=mpyi(r1,r2); llvm-mc golden: 0xED01_C200.
    assert_eq!(alu_rrr(AluOp::Mul, 0, 1, 2), 0xED01_C200);
}
