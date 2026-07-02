//! Regression tests for defects found in code review of the memory encoders.
//!
//! Covered fix:
//!  1. The scalar load/store family (memw/memub/memb/memuh/memh) was
//!     mis-encoded — base register, immediate split and parse bits were all
//!     wrong, so the bytes did not decode as the intended instruction.
//!     Golden values below come from
//!     `llvm-mc -arch=hexagon -mcpu=hexagonv67 -show-encoding`.
//!
//! The other two fixes originally covered here (an 8-bit-immediate VSplat
//! truncation, and HVX register-field conflation in VExtract/VInsert/VFAdd)
//! were specific to instruction variants that no longer exist: HVX vector
//! splat/extract/insert now only ever take scalar-register operands (no
//! immediate-splat form to truncate), and there is no longer a distinct
//! VFAdd/VExtract/VInsert variant with its own independently-fabricated bit
//! layout to conflate.

use crate::isa::hexagon::inst::*;
use crate::machinst::{MachBuffer, MachInstEmit, Reg, VCodeConstants, Writable};
use alloc::vec::Vec;
use cranelift_control::ControlPlane;

/// Packet-end parse bits (bits{15:14} = 0b11), as applied by `emit_word` to
/// every single-instruction packet.
const PARSE_BITS_END: u32 = 0b11 << 14;

fn rreg(n: usize) -> Reg {
    Reg::from_real_reg(pgpr(n))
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
fn test_scalar_load_store_golden_encodings() {
    let mw = |base, offset| AMode::RegOffset(rreg(base), offset);

    // r2 = memw(r3+#8)
    assert_eq!(
        emit_u32(&Inst::Load {
            op: LoadOp::Lw,
            rd: Writable::from_reg(rreg(2)),
            mem: mw(3, 8),
        }),
        0x9183_C042,
    );
    // memw(r3+#8) = r2
    assert_eq!(
        emit_u32(&Inst::Store {
            op: StoreOp::Sw,
            mem: mw(3, 8),
            src: rreg(2),
        }),
        0xA183_C202,
    );
    // r2 = memub(r3+#5)  (zero-extend byte load)
    assert_eq!(
        emit_u32(&Inst::Load {
            op: LoadOp::Lb,
            rd: Writable::from_reg(rreg(2)),
            mem: mw(3, 5),
        }),
        0x9123_C0A2,
    );
    // r2 = memb(r3+#5)  (sign-extend byte load)
    assert_eq!(
        emit_u32(&Inst::Load {
            op: LoadOp::LbSext,
            rd: Writable::from_reg(rreg(2)),
            mem: mw(3, 5),
        }),
        0x9103_C0A2,
    );
    // memb(r3+#5) = r2
    assert_eq!(
        emit_u32(&Inst::Store {
            op: StoreOp::Sb,
            mem: mw(3, 5),
            src: rreg(2),
        }),
        0xA103_C205,
    );
    // r2 = memuh(r3+#6)  (zero-extend halfword load)
    assert_eq!(
        emit_u32(&Inst::Load {
            op: LoadOp::Lh,
            rd: Writable::from_reg(rreg(2)),
            mem: mw(3, 6),
        }),
        0x9163_C062,
    );
    // r2 = memh(r3+#6)  (sign-extend halfword load)
    assert_eq!(
        emit_u32(&Inst::Load {
            op: LoadOp::LhSext,
            rd: Writable::from_reg(rreg(2)),
            mem: mw(3, 6),
        }),
        0x9143_C062,
    );
    // memh(r3+#6) = r2
    assert_eq!(
        emit_u32(&Inst::Store {
            op: StoreOp::Sh,
            mem: mw(3, 6),
            src: rreg(2),
        }),
        0xA143_C203,
    );
}

#[test]
fn test_load_max_offset_immediate_split() {
    // r2 = memw(r3+#1020) — exercises the full 8-bit scaled immediate (255),
    // which is split imm[2:0] at bits[7:5] and imm[7:3] at bits[12:8].
    // llvm-mc golden: 0x9183_DFE2.
    assert_eq!(
        emit_u32(&Inst::Load {
            op: LoadOp::Lw,
            rd: Writable::from_reg(rreg(2)),
            mem: AMode::RegOffset(rreg(3), 1020),
        }),
        0x9183_DFE2,
    );
}

#[test]
fn test_encode_load_matches_golden_directly() {
    // Sanity-check that the pure encoder produces the same bits (module the
    // packet-end parse bits added by `Inst::emit`) as the full round trip
    // above, i.e. these golden values are a property of `encode_load` itself.
    assert_eq!(
        encode_load(LoadOp::Lw, 2, 3, 8) | PARSE_BITS_END,
        0x9183_C042
    );
}
