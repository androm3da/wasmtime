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

/// Regression test for code-review item #1/#2: `hex_load_imm`/`encode_tfri`
/// used to truncate every constant to 16 bits (`encode_tfri` unconditionally
/// masked to `& 0xFFFF`, and `Inst::LoadImm` called it directly with no
/// range check), so e.g. `fneg.f32`'s sign-mask load (`-2147483648`) and
/// `fabs.f32`'s mask load (`2147483647`) were complete no-ops. `Inst::LoadImm`
/// now routes out-of-16-bit-range immediates through
/// `encode_load_imm32_seq` (using R27/`spilltmp_reg2` as a scratch
/// register), which was itself fixed to combine the high/low halves with
/// `insert` (register source, no immediate-width limit) instead of the
/// previously-broken 10-bit-limited `or`-immediate (`AluOpImm::Or` only has
/// a 10-bit signed immediate field, so any `lo16` outside `[-512, 511]` was
/// silently truncated).
///
/// Golden encodings are from `llvm-mc -arch=hexagon -mcpu=hexagonv81
/// -show-encoding`. The full instruction sequences below were additionally
/// hand-assembled and executed end-to-end on real Hexagon semantics via
/// `qemu-hexagon` (userspace emulation), confirming they produce the
/// intended 32-bit register value bit-for-bit (not just that the individual
/// instruction encodings are independently correct):
///   - `-2147483648` (0x80000000) -> 0x80000000
///   - `2147483647` (0x7FFFFFFF) -> 0x7FFFFFFF
///   - `-1698898192` (0x9ABCDEF0, both halves have bit15 set) -> 0x9ABCDEF0
#[test]
fn test_load_imm_large_constants_not_truncated() {
    // fneg.f32 sign mask: -2147483648 (0x80000000). lo16==0, so this takes
    // the 2-instruction "upper 16 bits only" path: tfri(hi) + asl(#16).
    assert_eq!(
        emit(&Inst::LoadImm {
            rd: Writable::from_reg(rreg(2)),
            imm: -2147483648,
        }),
        vec![
            0x02, 0xc0, 0x80, 0x78, // r2 = #-32768
            0x42, 0xd0, 0x02, 0x8c, // r2 = asl(r2,#16)
        ]
    );

    // fabs.f32 mask: 2147483647 (0x7FFFFFFF). Neither half is zero, so this
    // takes the general 3-instruction path: tfri(rd,lo) + tfri(tmp,hi) +
    // insert(rd,tmp,#16,#16), using r27 (spilltmp_reg2) as `tmp`.
    assert_eq!(
        emit(&Inst::LoadImm {
            rd: Writable::from_reg(rreg(2)),
            imm: 2147483647,
        }),
        vec![
            0xe2, 0xff, 0xdf, 0x78, // r2 = #-1        (lo16 = 0xFFFF)
            0xfb, 0xff, 0x5f, 0x78, // r27 = #32767    (hi16 = 0x7FFF)
            0x02, 0xd0, 0x5b, 0x8f, // r2 = insert(r27,#16,#16)
        ]
    );

    // General case where BOTH halves have bit15 set, stressing `tfri`'s
    // sign-extension cancellation on both operands simultaneously.
    assert_eq!(
        emit(&Inst::LoadImm {
            rd: Writable::from_reg(rreg(2)),
            imm: -1698898192, // 0x9ABCDEF0
        }),
        vec![
            0x02, 0xde, 0xcf, 0x78, // r2 = #-8464     (lo16 = 0xDEF0)
            0x9b, 0xd7, 0x8d, 0x78, // r27 = #-25924   (hi16 = 0x9ABC)
            0x02, 0xd0, 0x5b, 0x8f, // r2 = insert(r27,#16,#16)
        ]
    );
}

/// Regression test for code-review items #3 and #6, plus a third,
/// previously-undiscovered bug found while fixing them, all fixed
/// together:
///
///  - #3: `Inst::TrapIf` used to compute a compare into P0 and then
///    unconditionally trap regardless of the result. It now branches over
///    the trap word(s) when the condition is false.
///  - #6: `intcc_to_cmpop` had a silent `_ => CmpOp::Eq` catch-all
///    (mis-mapping `NotEqual` -- the code actually used by `trapnz`/
///    `uadd_overflow_trap` -- to a plain equality comparison, with a
///    comment claiming "the caller should handle negation" that was never
///    true). It now returns whether its emitted compare must be logically
///    inverted, which flows into the branch's `negated` bit.
///  - New: the trap placeholder word itself (`0x0000_0000`) decodes to an
///    empty/no-op packet on real Hexagon hardware, not a fault (confirmed
///    via `llvm-objdump`/`llvm-mc -disassemble` and reproduced live under
///    `qemu-hexagon`), so no explicit trap in this backend ever actually
///    faulted. It's replaced with a 2-word poison-address-load sequence
///    mirroring upstream LLVM's own `__builtin_trap()` lowering for this
///    target (see `emit_trap_word`'s doc comment).
///
/// Golden bytes below are the *resolved* (non-fixup) encodings from
/// `llvm-mc -arch=hexagon -mcpu=hexagonv81 -filetype=obj`, disassembled with
/// `llvm-objdump -d`, for the hand-written equivalents:
///   IntCC::Equal    (invert=false): `{p0=cmp.eq(r0,r1)} {if (!p0) jump +12} {immext(#0xbaddcac0); r27:26=memd(##0xbaddcafe)}`
///   IntCC::NotEqual (invert=true):  `{p0=cmp.eq(r0,r1)} {if (p0)  jump +12} {immext(#0xbaddcac0); r27:26=memd(##0xbaddcafe)}`
/// confirming both the branch polarity and the +12 (skip-the-2-trap-words)
/// offset match real Hexagon encodings bit-for-bit.
#[test]
fn test_trap_if_branches_around_trap() {
    use crate::ir::TrapCode;
    use crate::ir::condcodes::IntCC;

    let seq = |cc| {
        emit(&Inst::TrapIf {
            rs: rreg(0),
            rt: rreg(1),
            cc,
            trap_code: TrapCode::unwrap_user(1),
        })
    };

    // IntCC::Equal: intcc_to_cmpop returns (Eq, invert=false), so the
    // branch that skips the trap is *negated* (taken when P0 is false).
    assert_eq!(
        seq(IntCC::Equal),
        vec![
            0x00, 0xc1, 0x00, 0xf2, // p0 = cmp.eq(r0,r1)
            0x06, 0xc0, 0x20, 0x5c, // if (!p0) jump:nt +12 (over both trap words)
            0x2b, 0x77, 0xad, 0x0b, // immext(#0xbaddcac0)
            0xda, 0xc7, 0xc0, 0x49, // r27:26 = memd(##0xbaddcafe)
        ]
    );

    // IntCC::NotEqual: Hexagon has no native register-register `!=`
    // compare, so this is synthesized as (Eq, invert=true): same `cmp.eq`,
    // but now the skip-branch must be *non*-negated (taken when P0 is
    // true), since the real trap condition is `!P0`.
    assert_eq!(
        seq(IntCC::NotEqual),
        vec![
            0x00, 0xc1, 0x00, 0xf2, // p0 = cmp.eq(r0,r1)
            0x06, 0xc0, 0x00, 0x5c, // if (p0) jump:nt +12 (over both trap words)
            0x2b, 0x77, 0xad, 0x0b, // immext(#0xbaddcac0)
            0xda, 0xc7, 0xc0, 0x49, // r27:26 = memd(##0xbaddcafe)
        ]
    );
}

/// Regression test for code-review item #4: `VecExtractLane`/`VecInsertLane`
/// halfword-lane zero-extend/insert previously used an `And`-immediate with
/// an out-of-range mask (`0xFFFF` or `-65536`/`0xFFFF0000`). Hexagon's
/// And-immediate only has a *signed 10-bit* field (`imm & 0x3FF`), so both
/// masks were silently corrupted: `0xFFFF` truncates to -1 (a no-op AND,
/// leaving the upper bits un-zero-extended), and `-65536` truncates to 0
/// (zeroing the *entire* register instead of just the low half-word).
///
/// Fixed by replacing the extract-side mask with the native `zxth`
/// (zero-extend halfword) instruction, and by simply deleting the
/// insert-side mask entirely: Hexagon's `insert` instruction already
/// implements exactly the needed clear-and-set semantics for its target
/// bit range (`Rx.bits[offset+width-1:offset] = Rs.bits[width-1:0]`,
/// leaving the rest of `Rx` untouched), as already relied upon by the
/// pre-existing, unmodified `VecLaneType::B` insert-lane case just below
/// this one in `emit.rs`, which never masked before calling `insert`.
///
/// Golden bytes below come from `hexagon-llvm-mc -arch=hexagon
/// -mcpu=hexagonv67 -show-encoding` (`zxth`, `insert`, `lsr`) and
/// `-mhvx -show-encoding` (`#imm` load, `vextract`, `vsplat`) for the
/// individual instructions, combined with `packet_single`'s parse-bit
/// convention (bits{15:14} = `0b11` for each single-instruction packet
/// emitted by this backend today).
#[test]
fn test_vec_lane_halfword_ops_not_truncated() {
    use crate::isa::hexagon::inst::regs::hvx_vreg;

    // VecExtractLane, H lane 0 (sub_lane=0, word_index=0): dst=r3, src=v2.
    // No `Lsr` (sub_lane=0), so this exercises only the `zxth` fix.
    assert_eq!(
        emit(&Inst::VecExtractLane {
            lane_ty: VecLaneType::H,
            dst: Writable::from_reg(rreg(3)),
            src: hvx_vreg(2),
            lane: 0,
        }),
        vec![
            0x1c, 0xc0, 0x00, 0x78, // r28 = #0
            0x23, 0xc2, 0x1c, 0x92, // r3 = vextract(v2,r28)
            0x03, 0xc0, 0xc3, 0x70, // r3 = zxth(r3)
        ]
    );

    // VecExtractLane, H lane 1 (sub_lane=1, word_index=0): dst=r2, src=v1.
    // Exercises the `Lsr` (unaffected by this fix) followed by `zxth`.
    assert_eq!(
        emit(&Inst::VecExtractLane {
            lane_ty: VecLaneType::H,
            dst: Writable::from_reg(rreg(2)),
            src: hvx_vreg(1),
            lane: 1,
        }),
        vec![
            0x1c, 0xc0, 0x00, 0x78, // r28 = #0
            0x22, 0xc1, 0x1c, 0x92, // r2 = vextract(v1,r28)
            0x22, 0xd0, 0x02, 0x8c, // r2 = lsr(r2,#16)
            0x02, 0xc0, 0xc2, 0x70, // r2 = zxth(r2)
        ]
    );

    // VecInsertLane, H lane 6 (sub_lane=0, word_index=3): vd=vu=v0, src=r5.
    // word_index==3 is the *first* loop iteration (i counts 3 down to 0),
    // so only the first 4 emitted words need checking to exercise the fix
    // (clear-then-insert collapsed down to a bare `insert`); the remaining
    // 9 words (i=2,1,0) are unrelated boilerplate rebuild-the-vector steps.
    let bytes = emit(&Inst::VecInsertLane {
        lane_ty: VecLaneType::H,
        dst: Writable::from_reg(hvx_vreg(0)),
        src_vec: hvx_vreg(0),
        src_scalar: rreg(5),
        lane: 6,
    });
    assert_eq!(
        &bytes[0..16],
        &[
            0x9c, 0xc1, 0x00, 0x78, // r28 = #12
            0x3c, 0xc0, 0x1c, 0x92, // r28 = vextract(v0,r28)
            0x1c, 0xd0, 0x05, 0x8f, // r28 = insert(r5,#16,#0)
            0x20, 0xc0, 0xbc, 0x19, // v0 = vsplat(r28)
        ][..]
    );

    // VecInsertLane, H lane 7 (sub_lane=1, word_index=3): same setup, but
    // exercises the `insert(..., #16, #16)` (high half-word) path.
    let bytes = emit(&Inst::VecInsertLane {
        lane_ty: VecLaneType::H,
        dst: Writable::from_reg(hvx_vreg(0)),
        src_vec: hvx_vreg(0),
        src_scalar: rreg(5),
        lane: 7,
    });
    assert_eq!(
        &bytes[0..16],
        &[
            0x9c, 0xc1, 0x00, 0x78, // r28 = #12
            0x3c, 0xc0, 0x1c, 0x92, // r28 = vextract(v0,r28)
            0x1c, 0xd0, 0x45, 0x8f, // r28 = insert(r5,#16,#16)
            0x20, 0xc0, 0xbc, 0x19, // v0 = vsplat(r28)
        ][..]
    );
}

/// Regression test for code-review item #5: `Inst::Mpy64` (32x32->64
/// multiply) used to emit an abandoned cross-product-multiply sequence
/// (writing into `rd_lo`'s register as scratch) *before* the real, correct
/// `Mul` + `M2_mpy_up`/`M2_mpyu_up` computation. Since that dead code wrote
/// through `rd_lo` prior to the real sequence reading `rs`/`rt`, and
/// `rd_lo`/`rd_hi` were declared as plain `reg_def` (permitting regalloc to
/// alias them with `rs`/`rt`), it could clobber an input before the real
/// computation read it.
///
/// The dead code is deleted outright, leaving just the two real
/// instructions per branch (`Mul` for the low word, `mpy_up`/`mpyu_up` for
/// the high word). Since this surviving sequence itself still reads
/// `rs`/`rt` twice (once per instruction), `rd_lo`/`rd_hi`'s operand
/// constraints were also changed from `reg_def` to `reg_early_def` in
/// `mod.rs`, so regalloc can no longer assign them the same physical
/// register as `rs`/`rt` in the first place — closing the hazard
/// structurally rather than relying on instruction ordering.
///
/// Golden bytes come from `llvm-mc -arch=hexagon -mcpu=hexagonv67
/// -disassemble`, confirming the (unchanged) `Mul`/`M2_mpy_up`/
/// `M2_mpyu_up` encoding formulas decode as `{ r2 = mpyi(r0,r1) }`,
/// `{ r3 = mpy(r0,r1) }`, and `{ r3 = mpyu(r0,r1) }` respectively.
#[test]
fn test_mpy64_no_dead_code_clobber() {
    // Signed: r3:r2 = mpy(r0, r1).
    assert_eq!(
        emit(&Inst::Mpy64 {
            is_signed: true,
            rd_lo: Writable::from_reg(rreg(2)),
            rd_hi: Writable::from_reg(rreg(3)),
            rs: rreg(0),
            rt: rreg(1),
        }),
        vec![
            0x02, 0xc1, 0x00, 0xed, // r2 = mpyi(r0,r1)
            0x23, 0xc1, 0x00, 0xed, // r3 = mpy(r0,r1)
        ]
    );

    // Unsigned: r3:r2 = mpyu(r0, r1).
    assert_eq!(
        emit(&Inst::Mpy64 {
            is_signed: false,
            rd_lo: Writable::from_reg(rreg(2)),
            rd_hi: Writable::from_reg(rreg(3)),
            rs: rreg(0),
            rt: rreg(1),
        }),
        vec![
            0x02, 0xc1, 0x00, 0xed, // r2 = mpyi(r0,r1)
            0x23, 0xc1, 0x40, 0xed, // r3 = mpyu(r0,r1)
        ]
    );
}

/// Regression test for code-review item #11: `i64x2.imul`'s per-lane
/// high-32-bits computation omitted the `hex_umulhi(x_lo, y_lo)` carry-in
/// term that the (correct) scalar i64 `imul` rule includes at
/// `lower.isle:747`. Each lane's high word was computed as just
/// `x_lo*y_hi + x_hi*y_lo`, silently dropping the carry out of the low-word
/// product `x_lo*y_lo` whenever that 32x32 product overflowed 32 bits --
/// which is the common case for uniformly-random 64-bit lane values (a
/// 200,000-sample check of the pre-fix formula against Python's arbitrary-
/// precision multiply showed a mismatch rate of 100%).
///
/// This test compiles a real `i64x2.imul` through the full lowering
/// pipeline (HVX enabled) and inspects the resulting VCode text for the
/// `hex_umulhi` helper's signature instruction sequence (an `Extend`
/// zero-extending the low 16 bits, immediately followed by a `Lsr #16`
/// extracting the high 16 bits -- `hex_umulhi`'s decomposition of each
/// 32-bit input into halves). `hex_umulhi` is called exactly once per lane
/// (twice total for i64x2), and each call contains exactly 3 such `Extend`
/// instructions (for `a_lo`, `b_lo`, and the carry-propagation `mid_lo`),
/// so the fixed lowering must contain exactly 6 `Extend` instructions;
/// the pre-fix lowering, which never called `hex_umulhi` at all, contained
/// zero.
#[test]
fn test_i64x2_imul_includes_low_word_carry() {
    use crate::Context;
    use crate::cursor::Cursor;
    use crate::ir::{AbiParam, Function, InstBuilder, Signature, UserFuncName, types};
    use crate::isa::CallConv;
    use crate::isa::hexagon;
    use crate::settings::{self, Configurable, Flags};
    use std::str::FromStr;
    use target_lexicon::Triple;

    // Hexagon has no register-based vector return path, so (mirroring
    // `simd.clif`'s convention) the result is written through a pointer
    // argument rather than returned directly.
    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I64X2));
    sig.params.push(AbiParam::new(types::I64X2));

    let mut func = Function::with_name_signature(UserFuncName::testcase("imul_i64x2"), sig);
    let block0 = func.dfg.make_block();
    func.layout.append_block(block0);
    let dst = func.dfg.append_block_param(block0, types::I32);
    let x = func.dfg.append_block_param(block0, types::I64X2);
    let y = func.dfg.append_block_param(block0, types::I64X2);

    let mut pos = crate::cursor::FuncCursor::new(&mut func).at_first_insertion_point(block0);
    let r = pos.ins().imul(x, y);
    pos.ins()
        .store(crate::ir::MemFlagsData::trusted(), r, dst, 0);
    pos.ins().return_(&[]);

    let flag_builder = settings::builder();
    let triple = Triple::from_str("hexagon-unknown-linux-musl").unwrap();
    let mut isa_builder = hexagon::isa_builder(triple.clone());
    isa_builder.enable("has_hvx").unwrap();
    let isa = isa_builder.finish(Flags::new(flag_builder)).unwrap();

    let mut ctx = Context::for_function(func);
    ctx.set_disasm(true);
    let code = ctx
        .compile(&*isa, &mut Default::default())
        .expect("hexagon i64x2 imul compile should succeed");
    let vcode = code.vcode.as_ref().expect("vcode should be recorded");

    let extend_count = vcode.matches("Extend {").count();
    assert_eq!(
        extend_count, 6,
        "expected exactly 6 `Extend` instructions (3 per `hex_umulhi` call, \
         called once per lane for a 2-lane i64x2), got {extend_count}; \
         this means the low-word multiply's high-32-bit carry term is \
         missing from one or both lanes:\n{vcode}"
    );
}
