//! Hexagon ISA: binary code emission.

use crate::ir;
use crate::isa::hexagon::inst::*;
use cranelift_control::ControlPlane;

/// Constant information used during emission.
pub struct EmitInfo {
    #[expect(dead_code, reason = "may be used in the future")]
    isa_flags: super::super::settings::Flags,
}

impl EmitInfo {
    pub(crate) fn new(isa_flags: super::super::settings::Flags) -> Self {
        Self { isa_flags }
    }
}

/// State carried between emissions of a sequence of instructions.
#[derive(Default, Clone, Debug)]
pub struct EmitState {
    user_stack_map: Option<ir::UserStackMap>,
    ctrl_plane: ControlPlane,
    frame_layout: FrameLayout,
}

impl EmitState {
    fn take_stack_map(&mut self) -> Option<ir::UserStackMap> {
        self.user_stack_map.take()
    }
}

impl MachInstEmitState<Inst> for EmitState {
    fn new(
        abi: &Callee<crate::isa::hexagon::abi::HexagonMachineDeps>,
        ctrl_plane: ControlPlane,
    ) -> Self {
        EmitState {
            user_stack_map: None,
            ctrl_plane,
            frame_layout: abi.frame_layout().clone(),
        }
    }

    fn pre_safepoint(&mut self, user_stack_map: Option<ir::UserStackMap>) {
        self.user_stack_map = user_stack_map;
    }

    fn ctrl_plane_mut(&mut self) -> &mut ControlPlane {
        &mut self.ctrl_plane
    }

    fn take_ctrl_plane(self) -> ControlPlane {
        self.ctrl_plane
    }

    fn on_new_block(&mut self) {}

    fn frame_layout(&self) -> &FrameLayout {
        &self.frame_layout
    }
}

pub(crate) fn reg_to_gpr_num(m: Reg) -> u32 {
    u32::from(m.to_real_reg().unwrap().hw_enc() & 31)
}

/// Extract 5-bit HVX vector register number from a Reg (RegClass::Vector).
pub(crate) fn reg_to_vec_num(m: Reg) -> u32 {
    u32::from(m.to_real_reg().unwrap().hw_enc() & 31)
}

/// Hexagon packet parse bits. We emit single-instruction packets for now.
/// Bits [15:14] of the instruction word.
const PARSE_BITS_END: u32 = 0b11 << 14;

/// Wrap a 32-bit instruction word into a single-instruction packet.
/// Sets parse bits to "end of packet" (0b11).
fn packet_single(word: u32) -> u32 {
    // Clear parse bits and set to PACKET_END
    (word & !(0b11 << 14)) | PARSE_BITS_END
}

/// Emit a single 32-bit instruction word (in a single-instruction packet).
fn emit_word(sink: &mut MachBuffer<Inst>, word: u32) {
    sink.put4(packet_single(word).to_le());
}

/// Emit a guaranteed-faulting instruction sequence for `Udf`/`TrapIf`.
///
/// Newly-discovered issue (found while fixing code-review item #3):
/// `Udf`/`TrapIf` previously emitted a lone all-zero word as their "trap"
/// (relying only on `sink.add_trap` for metadata). On real Hexagon
/// hardware that word decodes to an empty/no-op packet, *not* a fault --
/// independently confirmed via both `llvm-objdump -d` and
/// `llvm-mc -disassemble` (both show `{ immext(#0x0) }` / `{ }`), and
/// reproduced live under `qemu-hexagon`: execution fell straight through
/// without raising SIGILL. This meant every explicit trap in this backend
/// (`trap`, `trapz`/`trapnz`, stack-overflow guard, arithmetic-overflow
/// guard, etc.) was a silent no-op on real hardware, independent of the
/// `TrapIf`-specific conditional-branch bug fixed alongside this.
///
/// Hexagon has no dedicated "illegal instruction" opcode the way x86
/// (`ud2`), aarch64 (`udf`), or riscv64 (`unimp`, encoding 0) do. Instead
/// this mirrors upstream LLVM's own lowering of `__builtin_trap()` for this
/// target (confirmed via `hexagon-linux-musl-clang -O2 -S`): a `memd` load
/// from the fixed, guaranteed-unmapped poison address `0xBADDCAFE`. Unlike
/// every other sequence in this file, this is necessarily a *2-word VLIW
/// packet* (`immext` extending the address, then the `memd` consuming it),
/// so the parse bits are set explicitly here rather than via
/// `packet_single` (word 1 = "not end of packet", word 2 = "end of
/// packet"). Golden encoding validated against
/// `hexagon-llvm-mc -mcpu=hexagonv81` and confirmed to actually fault
/// (SIGSEGV) end-to-end under `qemu-hexagon`.
fn emit_trap_word(sink: &mut MachBuffer<Inst>) {
    // { immext(#0xbaddcac0); r27:26 = memd(##0xbaddcafe) }
    sink.put4(0x0bad772bu32.to_le());
    sink.put4(0x49c0c7dau32.to_le());
}

/// Map an `IntCC` to a Hexagon register-register compare op, plus whether
/// the actual trap condition is the *logical negation* of that compare's
/// result.
///
/// Code-review fix (item #6): this used to have a catch-all `_ => CmpOp::Eq`
/// that silently mapped `NotEqual`/`SignedGreaterThanOrEqual`/
/// `SignedLessThanOrEqual`/`UnsignedGreaterThanOrEqual`/
/// `UnsignedLessThanOrEqual` to equality comparisons, with a comment
/// claiming "the caller should handle negation" — but the (sole) caller,
/// `Inst::TrapIf`'s emission, never did. Hexagon's native register-register
/// compare only implements `Eq`/`Gt`/`Gtu`/`Lt`/`Ltu`; the remaining five
/// `IntCC` variants are synthesized here by comparing on the complementary
/// op and returning `invert = true`, so the caller can flip the sense of
/// the resulting predicate instead of silently comparing on the wrong
/// condition. This function is exhaustive over all ten `IntCC` variants
/// (no catch-all), so a new variant would be a compile error rather than a
/// silent miscompilation.
fn intcc_to_cmpop(cc: IntCC) -> (CmpOp, bool) {
    match cc {
        IntCC::Equal => (CmpOp::Eq, false),
        IntCC::NotEqual => (CmpOp::Eq, true),
        IntCC::SignedGreaterThan => (CmpOp::Gt, false),
        IntCC::SignedLessThanOrEqual => (CmpOp::Gt, true),
        IntCC::SignedLessThan => (CmpOp::Lt, false),
        IntCC::SignedGreaterThanOrEqual => (CmpOp::Lt, true),
        IntCC::UnsignedGreaterThan => (CmpOp::Gtu, false),
        IntCC::UnsignedLessThanOrEqual => (CmpOp::Gtu, true),
        IntCC::UnsignedLessThan => (CmpOp::Ltu, false),
        IntCC::UnsignedGreaterThanOrEqual => (CmpOp::Ltu, true),
    }
}

impl MachInstEmit for Inst {
    type State = EmitState;
    type Info = EmitInfo;

    fn emit(&self, sink: &mut MachBuffer<Self>, _info: &Self::Info, state: &mut Self::State) {
        match self {
            Inst::Nop0 => {}
            Inst::Nop4 => {
                // Hexagon NOP encoding: 0x7f00c000 (nop in a packet)
                emit_word(sink, 0x7f00_c000);
            }
            Inst::AluRRR { alu_op, rd, rs, rt } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let rt_enc = reg_to_gpr_num(*rt);
                let word = encode_alu_rrr(*alu_op, rd_enc, rs_enc, rt_enc);
                emit_word(sink, word);
            }
            Inst::AluRRI {
                alu_op,
                rd,
                rs,
                imm,
            } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let word = encode_alu_rri(*alu_op, rd_enc, rs_enc, *imm);
                emit_word(sink, word);
            }
            Inst::LoadImm { rd, imm } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                // `encode_tfri` alone only supports a 16-bit signed
                // immediate; fall back to the multi-instruction sequence
                // (using R27 as a scratch register) for values outside
                // that range instead of silently truncating them.
                let tmp_enc = reg_to_gpr_num(spilltmp_reg2());
                let (w1, w2, w3) = encode_load_imm32_seq(rd_enc, tmp_enc, *imm);
                emit_word(sink, w1);
                if let Some(w) = w2 {
                    emit_word(sink, w);
                }
                if let Some(w) = w3 {
                    emit_word(sink, w);
                }
            }
            Inst::Load { op, rd, mem } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let (base, offset) = resolve_amode(mem, state);
                let base_enc = reg_to_gpr_num(base);
                let word = encode_load(*op, rd_enc, base_enc, offset);
                emit_word(sink, word);
            }
            Inst::Store { op, mem, src } => {
                let src_enc = reg_to_gpr_num(*src);
                let (base, offset) = resolve_amode(mem, state);
                let base_enc = reg_to_gpr_num(base);
                let word = encode_store(*op, src_enc, base_enc, offset);
                emit_word(sink, word);
            }
            Inst::CmpRR { op, rd, rs, rt } => {
                // Code-review fix (item #17): `cmp.xx` writes a predicate
                // register (P0-P3), a register file entirely disjoint from
                // the GPRs regalloc thinks this instruction defines. Compute
                // into the fixed scratch predicate P0, then mux it back into
                // the actual destination GPR, mirroring `SfCmp`/`DfCmp`.
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let rt_enc = reg_to_gpr_num(*rt);
                let cmp_word = encode_cmp_rr(*op, 0, rs_enc, rt_enc);
                emit_word(sink, cmp_word);
                let mux_word = encode_pred_to_gpr(rd_enc, 0);
                emit_word(sink, mux_word);
            }
            Inst::CmpRI { op, rd, rs, imm } => {
                // See `Inst::CmpRR` above (code-review item #17).
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let cmp_word = encode_cmp_ri(*op, 0, rs_enc, *imm);
                emit_word(sink, cmp_word);
                let mux_word = encode_pred_to_gpr(rd_enc, 0);
                emit_word(sink, mux_word);
            }
            Inst::CondBr {
                pred,
                negated,
                taken,
                not_taken,
            } => {
                // Code-review fix (item #17): `pred` is a GPR holding a
                // real 0/1 boolean value (as now actually materialized by
                // `CmpRR`/`CmpRI`/`SfCmp`/`DfCmp`/etc.), not a predicate
                // register index. Hexagon's conditional branch only tests a
                // predicate register, so convert the GPR into the fixed
                // scratch predicate P0 first, then branch on P0.
                let pred_enc = reg_to_gpr_num(*pred);
                let gpr_to_pred_word = encode_gpr_to_pred(0, pred_enc);
                emit_word(sink, gpr_to_pred_word);
                // Emit conditional branch to `taken`.
                let offset = 0i32; // Will be patched by label resolution.
                let word = encode_cond_branch(0, *negated, offset);
                emit_word(sink, word);
                sink.use_label_at_offset(sink.cur_offset() - 4, *taken, LabelUse::Branch21);
                // Emit unconditional jump to `not_taken`.
                let word = encode_jump(0);
                emit_word(sink, word);
                sink.use_label_at_offset(sink.cur_offset() - 4, *not_taken, LabelUse::Jump24);
            }
            Inst::Jump { target } => {
                let word = encode_jump(0);
                emit_word(sink, word);
                sink.use_label_at_offset(sink.cur_offset() - 4, *target, LabelUse::Jump24);
            }
            Inst::Call { info } => {
                let word = encode_call(0);
                emit_word(sink, word);
                sink.add_reloc(crate::binemit::Reloc::HexagonB22PCRel, &info.dest, 0);
                if let Some(s) = state.take_stack_map() {
                    let off = sink.cur_offset();
                    sink.push_user_stack_map(state, off, s);
                }
                sink.add_call_site();
            }
            Inst::CallInd { info } => {
                let rs_enc = reg_to_gpr_num(info.dest);
                let word = encode_callr(rs_enc);
                emit_word(sink, word);
                if let Some(s) = state.take_stack_map() {
                    let off = sink.cur_offset();
                    sink.push_user_stack_map(state, off, s);
                }
                sink.add_call_site();
            }
            Inst::Ret => {
                // jumpr R31
                let word = encode_jumpr(31);
                emit_word(sink, word);
            }
            Inst::Mov { rd, rm, .. } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rm_enc = reg_to_gpr_num(*rm);
                let word = encode_tfr(rd_enc, rm_enc);
                emit_word(sink, word);
            }
            Inst::Extend {
                rd,
                rn,
                signed,
                from_bits,
                ..
            } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rn_enc = reg_to_gpr_num(*rn);
                let word = encode_extend(rd_enc, rn_enc, *signed, *from_bits);
                emit_word(sink, word);
            }
            Inst::LoadAddr { rd, mem } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let (base, offset) = resolve_amode(mem, state);
                let base_enc = reg_to_gpr_num(base);
                let word = encode_add_imm(rd_enc, base_enc, offset);
                emit_word(sink, word);
            }
            Inst::Args { .. } | Inst::Rets { .. } => {
                // Pseudo-instructions, no encoding.
            }
            Inst::DummyUse { .. } => {}
            Inst::Udf { trap_code } => {
                sink.add_trap(*trap_code);
                emit_trap_word(sink);
            }
            Inst::Unwind { inst } => {
                sink.add_unwind(inst.clone());
            }
            Inst::VirtualSPOffsetAdj { .. } => {}
            Inst::ReturnCall { info } => {
                let word = encode_jump(0);
                emit_word(sink, word);
                // This emits a J2_jump (not J2_call) to an external symbol. Validated
                // against `hexagon-llvm-mc -mcpu=hexagonv81`: both `call sym` and
                // `jump sym` use the same 22-bit `fixup_Hexagon_B22_PCREL` fixup, so
                // reusing `HexagonB22PCRel` here is correct. (`LabelUse::Jump24` is a
                // distinct, unrelated mechanism for intra-function local-label patching,
                // not for external-symbol jumps.)
                sink.add_reloc(crate::binemit::Reloc::HexagonB22PCRel, &info.dest, 0);
            }
            Inst::ReturnCallInd { info } => {
                let rs_enc = reg_to_gpr_num(info.dest);
                let word = encode_jumpr(rs_enc);
                emit_word(sink, word);
            }
            Inst::BrTable { ridx, targets } => {
                let ridx_enc = reg_to_gpr_num(*ridx);
                // Emit a series of compare-and-branch pairs:
                // For each table entry i, compare index with i,
                // if equal jump to target[i].
                // Last entry is the default (unconditional jump).
                for (i, target) in targets.iter().enumerate() {
                    if i + 1 < targets.len() {
                        // Compare and conditional branch
                        let cmp_word = encode_cmp_ri(CmpOp::Eq, 0, ridx_enc, i as i32);
                        emit_word(sink, cmp_word);
                        // Conditional branch on P0
                        let br_word = encode_cond_branch(0, false, 0);
                        emit_word(sink, br_word);
                        sink.use_label_at_offset(
                            sink.cur_offset() - 4,
                            *target,
                            LabelUse::Branch21,
                        );
                    } else {
                        // Default: unconditional jump
                        let word = encode_jump(0);
                        emit_word(sink, word);
                        sink.use_label_at_offset(sink.cur_offset() - 4, *target, LabelUse::Jump24);
                    }
                }
            }
            Inst::PredToGpr { rd, ps } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let ps_enc = reg_to_gpr_num(*ps);
                let word = encode_pred_to_gpr(rd_enc, ps_enc);
                emit_word(sink, word);
            }
            Inst::GprToPred { rd, rs } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let word = encode_gpr_to_pred(rd_enc, rs_enc);
                emit_word(sink, word);
            }
            Inst::TrapIf {
                rs,
                rt,
                cc,
                trap_code,
            } => {
                // Code-review fix (item #3): this used to compute the compare
                // into P0 and then trap *unconditionally*, ignoring the
                // predicate entirely. Now we branch around the trap when the
                // condition is false, matching the standard Cranelift
                // "conditional trap" idiom (see e.g. riscv64's `TrapIf`):
                //   cmp.xx P0 = Rs, Rt
                //   if (!P0) jump label_end     ;; (or `if (P0)` -- see below
                //   trap (udf)                  ;;  for the `invert` case)
                // label_end:
                //
                // Also folds in the fix for item #6: `intcc_to_cmpop` now
                // returns whether the true trap condition is the logical
                // negation of the compare it emits (needed for `NotEqual`/
                // `*GreaterThanOrEqual`/`*LessThanOrEqual`, none of which
                // Hexagon's register-register compare implements directly).
                // When `invert` is set, the branch that skips the trap must
                // itself be un-negated (skip when P0 is *true*) rather than
                // negated, since the real condition is `!P0`.
                let rs_enc = reg_to_gpr_num(*rs);
                let rt_enc = reg_to_gpr_num(*rt);
                let (cmp_op, invert) = intcc_to_cmpop(*cc);
                let cmp_word = encode_cmp_rr(cmp_op, 0, rs_enc, rt_enc);
                emit_word(sink, cmp_word);
                let label_end = sink.get_label();
                let br_word = encode_cond_branch(0, /* negated = */ !invert, 0);
                emit_word(sink, br_word);
                sink.use_label_at_offset(sink.cur_offset() - 4, label_end, LabelUse::Branch21);
                sink.add_trap(*trap_code);
                // See `emit_trap_word`'s doc comment: this is a genuinely
                // faulting 2-word sequence, not the previous no-op single
                // zero word. The branch's target offset (`label_end`,
                // above) is patched automatically once bound below, so it
                // correctly accounts for this being 2 words instead of 1.
                emit_trap_word(sink);
                sink.bind_label(label_end, state.ctrl_plane_mut());
            }
            Inst::LoadInlineConst { rd, imm, .. } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let lo = *imm as i32;
                let word = encode_tfri(rd_enc, lo);
                emit_word(sink, word);
            }
            Inst::BitNot { rd, rs } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let word = encode_not(rd_enc, rs_enc);
                emit_word(sink, word);
            }
            Inst::Neg { rd, rs } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let word = encode_neg(rd_enc, rs_enc);
                emit_word(sink, word);
            }
            Inst::MovFromPReg { rd, src } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let src_enc = src.hw_enc() as u32 & 31;
                let word = encode_tfr(rd_enc, src_enc);
                emit_word(sink, word);
            }
            Inst::Clz { rd, rs } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let word = encode_cl0(rd_enc, rs_enc);
                emit_word(sink, word);
            }
            Inst::Ctz { rd, rs } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let word = encode_ct0(rd_enc, rs_enc);
                emit_word(sink, word);
            }
            Inst::Popcnt { rd, rs } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let word = encode_popcount(rd_enc, rs_enc);
                emit_word(sink, word);
            }
            Inst::Brev { rd, rs } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let word = encode_brev(rd_enc, rs_enc);
                emit_word(sink, word);
            }
            Inst::Bswap { rd, rs } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let word = encode_swiz(rd_enc, rs_enc);
                emit_word(sink, word);
            }
            Inst::Mpy64 {
                is_signed,
                rd_lo,
                rd_hi,
                rs,
                rt,
            } => {
                // Rdd = mpy(Rs, Rt) or Rdd = mpyu(Rs, Rt): 32x32->64 multiply.
                // The low 32 bits of the result are bit-for-bit identical for
                // signed and unsigned multiplies, so both cases share the
                // same `result_lo = rs * rt`; only the upper-32 computation
                // differs, via Hexagon's dedicated M2_mpy_up (signed) /
                // M2_mpyu_up (unsigned) instructions, each of which directly
                // computes the upper 32 bits of the respective 32x32->64
                // multiply in one instruction (no manual cross-product
                // decomposition needed).
                //
                // Code-review fix (item #5): this previously emitted an
                // abandoned cross-product multiply sequence (writing into
                // `rd_lo`'s register as scratch) *before* this real
                // computation, which could clobber `rs`/`rt` before they
                // were read here if regalloc happened to assign `rd_lo` the
                // same physical register as `rs`/`rt`. That dead code is
                // deleted outright; additionally, since this real sequence
                // itself still reads `rs`/`rt` twice (once per instruction
                // below), `rd_lo`/`rd_hi`'s operand constraints were changed
                // from `reg_def` to `reg_early_def` (see `mod.rs`) to make
                // regalloc guarantee they never alias `rs`/`rt` in the first
                // place, closing the hazard for good rather than merely by
                // accident of instruction ordering.
                let rs_enc = reg_to_gpr_num(*rs);
                let rt_enc = reg_to_gpr_num(*rt);
                let rd_lo_enc = reg_to_gpr_num(rd_lo.to_reg());
                let rd_hi_enc = reg_to_gpr_num(rd_hi.to_reg());
                // result_lo = rs * rt
                emit_word(sink, encode_alu_rrr(AluOp::Mul, rd_lo_enc, rs_enc, rt_enc));
                if *is_signed {
                    // M2_mpy_up: Rd = mpy(Rs, Rt) (upper 32 of signed 32x32->64).
                    // Encoding: 1110 1101 000 sssss PP ttttt 001 ddddd
                    let mpy_up = 0xED000000 | (rs_enc << 16) | (rt_enc << 8) | (1 << 5) | rd_hi_enc;
                    emit_word(sink, mpy_up);
                } else {
                    // M2_mpyu_up: Rd = mpyu(Rs, Rt) (upper 32 of unsigned 32x32->64).
                    // Encoding: 1110 1101 010 sssss PP ttttt 001 ddddd
                    let mpyu_up =
                        0xED400000 | (rs_enc << 16) | (rt_enc << 8) | (1 << 5) | rd_hi_enc;
                    emit_word(sink, mpyu_up);
                }
            }
            Inst::SfAlu { op, rd, rs, rt } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let rt_enc = reg_to_gpr_num(*rt);
                let word = encode_sf_alu(*op, rd_enc, rs_enc, rt_enc);
                emit_word(sink, word);
            }
            Inst::SfCmp { op, rd, rs, rt } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let rt_enc = reg_to_gpr_num(*rt);
                // Emit float compare to predicate P0.
                let cmp_word = encode_sf_cmp(*op, 0, rs_enc, rt_enc);
                emit_word(sink, cmp_word);
                // Convert predicate to GPR: Rd = mux(P0, #1, #0).
                let mux_word = encode_pred_to_gpr(rd_enc, 0);
                emit_word(sink, mux_word);
            }
            Inst::SfConvert { op, rd, rs } => {
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let word = encode_sf_convert(*op, rd_enc, rs_enc);
                emit_word(sink, word);
            }
            Inst::DfAlu { op, .. } => {
                // Sources are in R7:R6 (pair 3) and R9:R8 (pair 4).
                // Result goes to R7:R6 (pair 3).
                let pair_src1: u32 = 3; // D3 = R7:R6
                let pair_src2: u32 = 4; // D4 = R9:R8
                let pair_dst: u32 = 3; // D3 = R7:R6
                let word = encode_df_alu(*op, pair_dst, pair_src1, pair_src2);
                emit_word(sink, word);
            }
            Inst::DfMul { .. } => {
                // dfmpy sequence: Rdd = dfmpyfix(Rss, Rtt); Rdd = dfmpyll...; +=dfmpylh; +=dfmpyhh
                // Source 1: D3 = R7:R6, Source 2: D4 = R9:R8
                // Temp: D5 = R11:R10 for dfmpyfix result
                // Result accumulates in D3 = R7:R6
                let s1: u32 = 3; // D3 = R7:R6
                let s2: u32 = 4; // D4 = R9:R8
                let tmp: u32 = 5; // D5 = R11:R10
                let dst: u32 = 3; // D3 = R7:R6

                // 1. D5 = dfmpyfix(D3, D4)
                emit_word(sink, encode_dfmpyfix(tmp, s1, s2));
                // 2. D3 = dfmpyll(D5, D4)
                emit_word(sink, encode_dfmpyll(dst, tmp, s2));
                // 3. D3 += dfmpylh(D5, D4)
                emit_word(sink, encode_dfmpylh(dst, tmp, s2));
                // 4. D3 += dfmpyhh(D5, D4)
                emit_word(sink, encode_dfmpyhh(dst, tmp, s2));
            }
            Inst::DfCmp { op, rd, .. } => {
                // Sources in D3 = R7:R6 and D4 = R9:R8.
                let pair_src1: u32 = 3;
                let pair_src2: u32 = 4;
                let rd_enc = reg_to_gpr_num(rd.to_reg());

                // Emit dfcmp to predicate P0.
                let cmp_word = encode_df_cmp(*op, 0, pair_src1, pair_src2);
                emit_word(sink, cmp_word);
                // Convert P0 to GPR: Rd = mux(P0, #1, #0).
                let mux_word = encode_pred_to_gpr(rd_enc, 0);
                emit_word(sink, mux_word);
            }
            Inst::ConvertGprToPair { op, rs, .. } => {
                // Source is a scalar register, destination is pair D3 (R7:R6).
                let rs_enc = reg_to_gpr_num(*rs);
                let pair_dst: u32 = 3; // D3 = R7:R6
                let word = encode_gpr_to_pair_convert(*op, pair_dst, rs_enc);
                emit_word(sink, word);
            }
            Inst::ConvertPairToGpr { op, rd, .. } => {
                // Source is pair D3 (R7:R6), destination is a scalar register.
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let pair_src: u32 = 3; // D3 = R7:R6
                let word = encode_pair_to_gpr_convert(*op, rd_enc, pair_src);
                emit_word(sink, word);
            }
            Inst::ConvertPairToPair { op, .. } => {
                // Source and destination are both pair D3 (R7:R6).
                let pair: u32 = 3; // D3 = R7:R6
                let word = encode_pair_to_pair_convert(*op, pair, pair);
                emit_word(sink, word);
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
                // Single-precision floating-point division using Newton-Raphson.
                // Rd = Rs / Rt
                //
                // This matches the LLVM Hexagon compiler's division sequence
                // (verified correct on QEMU).
                //
                // Register assignments:
                //   recip (tmp1)  = reciprocal approximation (refined)
                //   fixd  (tmp2)  = sffixupd(num, den)
                //   fixn  (tmp3)  = sffixupn(num, den)
                //   e1    (tmp4)  = error term 1, then reused as ncopy
                //   e2    (tmp5)  = error term 2
                //   rd             = result (accumulated)
                let rd_enc = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let rt_enc = reg_to_gpr_num(*rt);
                let recip = reg_to_gpr_num(tmp1.to_reg());
                let fixd = reg_to_gpr_num(tmp2.to_reg());
                let fixn = reg_to_gpr_num(tmp3.to_reg());
                let e1 = reg_to_gpr_num(tmp4.to_reg());
                let e2 = reg_to_gpr_num(tmp5.to_reg());

                // 1. recip, P0 = sfrecipa(num, den)
                emit_word(sink, encode_sfrecipa(recip, 0, rs_enc, rt_enc));
                // 2. fixd = sffixupd(num, den)
                emit_word(sink, encode_sffixupd(fixd, rs_enc, rt_enc));
                // 3. e1 = 1.0f (load 0x3F80 then shift left by 16)
                emit_word(sink, encode_tfri(e1, 0x3F80));
                emit_word(sink, encode_alu_rri(AluOpImm::Asl, e1, e1, 16));
                // 4. fixn = sffixupn(num, den)
                emit_word(sink, encode_sffixupn(fixn, rs_enc, rt_enc));
                // 5. e2 = 1.0f
                emit_word(sink, encode_tfri(e2, 0x3F80));
                emit_word(sink, encode_alu_rri(AluOpImm::Asl, e2, e2, 16));
                // 6. e1 -= sfmpy(fixd, recip):lib   [e1 = 1.0 - fixd*recip]
                emit_word(sink, encode_sffms_lib(e1, fixd, recip));
                // 7. rd = sign bit of fixn: rd = 1; rd <<= 31; rd = and(fixn, rd)
                emit_word(sink, encode_tfri(rd_enc, 1));
                emit_word(sink, encode_alu_rri(AluOpImm::Asl, rd_enc, rd_enc, 31));
                emit_word(sink, encode_alu_rrr(AluOp::And, rd_enc, fixn, rd_enc));
                // 8. recip += sfmpy(e1, recip):lib   [refine reciprocal]
                emit_word(sink, encode_sffma_lib(recip, e1, recip));
                // 9. e1 = fixn  (reuse e1 register as ncopy, since e1 is now dead)
                emit_word(sink, encode_tfr(e1, fixn));
                // 10. rd += sfmpy(fixn, recip):lib   [initial quotient]
                emit_word(sink, encode_sffma_lib(rd_enc, fixn, recip));
                // 11. e2 -= sfmpy(fixd, recip):lib   [e2 = 1.0 - fixd*recip]
                emit_word(sink, encode_sffms_lib(e2, fixd, recip));
                // 12. e1 -= sfmpy(fixd, rd):lib      [ncopy = fixn - fixd*quotient = residual]
                emit_word(sink, encode_sffms_lib(e1, fixd, rd_enc));
                // 13. recip += sfmpy(e2, recip):lib   [refine reciprocal again]
                emit_word(sink, encode_sffma_lib(recip, e2, recip));
                // 14. rd += sfmpy(e1, recip):lib      [improve quotient]
                emit_word(sink, encode_sffma_lib(rd_enc, e1, recip));
                // 15. fixn -= sfmpy(rd, fixd):lib     [final residual]
                emit_word(sink, encode_sffms_lib(fixn, rd_enc, fixd));
                // 16. rd += sfmpy(fixn, recip, P0):scale  [final correction with scale]
                emit_word(sink, encode_sffma_sc(rd_enc, fixn, recip, 0));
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
                // Single-precision floating-point square root using Newton-Raphson.
                // Rd = sqrt(Rs)
                //
                // This matches the compiler-rt __hexagon_sqrtf implementation
                // from LLVM (3 NR iterations for full precision).
                //
                // Register assignments:
                //   rd    = S  (sqrt result, starts as 0)
                //   tmp1  = H  (half inverse sqrt, starts as 0)
                //   tmp2  = D  (error term)
                //   tmp3  = E  (inverse sqrt estimate / scratch)
                //   tmp4  = HALF (0.5f constant)
                //   tmp5  = R  (sffixupr'd input)
                let s = reg_to_gpr_num(rd.to_reg());
                let rs_enc = reg_to_gpr_num(*rs);
                let h = reg_to_gpr_num(tmp1.to_reg());
                let d = reg_to_gpr_num(tmp2.to_reg());
                let e = reg_to_gpr_num(tmp3.to_reg());
                let half = reg_to_gpr_num(tmp4.to_reg());
                let r = reg_to_gpr_num(tmp5.to_reg());

                // Step 1: Initialize
                // E, P0 = sfinvsqrta(RIN) — initial 1/sqrt approximation
                emit_word(sink, encode_sfinvsqrta(e, 0, rs_enc));
                // R = sffixupr(RIN) — fix up input
                emit_word(sink, encode_sffixupr(r, rs_enc));
                // HALF = 0.5f (0x3F000000 = 0x3F00 << 16)
                emit_word(sink, encode_tfri(half, 0x3F00));
                emit_word(sink, encode_alu_rri(AluOpImm::Asl, half, half, 16));
                // S = 0, H = 0
                emit_word(sink, encode_tfri(s, 0));
                emit_word(sink, encode_tfri(h, 0));

                // Step 2: Initial estimates (VLIW parallel — sequential here)
                // S += sfmpy(E, R):lib     — S0 = E*R ≈ sqrt(X)
                emit_word(sink, encode_sffma_lib(s, e, r));
                // H += sfmpy(E, HALF):lib  — H0 = E*0.5 ≈ 0.5/sqrt(X)
                emit_word(sink, encode_sffma_lib(h, e, half));
                // D = HALF
                emit_word(sink, encode_tfr(d, half));
                // E = R
                emit_word(sink, encode_tfr(e, r));

                // Step 3: First error term
                // D -= sfmpy(S, H):lib     — d0 = 0.5 - S*H
                emit_word(sink, encode_sffms_lib(d, s, h));

                // Step 4: First NR refinement
                // S += sfmpy(S, D):lib     — S1 = S + S*d0
                emit_word(sink, encode_sffma_lib(s, s, d));
                // H += sfmpy(H, D):lib     — H1 = H + H*d0
                emit_word(sink, encode_sffma_lib(h, h, d));
                // D = HALF
                emit_word(sink, encode_tfr(d, half));
                // E = R
                emit_word(sink, encode_tfr(e, r));

                // Step 5: Second error terms
                // D -= sfmpy(S, H):lib     — d1 = 0.5 - S*H
                emit_word(sink, encode_sffms_lib(d, s, h));
                // E -= sfmpy(S, S):lib     — e1 = R - S*S (residual)
                emit_word(sink, encode_sffms_lib(e, s, s));

                // Step 6: Second NR refinement
                // S += sfmpy(H, E):lib     — S2 = S + H*e1
                emit_word(sink, encode_sffma_lib(s, h, e));
                // H += sfmpy(H, D):lib     — H2 = H + H*d1
                emit_word(sink, encode_sffma_lib(h, h, d));
                // E = R (for final residual)
                emit_word(sink, encode_tfr(e, r));

                // Step 7: Final residual
                // E -= sfmpy(S, S):lib     — e2 = R - S*S
                emit_word(sink, encode_sffms_lib(e, s, s));

                // Step 8: Final correction with scale
                // S += sfmpy(H, E, P0):scale — S3 = S + H*e2 (scaled)
                emit_word(sink, encode_sffma_sc(s, h, e, 0));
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
                // Unrolled unsigned 32-bit division using shift-and-subtract.
                // Algorithm: for each bit from MSB to LSB, shift remainder left,
                // insert the bit, and conditionally subtract the divisor.
                let q = reg_to_gpr_num(rd_quot.to_reg());
                let r = reg_to_gpr_num(rd_rem.to_reg());
                let n = reg_to_gpr_num(*rs_num);
                let d = reg_to_gpr_num(*rt_denom);
                let t1 = reg_to_gpr_num(tmp1.to_reg()); // diff / bit extraction
                let t2 = reg_to_gpr_num(tmp2.to_reg()); // lt / gte
                let t3 = reg_to_gpr_num(tmp3.to_reg()); // mask / ~mask
                let t4 = reg_to_gpr_num(tmp4.to_reg()); // masked value

                // Setup: Q = 0, R = 0
                emit_word(sink, encode_tfri(q, 0));
                emit_word(sink, encode_tfri(r, 0));

                // Unrolled loop: 32 iterations (bit 31 down to bit 0)
                for i in (0..32).rev() {
                    // 1. Extract bit i from numerator
                    emit_word(sink, encode_alu_rri(AluOpImm::Lsr, t1, n, i));
                    emit_word(sink, encode_alu_rri(AluOpImm::And, t1, t1, 1));

                    // 2. R = (R << 1) | bit
                    emit_word(sink, encode_alu_rri(AluOpImm::Asl, r, r, 1));
                    emit_word(sink, encode_alu_rrr(AluOp::Or, r, r, t1));

                    // 3. Q <<= 1
                    emit_word(sink, encode_alu_rri(AluOpImm::Asl, q, q, 1));

                    // 4. diff = R - D
                    emit_word(sink, encode_alu_rrr(AluOp::Sub, t1, r, d));

                    // 5. P0 = cmp.ltu(R, D) -> lt in predicate P0
                    emit_word(sink, encode_cmp_rr(CmpOp::Ltu, 0, r, d));

                    // 6. t2 = mux(P0, #1, #0) -> lt as GPR (0 or 1)
                    emit_word(sink, encode_pred_to_gpr(t2, 0));

                    // 7. Branchless select: R = lt ? R : diff
                    // mask = neg(lt)
                    emit_word(sink, encode_neg(t3, t2));
                    // t4 = mask & R (keep R when lt=1)
                    emit_word(sink, encode_alu_rrr(AluOp::And, t4, t3, r));
                    // t3 = ~mask
                    emit_word(sink, encode_not(t3, t3));
                    // t3 = ~mask & diff (keep diff when lt=0)
                    emit_word(sink, encode_alu_rrr(AluOp::And, t3, t3, t1));
                    // R = t4 | t3
                    emit_word(sink, encode_alu_rrr(AluOp::Or, r, t4, t3));

                    // 8. Set quotient bit: gte = !lt, Q |= gte
                    // Hexagon has no Xor-immediate; boolean-not of a 0/1
                    // value is `1 - t2` (reverse-subtract immediate).
                    emit_word(sink, encode_sub_ri(t2, 1, t2));
                    emit_word(sink, encode_alu_rrr(AluOp::Or, q, q, t2));
                }
            }

            // ---- HVX vector instructions ----
            Inst::VecLoad { dst, mem } => {
                // Pseudo-instruction: load 16 bytes (wasm v128) from memory
                // into a vector register using 4 scalar word loads + vinsertwr.
                let (base, offset) = resolve_amode(mem, state);
                let base_enc = reg_to_gpr_num(base);
                // We use R28 (spilltmp) as a scratch GPR for scalar loads.
                let tmp = reg_to_gpr_num(spilltmp_reg());
                let vd = reg_to_vec_num(dst.to_reg());

                // Load word 3 (bytes 12-15) first since vinsertwr shifts right
                emit_word(sink, encode_load(LoadOp::Lw, tmp, base_enc, offset + 12));
                emit_word(sink, encode_vsplat_w(vd, tmp));
                // Load word 2 (bytes 8-11)
                emit_word(sink, encode_load(LoadOp::Lw, tmp, base_enc, offset + 8));
                emit_word(sink, encode_vinsertwr(vd, tmp));
                // Load word 1 (bytes 4-7)
                emit_word(sink, encode_load(LoadOp::Lw, tmp, base_enc, offset + 4));
                emit_word(sink, encode_vinsertwr(vd, tmp));
                // Load word 0 (bytes 0-3)
                emit_word(sink, encode_load(LoadOp::Lw, tmp, base_enc, offset));
                emit_word(sink, encode_vinsertwr(vd, tmp));
            }
            Inst::VecStore { src, mem } => {
                // Pseudo-instruction: store 16 bytes (wasm v128) from vector
                // register to memory using vextractw + 4 scalar word stores.
                let (base, offset) = resolve_amode(mem, state);
                let base_enc = reg_to_gpr_num(base);
                let vu = reg_to_vec_num(*src);
                // Use R28 (spilltmp) as scratch for byte offset, R27 for extracted word.
                let tmp_offset = reg_to_gpr_num(spilltmp_reg());
                let tmp_word = reg_to_gpr_num(spilltmp_reg2());

                // Extract and store word 0 (bytes 0-3)
                emit_word(sink, encode_tfri(tmp_offset, 0));
                emit_word(sink, encode_vextractw(tmp_word, vu, tmp_offset));
                emit_word(sink, encode_store(StoreOp::Sw, tmp_word, base_enc, offset));
                // Extract and store word 1 (bytes 4-7)
                emit_word(sink, encode_tfri(tmp_offset, 4));
                emit_word(sink, encode_vextractw(tmp_word, vu, tmp_offset));
                emit_word(
                    sink,
                    encode_store(StoreOp::Sw, tmp_word, base_enc, offset + 4),
                );
                // Extract and store word 2 (bytes 8-11)
                emit_word(sink, encode_tfri(tmp_offset, 8));
                emit_word(sink, encode_vextractw(tmp_word, vu, tmp_offset));
                emit_word(
                    sink,
                    encode_store(StoreOp::Sw, tmp_word, base_enc, offset + 8),
                );
                // Extract and store word 3 (bytes 12-15)
                emit_word(sink, encode_tfri(tmp_offset, 12));
                emit_word(sink, encode_vextractw(tmp_word, vu, tmp_offset));
                emit_word(
                    sink,
                    encode_store(StoreOp::Sw, tmp_word, base_enc, offset + 12),
                );
            }
            Inst::VecMov { dst, src } => {
                let vd = reg_to_vec_num(dst.to_reg());
                let vu = reg_to_vec_num(*src);
                emit_word(sink, encode_vec_mov(vd, vu));
            }
            Inst::VecAluRR {
                op,
                dst,
                src1,
                src2,
            } => {
                let vd = reg_to_vec_num(dst.to_reg());
                let vu = reg_to_vec_num(*src1);
                let vv = reg_to_vec_num(*src2);
                emit_word(sink, encode_vec_alu_rr(*op, vd, vu, vv));
            }
            Inst::VecBitNot { dst, src } => {
                let vd = reg_to_vec_num(dst.to_reg());
                let vu = reg_to_vec_num(*src);
                emit_word(sink, encode_vec_not(vd, vu));
            }
            Inst::VecSplat { lane_ty, dst, src } => {
                let vd = reg_to_vec_num(dst.to_reg());
                let rt = reg_to_gpr_num(*src);
                match lane_ty {
                    VecLaneType::B => emit_word(sink, encode_vsplat_b(vd, rt)),
                    VecLaneType::H => emit_word(sink, encode_vsplat_h(vd, rt)),
                    VecLaneType::W => emit_word(sink, encode_vsplat_w(vd, rt)),
                }
            }
            Inst::VecExtractLane {
                lane_ty,
                dst,
                src,
                lane,
            } => {
                let rd = reg_to_gpr_num(dst.to_reg());
                let vu = reg_to_vec_num(*src);
                let tmp = reg_to_gpr_num(spilltmp_reg());
                match lane_ty {
                    VecLaneType::W => {
                        // Extract 32-bit word at lane index.
                        let byte_offset = (*lane as u32) * 4;
                        emit_word(sink, encode_tfri(tmp, byte_offset as i32));
                        emit_word(sink, encode_vextractw(rd, vu, tmp));
                    }
                    VecLaneType::H => {
                        // Extract the containing word, then isolate the halfword.
                        let word_index = (*lane as u32) / 2;
                        let sub_lane = (*lane as u32) % 2;
                        let byte_offset = word_index * 4;
                        emit_word(sink, encode_tfri(tmp, byte_offset as i32));
                        emit_word(sink, encode_vextractw(rd, vu, tmp));
                        if sub_lane == 1 {
                            // Shift right by 16 to get the upper halfword.
                            emit_word(sink, encode_alu_rri(AluOpImm::Lsr, rd, rd, 16));
                        }
                        // Zero-extend to 32 bits via the native `zxth`
                        // encoding. Code-review fix (item #4): this was
                        // previously `And rd, rd, 0xFFFF`, but Hexagon's
                        // And-immediate only has a *signed 10-bit* field
                        // (`imm & 0x3FF`), so 0xFFFF truncated to -1
                        // (0x3FF is the all-ones 10-bit pattern, sign
                        // bit set), making the AND a complete no-op and
                        // leaving garbage in the upper 16 bits instead of
                        // zero-extending.
                        emit_word(sink, encode_extend(rd, rd, false, 16));
                    }
                    VecLaneType::B => {
                        // Extract the containing word, then isolate the byte.
                        let word_index = (*lane as u32) / 4;
                        let sub_byte = (*lane as u32) % 4;
                        let byte_offset = word_index * 4;
                        emit_word(sink, encode_tfri(tmp, byte_offset as i32));
                        emit_word(sink, encode_vextractw(rd, vu, tmp));
                        if sub_byte != 0 {
                            let shift_amount = sub_byte * 8;
                            emit_word(
                                sink,
                                encode_alu_rri(AluOpImm::Lsr, rd, rd, shift_amount as i32),
                            );
                        }
                        // Zero-extend to 32 bits: AND with 0xFF.
                        emit_word(sink, encode_alu_rri(AluOpImm::And, rd, rd, 0xFF));
                    }
                }
            }
            Inst::VecExtractLaneDyn { dst, src, byte_off } => {
                // Rd = vextractw(Vu, Rs) where Rs is a dynamic byte offset register.
                let rd = reg_to_gpr_num(dst.to_reg());
                let vu = reg_to_vec_num(*src);
                let rs = reg_to_gpr_num(*byte_off);
                emit_word(sink, encode_vextractw(rd, vu, rs));
            }
            Inst::VecInsertLane {
                lane_ty,
                dst,
                src_vec,
                src_scalar,
                lane,
            } => {
                let vd = reg_to_vec_num(dst.to_reg());
                let vu = reg_to_vec_num(*src_vec);
                let rs = reg_to_gpr_num(*src_scalar);
                let tmp = reg_to_gpr_num(spilltmp_reg());
                let lane = *lane as u32;
                match lane_ty {
                    VecLaneType::W => {
                        // Rebuild the vector with the target word replaced.
                        // Build from word 3 down to word 0 using vsplat_w + vinsertwr.
                        for i in (0..4u32).rev() {
                            if i == lane {
                                if i == 3 {
                                    emit_word(sink, encode_vsplat_w(vd, rs));
                                } else {
                                    emit_word(sink, encode_vinsertwr(vd, rs));
                                }
                            } else {
                                emit_word(sink, encode_tfri(tmp, (i * 4) as i32));
                                emit_word(sink, encode_vextractw(tmp, vu, tmp));
                                if i == 3 {
                                    emit_word(sink, encode_vsplat_w(vd, tmp));
                                } else {
                                    emit_word(sink, encode_vinsertwr(vd, tmp));
                                }
                            }
                        }
                    }
                    VecLaneType::H => {
                        // Insert halfword: extract the containing word, modify it,
                        // rebuild the vector.
                        let word_index = lane / 2;
                        let sub_lane = lane % 2;
                        for i in (0..4u32).rev() {
                            if i == word_index {
                                // Extract word, modify halfword, insert.
                                emit_word(sink, encode_tfri(tmp, (i * 4) as i32));
                                emit_word(sink, encode_vextractw(tmp, vu, tmp));
                                // Insert the scalar's low 16 bits into the target
                                // half-word via Hexagon's `insert` instruction:
                                // Rx = insert(Rs, #width, #offset) sets
                                // Rx.bits[offset+width-1:offset] = Rs.bits[width-1:0],
                                // leaving the rest of Rx unchanged -- so no separate
                                // masking step is needed beforehand (matches the
                                // `VecLaneType::B` case below, which also calls
                                // `encode_insert` directly with no preceding clear).
                                //
                                // Code-review fix (item #4): this previously did an
                                // `And`-immediate to explicitly clear the target bits
                                // first (`-65536` i.e. 0xFFFF0000 for sub_lane==0, or
                                // 0xFFFF for sub_lane==1), but Hexagon's And-immediate
                                // only has a *signed 10-bit* field (`imm & 0x3FF`): for
                                // sub_lane==0 this truncated to 0, zeroing the *entire*
                                // register (destroying the other half-word) instead of
                                // just the target bits; for sub_lane==1 it happened to
                                // truncate to -1 (a no-op AND), which was harmless only
                                // because it's redundant in the first place.
                                if sub_lane == 0 {
                                    emit_word(sink, encode_insert(tmp, rs, 16, 0));
                                } else {
                                    // sub_lane == 1: insert into bits[31:16].
                                    emit_word(sink, encode_insert(tmp, rs, 16, 16));
                                }
                                if i == 3 {
                                    emit_word(sink, encode_vsplat_w(vd, tmp));
                                } else {
                                    emit_word(sink, encode_vinsertwr(vd, tmp));
                                }
                            } else {
                                emit_word(sink, encode_tfri(tmp, (i * 4) as i32));
                                emit_word(sink, encode_vextractw(tmp, vu, tmp));
                                if i == 3 {
                                    emit_word(sink, encode_vsplat_w(vd, tmp));
                                } else {
                                    emit_word(sink, encode_vinsertwr(vd, tmp));
                                }
                            }
                        }
                    }
                    VecLaneType::B => {
                        // Insert byte: extract containing word, modify byte, rebuild.
                        let word_index = lane / 4;
                        let sub_byte = lane % 4;
                        for i in (0..4u32).rev() {
                            if i == word_index {
                                emit_word(sink, encode_tfri(tmp, (i * 4) as i32));
                                emit_word(sink, encode_vextractw(tmp, vu, tmp));
                                // Use Hexagon insert instruction to replace the byte.
                                let bit_offset = sub_byte * 8;
                                emit_word(sink, encode_insert(tmp, rs, 8, bit_offset));
                                if i == 3 {
                                    emit_word(sink, encode_vsplat_w(vd, tmp));
                                } else {
                                    emit_word(sink, encode_vinsertwr(vd, tmp));
                                }
                            } else {
                                emit_word(sink, encode_tfri(tmp, (i * 4) as i32));
                                emit_word(sink, encode_vextractw(tmp, vu, tmp));
                                if i == 3 {
                                    emit_word(sink, encode_vsplat_w(vd, tmp));
                                } else {
                                    emit_word(sink, encode_vinsertwr(vd, tmp));
                                }
                            }
                        }
                    }
                }
            }
            Inst::VecConst { dst, const_data } => {
                // Build a 128-bit constant in a vector register using
                // scalar load sequences + vsplat/vinsertwr.
                let vd = reg_to_vec_num(dst.to_reg());
                let tmp = reg_to_gpr_num(spilltmp_reg());
                let tmp2 = reg_to_gpr_num(spilltmp_reg2());
                let bytes = const_data.to_le_bytes();

                // Helper to emit a 32-bit load sequence
                let emit_load_imm = |sink: &mut MachBuffer<Inst>, val: i32| {
                    let (w1, w2, w3) = encode_load_imm32_seq(tmp, tmp2, val);
                    emit_word(sink, w1);
                    if let Some(w) = w2 {
                        emit_word(sink, w);
                    }
                    if let Some(w) = w3 {
                        emit_word(sink, w);
                    }
                };

                // Load word 3 first (will be at highest position via vsplat)
                let w3 = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as i32;
                emit_load_imm(sink, w3);
                emit_word(sink, encode_vsplat_w(vd, tmp));

                // Load word 2, insert
                let w2 = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as i32;
                emit_load_imm(sink, w2);
                emit_word(sink, encode_vinsertwr(vd, tmp));

                // Load word 1, insert
                let w1_val = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as i32;
                emit_load_imm(sink, w1_val);
                emit_word(sink, encode_vinsertwr(vd, tmp));

                // Load word 0, insert
                let w0 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as i32;
                emit_load_imm(sink, w0);
                emit_word(sink, encode_vinsertwr(vd, tmp));
            }
            Inst::VecBuild4W {
                dst,
                w0,
                w1,
                w2,
                w3,
            } => {
                // Build a vector from 4 scalar words.
                // vsplat(w3) at highest position, then vinsertwr for w2, w1, w0.
                let vd = reg_to_vec_num(dst.to_reg());
                let r3 = reg_to_gpr_num(*w3);
                let r2 = reg_to_gpr_num(*w2);
                let r1 = reg_to_gpr_num(*w1);
                let r0 = reg_to_gpr_num(*w0);
                emit_word(sink, encode_vsplat_w(vd, r3));
                emit_word(sink, encode_vinsertwr(vd, r2));
                emit_word(sink, encode_vinsertwr(vd, r1));
                emit_word(sink, encode_vinsertwr(vd, r0));
            }
            Inst::VecShuffle {
                dst,
                src1,
                src2,
                mask,
            } => {
                // Shuffle bytes from two source vectors using a constant mask.
                // Each byte of mask is an index: 0-15 from src1, 16-31 from src2.
                // Fast path: if all 4 bytes of a result word come from one aligned
                // source word, emit a single vextractw.
                let vd = reg_to_vec_num(dst.to_reg());
                let vu = reg_to_vec_num(*src1);
                let vv = reg_to_vec_num(*src2);
                let tmp = reg_to_gpr_num(spilltmp_reg());
                let mask_bytes: [u8; 16] = mask.to_le_bytes();

                for word_idx in (0..4usize).rev() {
                    let base = word_idx * 4;
                    let b = [
                        mask_bytes[base],
                        mask_bytes[base + 1],
                        mask_bytes[base + 2],
                        mask_bytes[base + 3],
                    ];

                    // Check if all 4 bytes come from one aligned source word.
                    let is_word_copy = b[0] < 32
                        && b[0] % 4 == 0
                        && b[1] == b[0] + 1
                        && b[2] == b[0] + 2
                        && b[3] == b[0] + 3;

                    if is_word_copy {
                        let (src_vec, byte_off) = if b[0] < 16 {
                            (vu, b[0] as i32)
                        } else {
                            (vv, (b[0] - 16) as i32)
                        };
                        emit_word(sink, encode_tfri(tmp, byte_off));
                        emit_word(sink, encode_vextractw(tmp, src_vec, tmp));
                    } else {
                        // General case: extract the last non-zero byte's word as base,
                        // then shift/mask to get the correct byte.
                        // With only one spilltmp, we handle the last byte's word extract.
                        let mut found = false;
                        for &bi in b.iter().rev() {
                            if bi < 32 {
                                let (src_vec, src_byte) = if bi < 16 {
                                    (vu, bi as u32)
                                } else {
                                    (vv, (bi - 16) as u32)
                                };
                                let byte_off = (src_byte / 4) * 4;
                                emit_word(sink, encode_tfri(tmp, byte_off as i32));
                                emit_word(sink, encode_vextractw(tmp, src_vec, tmp));
                                // Shift and mask to get just the needed byte, zero-extended.
                                let sub = src_byte % 4;
                                if sub > 0 {
                                    emit_word(
                                        sink,
                                        encode_alu_rri(AluOpImm::Lsr, tmp, tmp, (sub * 8) as i32),
                                    );
                                }
                                emit_word(sink, encode_alu_rri(AluOpImm::And, tmp, tmp, 0xFF));
                                found = true;
                                break;
                            }
                        }
                        if !found {
                            emit_word(sink, encode_tfri(tmp, 0));
                        }
                    }

                    if word_idx == 3 {
                        emit_word(sink, encode_vsplat_w(vd, tmp));
                    } else {
                        emit_word(sink, encode_vinsertwr(vd, tmp));
                    }
                }
            }
            Inst::VecUnary { op, dst, src } => {
                let vd = reg_to_vec_num(dst.to_reg());
                let vu = reg_to_vec_num(*src);
                match op {
                    VecUnaryOp::AbsB | VecUnaryOp::AbsH | VecUnaryOp::AbsW => {
                        emit_word(sink, encode_vec_unary(*op, vd, vu));
                    }
                    VecUnaryOp::NegB => {
                        // Negate: Vd.b = vsub(Vzero.b, Vu.b)
                        // First splat zero into dst, then vsub(dst, src)
                        let tmp = reg_to_gpr_num(spilltmp_reg());
                        emit_word(sink, encode_tfri(tmp, 0));
                        emit_word(sink, encode_vsplat_b(vd, tmp));
                        emit_word(sink, encode_vec_alu_rr(VecAluOp::SubB, vd, vd, vu));
                    }
                    VecUnaryOp::NegH => {
                        let tmp = reg_to_gpr_num(spilltmp_reg());
                        emit_word(sink, encode_tfri(tmp, 0));
                        emit_word(sink, encode_vsplat_h(vd, tmp));
                        emit_word(sink, encode_vec_alu_rr(VecAluOp::SubH, vd, vd, vu));
                    }
                    VecUnaryOp::NegW => {
                        let tmp = reg_to_gpr_num(spilltmp_reg());
                        emit_word(sink, encode_tfri(tmp, 0));
                        emit_word(sink, encode_vsplat_w(vd, tmp));
                        emit_word(sink, encode_vec_alu_rr(VecAluOp::SubW, vd, vd, vu));
                    }
                }
            }
            Inst::VecShift { op, dst, src, amt } => {
                let vd = reg_to_vec_num(dst.to_reg());
                let vu = reg_to_vec_num(*src);
                let rt = reg_to_gpr_num(*amt);
                emit_word(sink, encode_vec_shift(*op, vd, vu, rt));
            }
        }
    }

    fn pretty_print_inst(&self, _state: &mut Self::State) -> alloc::string::String {
        use alloc::format;
        match self {
            Inst::Nop0 => "nop0".into(),
            Inst::Nop4 => "nop".into(),
            Inst::AluRRR { alu_op, rd, rs, rt } => {
                format!(
                    "{} = {:?}({}, {})",
                    pretty_print_reg(rd.to_reg()),
                    alu_op,
                    pretty_print_reg(*rs),
                    pretty_print_reg(*rt),
                )
            }
            Inst::Mov { rd, rm, .. } => {
                format!(
                    "{} = {}",
                    pretty_print_reg(rd.to_reg()),
                    pretty_print_reg(*rm),
                )
            }
            Inst::Ret => "jumpr r31".into(),
            Inst::VecMov { dst, src } => {
                format!(
                    "{} = {}",
                    pretty_print_reg(dst.to_reg()),
                    pretty_print_reg(*src),
                )
            }
            Inst::VecAluRR {
                op,
                dst,
                src1,
                src2,
            } => {
                format!(
                    "{} = {:?}({}, {})",
                    pretty_print_reg(dst.to_reg()),
                    op,
                    pretty_print_reg(*src1),
                    pretty_print_reg(*src2),
                )
            }
            Inst::VecLoad { dst, mem } => {
                format!("{} = vec_load({:?})", pretty_print_reg(dst.to_reg()), mem,)
            }
            Inst::VecStore { src, mem } => {
                format!("vec_store({:?}, {})", mem, pretty_print_reg(*src),)
            }
            _ => format!("{self:?}"),
        }
    }
}

fn resolve_amode(mem: &AMode, state: &EmitState) -> (Reg, i32) {
    let offset = mem.get_offset_with_state(state);
    let base = mem.get_base_register().unwrap_or(stack_reg());
    (base, offset as i32)
}
