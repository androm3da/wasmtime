//! Hexagon ISA: binary instruction encoding.
//!
//! Hexagon instructions are 32-bit fixed-width. Instructions are grouped into
//! VLIW packets of 1-4 instructions. For the initial implementation, we emit
//! single-instruction packets (parse bits = 0b11 = end of packet).
//!
//! The parse bits are in bits [15:14] of each instruction word.
//!
//! We encode instructions using the Hexagon V73 encoding format.
//! Reference: Qualcomm Hexagon Programmer's Reference Manual.

use super::{
    AluOp, AluOpImm, CmpOp, DfAluOp, DfCmpOp, GprToPairConvertOp, LoadOp, PairToGprConvertOp,
    PairToPairConvertOp, SfAluOp, SfCmpOp, SfConvertOp, StoreOp, VecAluOp, VecShiftOp, VecUnaryOp,
};

/// Encode an ALU register-register-register instruction.
/// Rd = Op(Rs, Rt)
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`. Each op has an
/// independently-derived field layout (major opcode byte, 3-bit minor field
/// at word bits{23:21}, and for some ops a 3-bit sub-op field at bits{7:5}
/// alongside the usual `rd` at bits{4:0}). Notably `Sub`/`Min`/`Minu` place
/// `Rt` (not `Rs`) at bits{20:16} and `Rs` at bits{13:8} -- real hardware
/// swaps the two source-register field positions for these ops.
pub fn encode_alu_rrr(op: AluOp, rd: u32, rs: u32, rt: u32) -> u32 {
    match op {
        // Rd = add(Rs, Rt)
        AluOp::Add => (0xF3 << 24) | (rs << 16) | (rt << 8) | rd,
        // Rd = sub(Rs, Rt) -- Rt/Rs swapped in the register fields.
        AluOp::Sub => (0xF3 << 24) | (1 << 21) | (rt << 16) | (rs << 8) | rd,
        // Rd = and(Rs, Rt)
        AluOp::And => (0xF1 << 24) | (rs << 16) | (rt << 8) | rd,
        // Rd = or(Rs, Rt)
        AluOp::Or => (0xF1 << 24) | (1 << 21) | (rs << 16) | (rt << 8) | rd,
        // Rd = xor(Rs, Rt)
        AluOp::Xor => (0xF1 << 24) | (3 << 21) | (rs << 16) | (rt << 8) | rd,
        // Rd = asl(Rs, Rt) - shift left
        AluOp::Asl => (0xC6 << 24) | (2 << 21) | (rs << 16) | (rt << 8) | (4 << 5) | rd,
        // Rd = asr(Rs, Rt) - arithmetic shift right
        AluOp::Asr => (0xC6 << 24) | (2 << 21) | (rs << 16) | (rt << 8) | rd,
        // Rd = lsr(Rs, Rt) - logical shift right
        AluOp::Lsr => (0xC6 << 24) | (2 << 21) | (rs << 16) | (rt << 8) | (2 << 5) | rd,
        // Rd = mpyi(Rs, Rt) - multiply
        AluOp::Mul => (0xED << 24) | (rs << 16) | (rt << 8) | rd,
        // Rd = min(Rs, Rt) -- Rt/Rs swapped in the register fields.
        AluOp::Min => (0xD5 << 24) | (5 << 21) | (rt << 16) | (rs << 8) | rd,
        // Rd = max(Rs, Rt)
        AluOp::Max => (0xD5 << 24) | (6 << 21) | (rs << 16) | (rt << 8) | rd,
        // Rd = minu(Rs, Rt) -- Rt/Rs swapped in the register fields.
        AluOp::Minu => (0xD5 << 24) | (5 << 21) | (rt << 16) | (rs << 8) | (4 << 5) | rd,
        // Rd = maxu(Rs, Rt)
        AluOp::Maxu => (0xD5 << 24) | (6 << 21) | (rs << 16) | (rt << 8) | (4 << 5) | rd,
    }
}

/// Encode an ALU register-immediate instruction.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
///
/// `And`/`Or` use a 10-bit signed immediate split across the word as
/// `sign -> bit{21}`, `imm{8:0} -> bits{13:5}` (a naive contiguous
/// `imm10 << 5` shift, as used by the previous implementation, corrupts the
/// parse bits at word bits{15:14} for negative immediates -- the sign bit
/// must be routed to bit{21} instead). There is no native Xor-immediate
/// encoding on Hexagon at all (the assembler rejects `xor(Rs,#imm)`
/// outright), so `AluOpImm` has no `Xor` variant.
///
/// `Asl`/`Asr`/`Lsr` (shift-by-immediate) use a different major opcode
/// (0x8C, not the register-register shift's 0xC6) with the 5-bit shift
/// amount at bits{13:8} and a 3-bit sub-op field at bits{7:5}.
pub fn encode_alu_rri(op: AluOpImm, rd: u32, rs: u32, imm: i32) -> u32 {
    match op {
        // Rd = add(Rs, #s16): 7-bit hi / 9-bit lo split of a 16-bit immediate.
        AluOpImm::Add => {
            let imm_bits = (imm as u32) & 0xFFFF;
            (0xB0 << 24)
                | ((imm_bits >> 9) & 0x7F) << 21
                | (rs << 16)
                | ((imm_bits & 0x1FF) << 5)
                | rd
        }
        AluOpImm::And | AluOpImm::Or => {
            let imm10 = (imm as u32) & 0x3FF;
            let sign = (imm10 >> 9) & 1;
            let lo9 = imm10 & 0x1FF;
            let fixed = match op {
                AluOpImm::And => 0,
                AluOpImm::Or => 4,
                _ => unreachable!(),
            };
            (0x76 << 24) | ((fixed | sign) << 21) | (rs << 16) | (lo9 << 5) | rd
        }
        AluOpImm::Asl | AluOpImm::Asr | AluOpImm::Lsr => {
            let imm5 = (imm as u32) & 0x1F;
            let subop = match op {
                AluOpImm::Asr => 0,
                AluOpImm::Lsr => 1,
                AluOpImm::Asl => 2,
                _ => unreachable!(),
            };
            (0x8C << 24) | (rs << 16) | (imm5 << 8) | (subop << 5) | rd
        }
    }
}

/// Encode `Rd = sub(#s10, Rs)` (reverse-subtract immediate: Rd = imm - Rs).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`. This shares the
/// same 0x76 instruction class as `encode_alu_rri`'s `And`/`Or` forms (fixed
/// minor value 2, same sign/lo9 immediate split). It exists to compute
/// boolean-not of a 0/1 value (`1 - x`) since Hexagon has no native
/// Xor-immediate instruction.
pub fn encode_sub_ri(rd: u32, imm: i32, rs: u32) -> u32 {
    let imm10 = (imm as u32) & 0x3FF;
    let sign = (imm10 >> 9) & 1;
    let lo9 = imm10 & 0x1FF;
    (0x76 << 24) | ((2 | sign) << 21) | (rs << 16) | (lo9 << 5) | rd
}

/// Encode a transfer-immediate instruction: Rd = #s16
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`. The 16-bit
/// immediate splits into a 7-bit hi part and a 9-bit lo part (same as
/// `encode_alu_rri`'s `Add`), but unlike `Add` the hi7 field is not
/// contiguous: its top 2 bits go to word bits{23:22} and its bottom 5 bits
/// to bits{20:16}, with bit{21} always 0 (there is no source register to
/// place there).
pub fn encode_tfri(rd: u32, imm: i32) -> u32 {
    let imm_bits = (imm as u32) & 0xFFFF;
    let hi7 = (imm_bits >> 9) & 0x7F;
    let lo9 = imm_bits & 0x1FF;
    (0x78 << 24) | ((hi7 >> 5) & 0x3) << 22 | ((hi7 & 0x1F) << 16) | (lo9 << 5) | rd
}

/// Encode a register transfer: Rd = Rs
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_tfr(rd: u32, rs: u32) -> u32 {
    // Rd = Rs: ALU32 transfer
    // 0111 0000 011 sssss PP ------ --- ddddd
    (0x70 << 24) | (3 << 21) | (rs << 16) | rd
}

/// Encode a load instruction.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`. The byte `offset`
/// must first be divided by the access size to get a word-scaled offset,
/// which is then treated as a 10-bit two's-complement value: the sign bit
/// selects between the "unsigned-form" major opcode (0x91, used when the
/// scaled offset is non-negative) and the "signed-form" major opcode (0x97,
/// used when negative); the low 9 bits go to word bits{13:5} (a plain
/// contiguous `lo9 << 5`, same style as `encode_alu_rri`'s `Add`). The
/// per-size/signedness minor-opcode field at bits{23:21} does not vary with
/// the offset's sign, only with `op`.
pub fn encode_load(op: LoadOp, rd: u32, base: u32, offset: i32) -> u32 {
    let scale = match op {
        LoadOp::Lw => 4,
        LoadOp::LhSext | LoadOp::Lh => 2,
        LoadOp::LbSext | LoadOp::Lb => 1,
    };
    let minor = match op {
        LoadOp::LbSext => 0,
        LoadOp::Lb => 1,
        LoadOp::LhSext => 2,
        LoadOp::Lh => 3,
        LoadOp::Lw => 4,
    };
    let word_off = offset / scale;
    let imm10 = (word_off as u32) & 0x3FF;
    let sign = (imm10 >> 9) & 1;
    let lo9 = imm10 & 0x1FF;
    let major = 0x91 | (sign * 6);
    (major << 24) | (minor << 21) | (base << 16) | (lo9 << 5) | rd
}

/// Encode a store instruction.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`. Same word-scaled,
/// 10-bit two's-complement offset and sign-selected major opcode (0xA1 /
/// 0xA7) as `encode_load`, but the 9-bit `lo9` field is *not* contiguous
/// here: its high bit goes to word bit{13} and its low 8 bits to bits{7:0},
/// with the source register `Rt` occupying bits{12:8} in between.
pub fn encode_store(op: StoreOp, src: u32, base: u32, offset: i32) -> u32 {
    let scale = match op {
        StoreOp::Sw => 4,
        StoreOp::Sh => 2,
        StoreOp::Sb => 1,
    };
    let minor = match op {
        StoreOp::Sb => 0,
        StoreOp::Sh => 2,
        StoreOp::Sw => 4,
    };
    let word_off = offset / scale;
    let imm10 = (word_off as u32) & 0x3FF;
    let sign = (imm10 >> 9) & 1;
    let lo9 = imm10 & 0x1FF;
    let off_hi = (lo9 >> 8) & 1;
    let off_lo = lo9 & 0xFF;
    let major = 0xA1 | (sign * 6);
    (major << 24) | (minor << 21) | (base << 16) | (off_hi << 13) | (src << 8) | off_lo
}

/// Encode a compare register-register.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`. Hexagon has no
/// native Lt/Ltu register-register compare instruction; the assembler
/// synthesizes `cmp.lt(Rs,Rt)` as `cmp.gt(Rt,Rs)` (and `ltu` as `gtu`) with
/// swapped operands, which we replicate here. The 3-bit minor-opcode field
/// at word bits{23:21} uses the empirically-derived, non-sequential values
/// Eq=0, Gt=2, Gtu=3 (there is no register-register encoding for value 1).
pub fn encode_cmp_rr(op: CmpOp, pd: u32, rs: u32, rt: u32) -> u32 {
    let (minor, rs, rt) = match op {
        CmpOp::Eq => (0, rs, rt),
        CmpOp::Gt => (2, rs, rt),
        CmpOp::Gtu => (3, rs, rt),
        CmpOp::Lt => (2, rt, rs),
        CmpOp::Ltu => (3, rt, rs),
    };
    // Pd = cmp.xx(Rs, Rt)
    0xF200_C000 | (minor << 21) | (rs << 16) | (rt << 8) | (pd & 0x3)
}

/// Encode a compare register-immediate.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`. The 2-bit
/// minor-opcode field at word bits{23:22} uses Eq=0, Gt=1, Gtu=2. Hexagon
/// has no native register-immediate encoding for Lt/Ltu at all (the
/// assembler rejects `cmp.lt(Rs,#imm)` syntax outright); callers needing
/// those must lower via `hex_cmp_rr` with the immediate materialized into a
/// register instead. The 10-bit signed immediate field is split: bits{8:0}
/// -> word bits{13:5}, bit{9} (sign) -> word bit{21}.
pub fn encode_cmp_ri(op: CmpOp, pd: u32, rs: u32, imm: i32) -> u32 {
    let minor = match op {
        CmpOp::Eq => 0,
        CmpOp::Gt => 1,
        CmpOp::Gtu => 2,
        CmpOp::Lt | CmpOp::Ltu => {
            unreachable!("Hexagon has no register-immediate compare encoding for Lt/Ltu")
        }
    };
    let imm10 = (imm as u32) & 0x3FF;
    let imm_lo = imm10 & 0x1FF; // bits{8:0} -> word bits{13:5}
    let imm_hi = (imm10 >> 9) & 0x1; // bit{9} (sign) -> word bit{21}
    0x7500_C000 | (imm_hi << 21) | (minor << 22) | (rs << 16) | (imm_lo << 5) | (pd & 0x3)
}

/// Pack a word-offset into the split field layout used by Hexagon
/// call/jump instructions (Enc_81ac1d).
///
/// The LLVM tablegen defines the byte-offset Ii as:
///   Inst{24:16} = Ii{23:15}   (upper 9 bits)
///   Inst{13:1}  = Ii{14:2}    (lower 13 bits)
///
/// Since `imm = byte_offset >> 2` (word offset), the bit indices shift:
///   Ii{23:15} = imm{21:13}   (9 bits)
///   Ii{14:2}  = imm{12:0}    (13 bits)
///
/// Total: 22 stored bits of word-offset → 24-bit byte range.
fn pack_call_jump_imm(imm: u32) -> u32 {
    let upper = (imm >> 13) & 0x1FF; // imm{21:13} -> 9 bits
    let lower = imm & 0x1FFF; // imm{12:0}  -> 13 bits
    (upper << 16) | (lower << 1)
}

/// Pack a word-offset into the split field layout used by Hexagon
/// conditional branch instructions (Enc_daea09).
///
/// The LLVM tablegen defines the byte-offset Ii as:
///   Inst{23:22} = Ii{16:15}   (upper 2 bits)
///   Inst{20:16} = Ii{14:10}   (next 5 bits)
///   Inst{13}    = Ii{9}       (1 bit)
///   Inst{7:1}   = Ii{8:2}     (lower 7 bits)
///
/// Since `imm = byte_offset >> 2` (word offset), the bit indices shift:
///   Ii{16:15} = imm{14:13}   (2 bits)
///   Ii{14:10} = imm{12:8}    (5 bits)
///   Ii{9}     = imm{7}       (1 bit)
///   Ii{8:2}   = imm{6:0}     (7 bits)
///
/// Total: 15 stored bits of word-offset → 17-bit byte range.
fn pack_cond_branch_imm(imm: u32) -> u32 {
    let b14_13 = (imm >> 13) & 0x3; // imm{14:13} -> 2 bits
    let b12_8 = (imm >> 8) & 0x1F; // imm{12:8}  -> 5 bits
    let b7 = (imm >> 7) & 0x1; // imm{7}     -> 1 bit
    let b6_0 = imm & 0x7F; // imm{6:0}   -> 7 bits
    (b14_13 << 22) | (b12_8 << 16) | (b7 << 13) | (b6_0 << 1)
}

/// Encode a conditional branch.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81` (positive, negative,
/// negated, and non-zero-predicate offsets): the split-field packing in
/// `pack_cond_branch_imm` matches ground truth exactly.
pub fn encode_cond_branch(pred: u32, negated: bool, offset: i32) -> u32 {
    let neg_bit: u32 = if negated { 1 << 21 } else { 0 };
    let imm = ((offset >> 2) as u32) & 0x7FFF; // 15-bit word offset
    // if (Pu) jump:nt #r15:2
    // Inst{31:24} = 0x5C, Inst{21} = negated, Inst{9:8} = pred
    (0x5C << 24) | neg_bit | ((pred & 0x3) << 8) | pack_cond_branch_imm(imm)
}

/// Encode an unconditional jump.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81` (positive and
/// negative offsets): the split-field packing in `pack_call_jump_imm`
/// matches ground truth exactly.
pub fn encode_jump(offset: i32) -> u32 {
    let imm = ((offset >> 2) as u32) & 0x3FFFFF; // 22-bit word offset
    // jump #r22:2  (Inst{31:25} = 0101100, Inst{0} = 0)
    (0x58 << 24) | pack_call_jump_imm(imm)
}

/// Encode a direct call.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81` (positive and
/// negative offsets): shares `pack_call_jump_imm` with `encode_jump` above.
pub fn encode_call(offset: i32) -> u32 {
    let imm = ((offset >> 2) as u32) & 0x3FFFFF; // 22-bit word offset
    // call #r22:2  (Inst{31:25} = 0101101, Inst{0} = 0)
    (0x5A << 24) | pack_call_jump_imm(imm)
}

/// Encode an indirect call through a register.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: `callr Rs` requires
/// a minor-opcode field of 5 at word bits{23:21} (not just the major opcode
/// byte with a zeroed minor field).
pub fn encode_callr(rs: u32) -> u32 {
    // callr Rs
    (0x50 << 24) | (5 << 21) | (rs << 16)
}

/// Encode a jump-register (indirect jump).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: `jumpr Rs` requires
/// a minor-opcode field of 4 at word bits{23:21} (not just the major opcode
/// byte with a zeroed minor field).
pub fn encode_jumpr(rs: u32) -> u32 {
    // jumpr Rs
    (0x52 << 24) | (4 << 21) | (rs << 16)
}

/// Encode a sign/zero extend.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`. `sxtb`/`sxth`/`zxth`
/// are real dedicated instructions in the 0x70 class. `zxtb` has **no**
/// dedicated hardware instruction at all -- the assembler itself rewrites
/// `zxtb(Rs)` as `and(Rs,#255)`, and the previous encoding here
/// (major 0x70, minor 4) was a fabricated bit pattern that decodes as an
/// unrelated (garbage) duplex instruction pair on real hardware.
pub fn encode_extend(rd: u32, rn: u32, signed: bool, from_bits: u8) -> u32 {
    match (signed, from_bits) {
        // Rd = sxtb(Rs) - sign-extend byte
        (true, 8) => (0x70 << 24) | (5 << 21) | (rn << 16) | rd,
        // Rd = sxth(Rs) - sign-extend halfword
        (true, 16) => (0x70 << 24) | (7 << 21) | (rn << 16) | rd,
        // Rd = zxtb(Rs) -- no native instruction; synthesize and(Rs,#255).
        (false, 8) => encode_alu_rri(AluOpImm::And, rd, rn, 0xFF),
        // Rd = zxth(Rs) - zero-extend halfword
        (false, 16) => (0x70 << 24) | (6 << 21) | (rn << 16) | rd,
        _ => {
            // Fallback: just mov
            encode_tfr(rd, rn)
        }
    }
}

/// Encode an add-immediate (for address computation).
///
/// Purely delegates to `encode_alu_rri` (`Add`), already validated against
/// `hexagon-llvm-mc -mcpu=hexagonv81` above.
pub fn encode_add_imm(rd: u32, rs: u32, imm: i32) -> u32 {
    encode_alu_rri(AluOpImm::Add, rd, rs, imm)
}

/// Encode a bitwise NOT.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`. Hexagon has no
/// dedicated NOT instruction; the assembler rewrites `not(Rs)` as
/// `sub(#-1,Rs)` (`~x == -1 - x`), which is exactly `encode_sub_ri`'s
/// instruction class. The previous encoding here omitted the immediate
/// field entirely.
pub fn encode_not(rd: u32, rs: u32) -> u32 {
    encode_sub_ri(rd, -1, rs)
}

/// Encode a negate.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`. Hexagon has no
/// dedicated NEG instruction; the assembler rewrites `neg(Rs)` as
/// `sub(#0,Rs)`, which is exactly `encode_sub_ri`'s instruction class.
pub fn encode_neg(rd: u32, rs: u32) -> u32 {
    encode_sub_ri(rd, 0, rs)
}

/// Encode predicate-to-GPR transfer.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: `Rd = Ps` uses
/// major opcode 0x89 (not 0x73) with a fixed minor field of 2 at word
/// bits{23:21}, and `Ps` occupies bits{20:16} (not bits{23:21}).
pub fn encode_pred_to_gpr(rd: u32, ps: u32) -> u32 {
    (0x89 << 24) | (2 << 21) | ((ps & 0x3) << 16) | rd
}

/// Encode GPR-to-predicate transfer.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: `Pd = Rs` requires
/// a fixed minor field of 2 at word bits{23:21} in addition to the major
/// opcode 0x85 and the `rs`/`pd` fields (which were already correctly
/// placed).
pub fn encode_gpr_to_pred(pd: u32, rs: u32) -> u32 {
    (0x85 << 24) | (2 << 21) | (rs << 16) | (pd & 0x3)
}

/// Encode count leading zeros: Rd = cl0(Rs).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: this S2-class
/// instruction requires minor=0 at bits{23:21} *and* a sub-op field of 5 at
/// bits{7:5}; the previous encoding omitted the sub-op field entirely.
pub fn encode_cl0(rd: u32, rs: u32) -> u32 {
    (0x8C << 24) | (rs << 16) | (5 << 5) | rd
}

/// Encode count trailing zeros: Rd = ct0(Rs).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: minor=2 at
/// bits{23:21}, sub-op=4 at bits{7:5} (previous encoding omitted the sub-op
/// field).
pub fn encode_ct0(rd: u32, rs: u32) -> u32 {
    (0x8C << 24) | (2 << 21) | (rs << 16) | (4 << 5) | rd
}

/// Encode bit reverse: Rd = brev(Rs).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: minor=2 (not 6) at
/// bits{23:21}, sub-op=6 at bits{7:5} (previous encoding used the wrong
/// minor value and omitted the sub-op field).
pub fn encode_brev(rd: u32, rs: u32) -> u32 {
    (0x8C << 24) | (2 << 21) | (rs << 16) | (6 << 5) | rd
}

/// Encode byte swap: Rd = swiz(Rs).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: minor=4 (not 7) at
/// bits{23:21}, sub-op=7 at bits{7:5} (previous encoding used the wrong
/// minor value and omitted the sub-op field).
pub fn encode_swiz(rd: u32, rs: u32) -> u32 {
    (0x8C << 24) | (4 << 21) | (rs << 16) | (7 << 5) | rd
}

/// Encode population count: Rd = popcount(Rss).
/// S-class instruction operating on a 64-bit register pair.
/// For 32-bit input, the caller should zero-extend to a pair.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: real encoding uses
/// major opcode 0x88 (not 0x8E), minor=3 (not 1) at bits{23:21}, and a
/// sub-op field of 3 at bits{7:5} that the previous encoding omitted
/// entirely. The previous encoding did not match any real instruction.
pub fn encode_popcount(rd: u32, rs: u32) -> u32 {
    (0x88 << 24) | (3 << 21) | (rs << 16) | (3 << 5) | rd
}

/// Encode a single-precision float ALU instruction.
/// Format: Rd = sfop(Rs, Rt)
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_sf_alu(op: SfAluOp, rd: u32, rs: u32, rt: u32) -> u32 {
    match op {
        // Rd = sfadd(Rs, Rt): 1110 1011 000 sssss PP 0 ttttt 000 ddddd
        SfAluOp::Add => (0xEB << 24) | (rs << 16) | (rt << 8) | rd,
        // Rd = sfsub(Rs, Rt): 1110 1011 000 sssss PP 0 ttttt 001 ddddd
        SfAluOp::Sub => (0xEB << 24) | (rs << 16) | (rt << 8) | (1 << 5) | rd,
        // Rd = sfmpy(Rs, Rt): 1110 1011 010 sssss PP 0 ttttt 000 ddddd
        SfAluOp::Mul => (0xEB << 24) | (2 << 21) | (rs << 16) | (rt << 8) | rd,
        // Rd = sfmax(Rs, Rt): 1110 1011 100 sssss PP 0 ttttt 000 ddddd
        SfAluOp::Max => (0xEB << 24) | (4 << 21) | (rs << 16) | (rt << 8) | rd,
        // Rd = sfmin(Rs, Rt): 1110 1011 100 sssss PP 0 ttttt 001 ddddd
        SfAluOp::Min => (0xEB << 24) | (4 << 21) | (rs << 16) | (rt << 8) | (1 << 5) | rd,
    }
}

/// Encode a single-precision float compare instruction.
/// Format: Pd = sfcmp.xx(Rs, Rt) — writes predicate, followed by mux to GPR.
/// Returns two instruction words: (cmp_word, mux_word).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_sf_cmp(op: SfCmpOp, pd: u32, rs: u32, rt: u32) -> u32 {
    let minor = match op {
        // sfcmp.ge: bits 7-2 = 0b000000
        SfCmpOp::Ge => 0b000000u32,
        // sfcmp.uo: bits 7-2 = 0b001000
        SfCmpOp::Uo => 0b001000u32,
        // sfcmp.eq: bits 7-2 = 0b011000
        SfCmpOp::Eq => 0b011000u32,
        // sfcmp.gt: bits 7-2 = 0b100000
        SfCmpOp::Gt => 0b100000u32,
    };
    // Pd = sfcmp.xx(Rs, Rt): 1100 0111 111 sssss PP 0 ttttt mmmmmm dd
    (0xC7 << 24) | (7 << 21) | (rs << 16) | (rt << 8) | (minor << 2) | (pd & 0x3)
}

/// Encode a single-precision float conversion instruction.
/// Format: Rd = convert_xx(Rs)
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_sf_convert(op: SfConvertOp, rd: u32, rs: u32) -> u32 {
    match op {
        // Rd = convert_w2sf(Rs): 1000 1011 010 sssss PP 000000000 ddddd
        SfConvertOp::W2sf => (0x8B << 24) | (2 << 21) | (rs << 16) | rd,
        // Rd = convert_uw2sf(Rs): 1000 1011 001 sssss PP 000000000 ddddd
        SfConvertOp::Uw2sf => (0x8B << 24) | (1 << 21) | (rs << 16) | rd,
        // Rd = convert_sf2w(Rs): 1000 1011 100 sssss PP 000000000 ddddd
        SfConvertOp::Sf2w => (0x8B << 24) | (4 << 21) | (rs << 16) | rd,
        // Rd = convert_sf2w_chop(Rs): 1000 1011 100 sssss PP 000000001 ddddd
        SfConvertOp::Sf2wChop => (0x8B << 24) | (4 << 21) | (rs << 16) | (1 << 5) | rd,
        // Rd = convert_sf2uw(Rs): 1000 1011 011 sssss PP 000000000 ddddd
        SfConvertOp::Sf2uw => (0x8B << 24) | (3 << 21) | (rs << 16) | rd,
        // Rd = convert_sf2uw_chop(Rs): 1000 1011 011 sssss PP 000000001 ddddd
        SfConvertOp::Sf2uwChop => (0x8B << 24) | (3 << 21) | (rs << 16) | (1 << 5) | rd,
    }
}

/// Encode a double-precision float ALU instruction.
/// Register args are pair indices (even_reg / 2).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_df_alu(op: DfAluOp, rdd: u32, rss: u32, rtt: u32) -> u32 {
    match op {
        // Rdd = dfadd(Rss, Rtt)
        DfAluOp::Add => 0xE800_0060 | (rss << 16) | (rtt << 8) | rdd,
        // Rdd = dfsub(Rss, Rtt)
        DfAluOp::Sub => 0xE880_0060 | (rss << 16) | (rtt << 8) | rdd,
        // Rdd = dfmin(Rss, Rtt) (V67+)
        DfAluOp::Min => 0xE8C0_0060 | (rss << 16) | (rtt << 8) | rdd,
        // Rdd = dfmax(Rss, Rtt) (V67+)
        DfAluOp::Max => 0xE820_0060 | (rss << 16) | (rtt << 8) | rdd,
    }
}

/// Encode dfmpyfix: Rdd = dfmpyfix(Rss, Rtt).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_dfmpyfix(rdd: u32, rss: u32, rtt: u32) -> u32 {
    0xE840_0060 | (rss << 16) | (rtt << 8) | rdd
}

/// Encode dfmpyll: Rdd = dfmpyll(Rss, Rtt).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_dfmpyll(rdd: u32, rss: u32, rtt: u32) -> u32 {
    0xE8A0_0060 | (rss << 16) | (rtt << 8) | rdd
}

/// Encode dfmpylh: Rxx += dfmpylh(Rss, Rtt) (accumulate).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_dfmpylh(rxx: u32, rss: u32, rtt: u32) -> u32 {
    0xEA00_0060 | (rss << 16) | (rtt << 8) | rxx
}

/// Encode dfmpyhh: Rxx += dfmpyhh(Rss, Rtt) (accumulate).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_dfmpyhh(rxx: u32, rss: u32, rtt: u32) -> u32 {
    0xEA80_0060 | (rss << 16) | (rtt << 8) | rxx
}

/// Encode a double-precision float compare instruction.
/// Register args are pair indices (even_reg / 2).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_df_cmp(op: DfCmpOp, pd: u32, rss: u32, rtt: u32) -> u32 {
    let minor = match op {
        DfCmpOp::Eq => 0b000000u32,
        DfCmpOp::Gt => 0b001000u32,
        DfCmpOp::Ge => 0b010000u32,
        DfCmpOp::Uo => 0b011000u32,
    };
    0xD2E0_0000 | (rss << 16) | (rtt << 8) | (minor << 2) | (pd & 0x3)
}

/// Encode GPR-to-pair conversion instructions.
/// rs is a scalar register number, rdd is a pair index.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: `Uw2Df` uses fixed
/// field 0x20 (not 0x60); `Sf2d`/`Sf2ud` use major opcode 0x84 (not 0x80,
/// same major as the other cases in this group) with fixed fields 0xC0/0xA0
/// respectively (the previous encoding had neither the correct major nor
/// any fixed field for these two cases).
pub fn encode_gpr_to_pair_convert(op: GprToPairConvertOp, rdd: u32, rs: u32) -> u32 {
    match op {
        // Rdd = convert_sf2df(Rs)
        GprToPairConvertOp::Sf2Df => 0x8480_0000 | (rs << 16) | rdd,
        // Rdd = convert_w2df(Rs)
        GprToPairConvertOp::W2Df => 0x8480_0000 | (rs << 16) | 0x40 | rdd,
        // Rdd = convert_uw2df(Rs)
        GprToPairConvertOp::Uw2Df => 0x8480_0000 | (rs << 16) | 0x20 | rdd,
        // Rdd = convert_sf2d(Rs):chop (f32 -> signed i64, truncate)
        GprToPairConvertOp::Sf2d => 0x8480_0000 | (rs << 16) | 0xC0 | rdd,
        // Rdd = convert_sf2ud(Rs):chop (f32 -> unsigned i64, truncate)
        GprToPairConvertOp::Sf2ud => 0x8480_0000 | (rs << 16) | 0xA0 | rdd,
    }
}

/// Encode pair-to-GPR conversion instructions.
/// rss is a pair index, rd is a scalar register number.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: `Df2uwChop` uses
/// major opcode 0x88A0_0000 (not 0x88E0_0000) with fixed field 0x20 (not
/// 0x60); `Ud2sf` uses major opcode 0x8820_0000 (not 0x8840_0000) with fixed
/// field 0x20 (not 0x60).
pub fn encode_pair_to_gpr_convert(op: PairToGprConvertOp, rd: u32, rss: u32) -> u32 {
    match op {
        // Rd = convert_df2sf(Rss)
        PairToGprConvertOp::Df2Sf => 0x8800_0000 | (rss << 16) | 0x20 | rd,
        // Rd = convert_df2w(Rss):chop
        PairToGprConvertOp::Df2wChop => 0x88E0_0000 | (rss << 16) | 0x20 | rd,
        // Rd = convert_df2uw(Rss):chop
        PairToGprConvertOp::Df2uwChop => 0x88A0_0000 | (rss << 16) | 0x20 | rd,
        // Rd = convert_d2sf(Rss) (signed i64 -> f32)
        PairToGprConvertOp::D2sf => 0x8840_0000 | (rss << 16) | 0x20 | rd,
        // Rd = convert_ud2sf(Rss) (unsigned i64 -> f32)
        PairToGprConvertOp::Ud2sf => 0x8820_0000 | (rss << 16) | 0x20 | rd,
    }
}

/// Encode pair-to-pair conversion instructions.
/// Both rss and rdd are pair indices.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: all four cases
/// share major opcode 0x80E0_0000 (the previous encoding used 0x8480_0000
/// for `D2df`/`Ud2df`, which is wrong); the fixed fields for `D2df`/`Ud2df`
/// are 0x60/0x40 respectively (not 0x80/0xA0).
pub fn encode_pair_to_pair_convert(op: PairToPairConvertOp, rdd: u32, rss: u32) -> u32 {
    match op {
        // Rdd = convert_df2d(Rss):chop (f64 -> signed i64, truncate)
        PairToPairConvertOp::Df2dChop => 0x80E0_0000 | (rss << 16) | 0xC0 | rdd,
        // Rdd = convert_df2ud(Rss):chop (f64 -> unsigned i64, truncate)
        PairToPairConvertOp::Df2udChop => 0x80E0_0000 | (rss << 16) | 0xE0 | rdd,
        // Rdd = convert_d2df(Rss) (signed i64 -> f64)
        PairToPairConvertOp::D2df => 0x80E0_0000 | (rss << 16) | 0x60 | rdd,
        // Rdd = convert_ud2df(Rss) (unsigned i64 -> f64)
        PairToPairConvertOp::Ud2df => 0x80E0_0000 | (rss << 16) | 0x40 | rdd,
    }
}

/// Encode sfrecipa: Rd, Pe = sfrecipa(Rs, Rt)
/// Returns initial reciprocal approximation + exception predicate.
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: requires a subop
/// field of 7 at word bits{23:21} (major/base 0xEBE0_0000), which the
/// previous encoding (0xEB00_0080, subop=0) omitted.
pub fn encode_sfrecipa(rd: u32, pe: u32, rs: u32, rt: u32) -> u32 {
    0xEBE0_0080 | (rs << 16) | (rt << 8) | (pe << 5) | rd
}

/// Encode sfinvsqrta: Rd, Pe = sfinvsqrta(Rs)
/// Returns initial inverse sqrt approximation + exception predicate.
/// Encoding: Inst{31-21}=0b10001011111
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_sfinvsqrta(rd: u32, pe: u32, rs: u32) -> u32 {
    0x8BE0_0000 | (rs << 16) | (pe << 5) | rd
}

/// Encode sffma: Rx += sfmpy(Rs, Rt) (fused multiply-accumulate).
/// Encoding: Inst{31-21}=0b11101111000, Inst{7-5}=0b100
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_sffma(rx: u32, rs: u32, rt: u32) -> u32 {
    0xEF00_0080 | (rs << 16) | (rt << 8) | rx
}

/// Encode sffma_lib: Rx += sfmpy(Rs, Rt):lib (library variant).
/// Encoding: Inst{31-21}=0b11101111000, Inst{7-5}=0b110
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_sffma_lib(rx: u32, rs: u32, rt: u32) -> u32 {
    0xEF00_00C0 | (rs << 16) | (rt << 8) | rx
}

/// Encode sffms: Rx -= sfmpy(Rs, Rt) (fused multiply-subtract).
/// Encoding: Inst{31-21}=0b11101111000, Inst{7-5}=0b101
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_sffms(rx: u32, rs: u32, rt: u32) -> u32 {
    0xEF00_00A0 | (rs << 16) | (rt << 8) | rx
}

/// Encode sffms_lib: Rx -= sfmpy(Rs, Rt):lib (library variant of fused multiply-subtract).
/// Encoding: Inst{31-21}=0b11101111000, Inst{7-5}=0b111
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_sffms_lib(rx: u32, rs: u32, rt: u32) -> u32 {
    0xEF00_00E0 | (rs << 16) | (rt << 8) | rx
}

/// Encode sffixupn: Rd = sffixupn(Rs, Rt) (fix numerator for division).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: requires a subop
/// field of 6 at word bits{23:21} (major/base 0xEBC0_0000), not 2
/// (0xEB40_0000) as previously encoded.
pub fn encode_sffixupn(rd: u32, rs: u32, rt: u32) -> u32 {
    0xEBC0_0000 | (rs << 16) | (rt << 8) | rd
}

/// Encode sffixupd: Rd = sffixupd(Rs, Rt) (fix denominator for division).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`: same subop fix as
/// `encode_sffixupn` above (6, not 2).
pub fn encode_sffixupd(rd: u32, rs: u32, rt: u32) -> u32 {
    0xEBC0_0020 | (rs << 16) | (rt << 8) | rd
}

/// Encode sffixupr: Rd = sffixupr(Rs) (fix result after division).
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_sffixupr(rd: u32, rs: u32) -> u32 {
    0x8BA0_0000 | (rs << 16) | rd
}

/// Encode sffma_sc: Rx += sfmpy(Rs, Rt, Pu):scale (scaled FMA for division).
/// Encoding: Inst{31-21}=0b11101111011, Inst{7}=1
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81`.
pub fn encode_sffma_sc(rx: u32, rs: u32, rt: u32, pu: u32) -> u32 {
    0xEF60_0080 | (rs << 16) | (rt << 8) | (pu << 5) | rx
}

/// Emit instructions to load an arbitrary 32-bit immediate into a register.
/// Returns a vector of encoded instruction words.
/// For values fitting in 16 bits: uses single tfri.
/// For larger values: uses tfri(hi16) + asl(16) + or(lo16).
///
/// Purely delegates to `encode_tfri`, already validated against
/// `hexagon-llvm-mc -mcpu=hexagonv81` above.
pub fn encode_load_imm32(rd: u32, imm: i32) -> u32 {
    // For simplicity, always use tfri. For values that don't fit in 16 bits,
    // the caller should use encode_load_imm32_seq instead.
    encode_tfri(rd, imm)
}

/// Encode a multi-instruction sequence to load an arbitrary 32-bit value.
/// Returns (instr1, instr2_opt, instr3_opt).
///
/// `tmp` is a second scratch GPR (distinct from `rd`) used to hold the
/// high half while it is inserted into `rd`; callers must pass a register
/// that is dead across this sequence (e.g. a pinned spill-temp register).
///
/// The general (full 32-bit) case previously combined the high and low
/// halves with `or(rd, rd, #lo16)`, but `AluOpImm::Or`'s immediate field is
/// only 10 bits wide (see `encode_alu_rri`), so any `lo16` outside
/// `[-512, 511]` was silently truncated, corrupting the loaded constant.
/// This is fixed by combining the halves with `insert` (`encode_insert`,
/// already validated against `hexagon-llvm-mc`) instead, which takes its
/// source bits from a register rather than a width-limited immediate field:
/// `tfri(rd, lo16)` and `tfri(tmp, hi16)` each load 16 bits verbatim into
/// the destination's low half (bits{15:0}) regardless of hardware sign
/// extension into bits{31:16}, since that sign extension is simply
/// discarded by the subsequent `insert(rd, tmp, #16, #16)`, which overwrites
/// `rd`'s bits{31:16} with `tmp`'s bits{15:0} and leaves `rd`'s bits{15:0}
/// untouched.
pub fn encode_load_imm32_seq(rd: u32, tmp: u32, imm: i32) -> (u32, Option<u32>, Option<u32>) {
    let val = imm as u32;
    if val <= 0x7FFF || (val >= 0xFFFF8000) {
        // Fits in signed 16-bit
        (encode_tfri(rd, imm), None, None)
    } else if (val & 0xFFFF) == 0 {
        // Upper 16 bits only: tfri(hi16) + asl(16)
        let hi = (val >> 16) as i32;
        (
            encode_tfri(rd, hi),
            Some(encode_alu_rri(AluOpImm::Asl, rd, rd, 16)),
            None,
        )
    } else {
        // Full 32-bit: tfri(rd, lo16) + tfri(tmp, hi16) + insert(rd, tmp, #16, #16)
        let hi = (val >> 16) as i32;
        let lo = (val & 0xFFFF) as i32;
        (
            encode_tfri(rd, lo),
            Some(encode_tfri(tmp, hi)),
            Some(encode_insert(rd, tmp, 16, 16)),
        )
    }
}

// ==========================================================================
// HVX Vector instruction encodings
// ==========================================================================
// HVX instructions use the CVI (Coprocessor Vector Instruction) encoding space.
// V registers are encoded as 5-bit fields (0-31).
// Standard 2-source vector ALU format (Enc_45364e):
//   Inst{31-21} = opcode upper bits
//   Inst{20-16} = Vv (source 2)
//   Inst{12-8}  = Vu (source 1)
//   Inst{7-5}   = element size selector / operation variant
//   Inst{4-0}   = Vd (destination)

/// Encode a 2-source HVX vector ALU instruction: Vd = op(Vu, Vv).
///
/// Validated against `hexagon-llvm-mc -mhvx -mcpu=hexagonv81`: most entries in
/// this table previously had incorrect `upper` and/or `minor` fields (verified
/// via exhaustive zero-residual XOR analysis against fresh ground truth for
/// all 32 variants; see AddW/SubB/H/W/And/Or/Xor/MinB/H/W/MaxB/H/W/MinUB/UH/
/// MaxUB/UH below). `AvgRndB` additionally requires an extra flag bit at word
/// bit 13 (folded into its `upper` constant as `0x1F002000`) that the other
/// three `AvgRnd*` variants do not need.
pub fn encode_vec_alu_rr(op: VecAluOp, vd: u32, vu: u32, vv: u32) -> u32 {
    let (upper, minor) = match op {
        // vadd.b: Inst{31-21}=0b00011111101, Inst{7-5}=0b110
        VecAluOp::AddB => (0x1FA00000u32, 0b110u32 << 5),
        // vadd.h: Inst{31-21}=0b00011111101, Inst{7-5}=0b111
        VecAluOp::AddH => (0x1FA00000, 0b111 << 5),
        // vadd.w: Inst{31-21}=0b00011100010, Inst{7-5}=0b000
        VecAluOp::AddW => (0x1C400000, 0b000 << 5),
        // vsub.b: Inst{31-21}=0b00011100010, Inst{7-5}=0b101
        VecAluOp::SubB => (0x1C400000, 0b101 << 5),
        // vsub.h: Inst{31-21}=0b00011100010, Inst{7-5}=0b110
        VecAluOp::SubH => (0x1C400000, 0b110 << 5),
        // vsub.w: Inst{31-21}=0b00011100010, Inst{7-5}=0b111
        VecAluOp::SubW => (0x1C400000, 0b111 << 5),
        // vand: Inst{31-21}=0b00011100010, Inst{7-5}=0b101
        VecAluOp::And => (0x1C200000, 0b101 << 5),
        // vor: Inst{31-21}=0b00011100010, Inst{7-5}=0b110
        VecAluOp::Or => (0x1C200000, 0b110 << 5),
        // vxor: Inst{31-21}=0b00011100010, Inst{7-5}=0b111
        VecAluOp::Xor => (0x1C200000, 0b111 << 5),
        // vmin.b: Inst{31-21}=0b00011111001, Inst{7-5}=0b100
        VecAluOp::MinB => (0x1F200000, 0b100 << 5),
        // vmin.h: Inst{31-21}=0b00011111000, Inst{7-5}=0b011
        VecAluOp::MinH => (0x1F000000, 0b011 << 5),
        // vmin.w: Inst{31-21}=0b00011111000, Inst{7-5}=0b100
        VecAluOp::MinW => (0x1F000000, 0b100 << 5),
        // vmax.b: Inst{31-21}=0b00011111001, Inst{7-5}=0b101
        VecAluOp::MaxB => (0x1F200000, 0b101 << 5),
        // vmax.h: Inst{31-21}=0b00011111000, Inst{7-5}=0b111
        VecAluOp::MaxH => (0x1F000000, 0b111 << 5),
        // vmax.w: Inst{31-21}=0b00011111001, Inst{7-5}=0b000
        VecAluOp::MaxW => (0x1F200000, 0b000 << 5),
        // vminu.ub: Inst{31-21}=0b00011111000, Inst{7-5}=0b001
        VecAluOp::MinUB => (0x1F000000, 0b001 << 5),
        // vminu.uh: Inst{31-21}=0b00011111000, Inst{7-5}=0b010
        VecAluOp::MinUH => (0x1F000000, 0b010 << 5),
        // vmaxu.ub: Inst{31-21}=0b00011111000, Inst{7-5}=0b101
        VecAluOp::MaxUB => (0x1F000000, 0b101 << 5),
        // vmaxu.uh: Inst{31-21}=0b00011111000, Inst{7-5}=0b110
        VecAluOp::MaxUH => (0x1F000000, 0b110 << 5),
        // vadds.b (saturating): Inst{31-21}=0b00011111000, Inst{7-5}=0b000
        VecAluOp::SatAddB => (0x1F000000, 0b000 << 5),
        // vadds.ub (saturating): Inst{31-21}=0b00011100010, Inst{7-5}=0b001
        VecAluOp::SatAddUB => (0x1C400000, 0b001 << 5),
        // vadds.h (saturating): Inst{31-21}=0b00011100010, Inst{7-5}=0b011
        VecAluOp::SatAddH => (0x1C400000, 0b011 << 5),
        // vadds.uh (saturating): Inst{31-21}=0b00011100010, Inst{7-5}=0b010
        VecAluOp::SatAddUH => (0x1C400000, 0b010 << 5),
        // vsubs.b (saturating): Inst{31-21}=0b00011111001, Inst{7-5}=0b010
        VecAluOp::SatSubB => (0x1F200000, 0b010 << 5),
        // vsubs.ub (saturating): Inst{31-21}=0b00011100011, Inst{7-5}=0b000
        VecAluOp::SatSubUB => (0x1C600000, 0b000 << 5),
        // vsubs.h (saturating): Inst{31-21}=0b00011100011, Inst{7-5}=0b010
        VecAluOp::SatSubH => (0x1C600000, 0b010 << 5),
        // vsubs.uh (saturating): Inst{31-21}=0b00011100011, Inst{7-5}=0b001
        VecAluOp::SatSubUH => (0x1C600000, 0b001 << 5),
        // vmpyi.h: Inst{31-21}=0b00011100001, Inst{7-5}=0b100
        VecAluOp::MpyiHH => (0x1C200000, 0b100 << 5),
        // vavg.b:rnd: Inst{31-21}=0b00011111000, Inst{7-5}=0b101, plus bit13 flag
        VecAluOp::AvgRndB => (0x1F002000, 0b101 << 5),
        // vavg.ub:rnd: Inst{31-21}=0b00011100111, Inst{7-5}=0b011
        VecAluOp::AvgRndUB => (0x1CE00000, 0b011 << 5),
        // vavg.h:rnd: Inst{31-21}=0b00011100111, Inst{7-5}=0b101
        VecAluOp::AvgRndH => (0x1CE00000, 0b101 << 5),
        // vavg.uh:rnd: Inst{31-21}=0b00011100111, Inst{7-5}=0b100
        VecAluOp::AvgRndUH => (0x1CE00000, 0b100 << 5),
    };
    upper | (vv << 16) | (vu << 8) | minor | vd
}

/// Encode vnot: Vd = vnot(Vu).
/// Implemented as Vd = vxor(Vu, Vones) but we use Vd = vnot(Vu) encoding.
/// Encoding: Inst{31-21}=0b00011110000, Inst{7-5}=0b100
///
/// Validated against `hexagon-llvm-mc -mhvx -mcpu=hexagonv81`: the upper
/// constant previously had an erroneous extra `0xE00000` (subop bits{23:21}
/// were wrongly set to 0b111); ground truth has those bits as 0.
pub fn encode_vec_not(vd: u32, vu: u32) -> u32 {
    0x1E000000 | (vu << 8) | (0b100 << 5) | vd
}

/// Encode vsplat: Vd = vsplat(Rt) - broadcast a scalar GPR word to all lanes.
/// Encoding: Inst{31-21}=0b00011001101, Inst{7-5}=0b001
///
/// Validated against `hexagon-llvm-mc -mhvx -mcpu=hexagonv81` (including
/// differential tests varying `vd`/`rt`): both the `upper` constant (subop
/// bits{23:21} must be 0b101, not 0b100) and `minor` (must be 0b001, not
/// 0b100) were previously wrong.
pub fn encode_vsplat_w(vd: u32, rt: u32) -> u32 {
    0x19A00000 | (rt << 16) | (0b001 << 5) | vd
}

/// Encode vsplatb: Vd.b = vsplat(Rt) - broadcast byte to all byte lanes.
/// Encoding: Inst{31-21}=0b00011001110, Inst{7-5}=0b010
///
/// Validated against `hexagon-llvm-mc -mhvx -mcpu=hexagonv81`: the `upper`
/// constant's subop bits{23:21} must be 0b110, not 0b010.
pub fn encode_vsplat_b(vd: u32, rt: u32) -> u32 {
    0x19C00000 | (rt << 16) | (0b010 << 5) | vd
}

/// Encode vsplath: Vd.h = vsplat(Rt) - broadcast halfword to all halfword lanes.
/// Encoding: Inst{31-21}=0b00011001110, Inst{7-5}=0b001
///
/// Validated against `hexagon-llvm-mc -mhvx -mcpu=hexagonv81`: the `upper`
/// constant's subop bits{23:21} must be 0b110, not 0b010 (same fix as
/// `encode_vsplat_b` above).
pub fn encode_vsplat_h(vd: u32, rt: u32) -> u32 {
    0x19C00000 | (rt << 16) | (0b001 << 5) | vd
}

/// Encode vextractw: Rd = vextract(Vu, Rs) - extract word at byte offset Rs.
/// Encoding: major opcode 0x92, Inst{7-5}=0b001
///
/// Validated against `hexagon-llvm-mc -mhvx -mcpu=hexagonv81` (including
/// differential tests varying `rd`/`vu`/`rs`): the previous encoding used a
/// completely wrong major opcode (0x19, the same class as vsplat/vinsertwr)
/// instead of the correct major opcode 0x92.
pub fn encode_vextractw(rd: u32, vu: u32, rs: u32) -> u32 {
    0x92000000 | (rs << 16) | (vu << 8) | (0b001 << 5) | rd
}

/// Encode vinsertwr: Vx.w = vinsert(Rt) - insert word into position 0, shift right.
/// Encoding: Inst{31-21}=0b00011001101, Inst{7-5}=0b001, plus bit13 flag
///
/// Validated against `hexagon-llvm-mc -mhvx -mcpu=hexagonv81` (including
/// differential tests varying `vx`/`rt`): the `upper` constant's subop
/// bits{23:21} must be 0b101 (not 0b100), `minor` must be 0b001 (not 0b011),
/// and an additional flag bit at word bit 13 (folded into the constant as
/// `0x2000`) was missing entirely.
pub fn encode_vinsertwr(vx: u32, rt: u32) -> u32 {
    0x19A02000 | (rt << 16) | (0b001 << 5) | vx
}

/// Encode vector register move: Vd = Vu (vassign).
/// Encoding: fixed constant 0x1E032000 (subop bits{23:21}=0, plus a fixed
/// value of 3 at bits{20:16} that is part of the opcode itself, not an
/// operand field, plus the bit13 flag), Inst{7-5}=0b111.
///
/// Validated against `hexagon-llvm-mc -mhvx -mcpu=hexagonv81` via
/// differential tests varying `vd` and `vu` independently: the previous
/// upper constant (0x1E600000) was completely wrong. Ground truth shows the
/// field at bits{20:16} is always 3 regardless of the operand register
/// values, i.e. it is a fixed opcode constant here (not a third register
/// operand), and bit 13 is also always set.
pub fn encode_vec_mov(vd: u32, vu: u32) -> u32 {
    0x1E032000 | (vu << 8) | (0b111 << 5) | vd
}

/// Encode Hexagon insert instruction: Rx = insert(Rs, #width, #offset).
/// Inserts `width` bits from Rs[width-1:0] into Rx[offset+width-1:offset].
///
/// Validated against `hexagon-llvm-mc -mcpu=hexagonv81` (5 differential test
/// cases including the `width=0`/`offset=0` and `width=31`/`offset=31` edge
/// cases): bits{31-24} = 0x8F (fixed major opcode); bits{22-21} = offset{4:3};
/// bits{20-16} = Rs; bits{12-8} = width{4:0} (verbatim, not split);
/// bits{7-5} = offset{2:0}; bits{4-0} = Rx.
pub fn encode_insert(rx: u32, rs: u32, width: u32, offset: u32) -> u32 {
    let w = width & 0x1F;
    let o = offset & 0x1F;
    let o_hi = (o >> 3) & 0x3; // offset bits 4:3
    let o_lo = o & 0x7; // offset bits 2:0
    0x8F00C000 | (o_hi << 21) | (rs << 16) | (w << 8) | (o_lo << 5) | rx
}

/// Encode vector unary operation: Vd = op(Vu).
/// Format: Enc_e7581c: upper{31-21} | Vu{12-8} | minor{7-5} | Vd{4-0}
///
/// Validated against `hexagon-llvm-mc -mhvx -mcpu=hexagonv81`.
pub fn encode_vec_unary(op: VecUnaryOp, vd: u32, vu: u32) -> u32 {
    let (upper, minor) = match op {
        // vabs.b: Inst{31-16}=0b0001111000000001, Inst{7-5}=0b100
        VecUnaryOp::AbsB => (0x1E010000u32, 0b100u32 << 5),
        // vabs.h: Inst{31-16}=0b0001111000000000, Inst{7-5}=0b000
        VecUnaryOp::AbsH => (0x1E000000, 0b000 << 5),
        // vabs.w: Inst{31-16}=0b0001111000000000, Inst{7-5}=0b010
        VecUnaryOp::AbsW => (0x1E000000, 0b010 << 5),
        // Negate via vsub(zero, Vu) - handled in emit, not encoded here.
        // Using vsub encoding with Vv=0 (will be overridden in emit).
        VecUnaryOp::NegB | VecUnaryOp::NegH | VecUnaryOp::NegW => {
            unreachable!("negate is emitted as vsub from zero vector")
        }
    };
    upper | (vu << 8) | minor | vd
}

/// Encode vector shift operation: Vd = op(Vu, Rt).
/// Format: Enc_b087ac: upper{31-21} | Rt{20-16} | Vu{12-8} | minor{7-5} | Vd{4-0}
///
/// Validated against `hexagon-llvm-mc -mhvx -mcpu=hexagonv81`.
pub fn encode_vec_shift(op: VecShiftOp, vd: u32, vu: u32, rt: u32) -> u32 {
    let (upper, minor) = match op {
        // vasl.h: Inst{31-21}=0b00011001100, Inst{7-5}=0b000
        VecShiftOp::AslH => (0x19800000u32, 0b000u32 << 5),
        // vasl.w: Inst{31-21}=0b00011001011, Inst{7-5}=0b111
        VecShiftOp::AslW => (0x19600000, 0b111 << 5),
        // vasr.h: Inst{31-21}=0b00011001011, Inst{7-5}=0b110
        VecShiftOp::AsrH => (0x19600000, 0b110 << 5),
        // vasr.w: Inst{31-21}=0b00011001011, Inst{7-5}=0b101
        VecShiftOp::AsrW => (0x19600000, 0b101 << 5),
        // vlsr.h: Inst{31-21}=0b00011001100, Inst{7-5}=0b010
        VecShiftOp::LsrH => (0x19800000, 0b010 << 5),
        // vlsr.w: Inst{31-21}=0b00011001100, Inst{7-5}=0b001
        VecShiftOp::LsrW => (0x19800000, 0b001 << 5),
    };
    upper | (rt << 16) | (vu << 8) | minor | vd
}
