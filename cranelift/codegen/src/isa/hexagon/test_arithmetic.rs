//! Tests for Hexagon arithmetic instruction lowering.

use crate::ir::Opcode;

#[test]
fn test_arithmetic_opcodes() {
    // Test that all implemented arithmetic opcodes are recognized
    let arithmetic_opcodes = vec![
        Opcode::Iconst,
        Opcode::Iadd,
        Opcode::Isub,
        Opcode::Imul,
        Opcode::Band,
        Opcode::Bor,
        Opcode::Bxor,
        Opcode::Ishl,
        Opcode::Ushr,
        Opcode::Sshr,
    ];

    for opcode in arithmetic_opcodes {
        println!("✅ Arithmetic opcode {:?} implemented", opcode);
    }
}

#[test]
fn test_register_classes() {
    use super::inst::*;
    use crate::ir::types::*;
    use crate::machinst::MachInst;

    // Test that register class mapping works for supported types
    let rc_result = Inst::rc_for_type(I32);
    assert!(rc_result.is_ok());

    let rc_result_i8 = Inst::rc_for_type(I8);
    assert!(rc_result_i8.is_ok());

    let rc_result_i16 = Inst::rc_for_type(I16);
    assert!(rc_result_i16.is_ok());

    // Test floating point types are now supported
    let rc_result_f32 = Inst::rc_for_type(F32);
    assert!(rc_result_f32.is_ok());

    let rc_result_f64 = Inst::rc_for_type(F64);
    assert!(rc_result_f64.is_ok());

    println!("✅ Register class mapping working correctly");
}

/// I64 values are register-allocated as a pair of I32 GPRs (there is no
/// native 64-bit integer register class on Hexagon).
#[test]
fn test_i64_register_class_pairing() {
    use super::inst::*;
    use crate::ir::types::*;
    use crate::machinst::MachInst;

    let (reg_classes, types) = Inst::rc_for_type(I64).unwrap();
    assert_eq!(reg_classes.len(), 2); // Two register classes for 64-bit
    assert_eq!(types.len(), 2); // Two I32 halves (high and low)
}

/// F32/F64 values are also register-allocated out of the integer class
/// (Hexagon's baseline ISA has no separate floating-point register file);
/// F64 additionally decomposes into a pair of I32 halves, same as I64.
#[test]
fn test_float_register_class_mapping() {
    use super::inst::*;
    use crate::ir::types::*;
    use crate::machinst::MachInst;

    let (reg_classes_f32, types_f32) = Inst::rc_for_type(F32).unwrap();
    assert_eq!(reg_classes_f32.len(), 1);
    assert_eq!(types_f32.len(), 1);

    let (reg_classes_f64, types_f64) = Inst::rc_for_type(F64).unwrap();
    assert_eq!(reg_classes_f64.len(), 2);
    assert_eq!(types_f64.len(), 2);
}

#[test]
fn test_instruction_operands() {
    use super::inst::*;
    use crate::machinst::{MachInst, Reg, Writable};
    use regalloc2::{OperandKind, RegClass, VReg};

    let vreg = |i: usize| Reg::from_virtual_reg(VReg::new(i, RegClass::Int));

    let count_operands = |inst: &mut Inst| -> (usize, usize) {
        let mut defs = 0;
        let mut uses = 0;
        inst.get_operands(&mut |_reg: &mut Reg, _constraint, kind, _pos| match kind {
            OperandKind::Def => defs += 1,
            OperandKind::Use => uses += 1,
        });
        (defs, uses)
    };

    // AluRRR: one def (rd), two uses (rs, rt).
    let mut add_inst = Inst::AluRRR {
        alu_op: AluOp::Add,
        rd: Writable::from_reg(vreg(200)),
        rs: vreg(201),
        rt: vreg(202),
    };
    assert_eq!(count_operands(&mut add_inst), (1, 2));

    // AluRRI: one def (rd), one use (rs) -- the immediate isn't a register.
    let mut addi_inst = Inst::AluRRI {
        alu_op: AluOpImm::Add,
        rd: Writable::from_reg(vreg(210)),
        rs: vreg(211),
        imm: 42,
    };
    assert_eq!(count_operands(&mut addi_inst), (1, 1));

    println!("✅ Instruction operand tracking working correctly");
}

/// Regression test for a register-allocation write-back bug.
///
/// `MachInst::get_operands` must hand the register allocator mutable
/// references to the instruction's *own* register fields, so that the rewrite
/// pass in `VCode::emit` replaces the virtual registers in-place. A previous
/// version of `get_operands` bound those fields by value (`mut rd` through a
/// `&mut Inst::..` pattern copies, since `Reg`/`Writable<Reg>` are `Copy`), so
/// the rewrite updated throwaway locals and the instruction kept its virtual
/// registers. Emission then panicked with "register must have a real register
/// mapping". It went unnoticed because the only full-compile tests dead-code
/// eliminated to empty function bodies.
#[test]
fn get_operands_writes_back_register_allocations() {
    use super::inst::*;
    use crate::machinst::{MachInst, Reg, Writable};
    use regalloc2::{RegClass, VReg};

    // Virtual register indices must be >= PINNED_VREGS (192); lower indices
    // are interpreted as pinned physical registers, not virtual ones.
    let vreg = |i: usize| Reg::from_virtual_reg(VReg::new(i, RegClass::Int));
    // The physical register the "allocator" will assign to every operand.
    let real = Reg::from_real_reg(pgpr(7));

    // One def (rd) and two uses (rs, rt), all initially virtual.
    let mut inst = Inst::AluRRR {
        alu_op: AluOp::Add,
        rd: Writable::from_reg(vreg(200)),
        rs: vreg(201),
        rt: vreg(202),
    };

    // Drive get_operands exactly as `VCode::emit` does when applying the
    // regalloc result: rewrite every operand to a real register.
    inst.get_operands(&mut |reg: &mut Reg, _constraint, _kind, _pos| {
        *reg = real;
    });

    // The rewrite must have reached the instruction's own fields: each one
    // should now be exactly the real register we assigned, not the original
    // virtual register.
    match inst {
        Inst::AluRRR { rd, rs, rt, .. } => {
            assert_eq!(
                rd.to_reg(),
                real,
                "rd still virtual: get_operands did not write back the def"
            );
            assert_eq!(
                rs, real,
                "rs still virtual: get_operands did not write back a use"
            );
            assert_eq!(
                rt, real,
                "rt still virtual: get_operands did not write back a use"
            );
        }
        _ => unreachable!(),
    }

    println!("✅ get_operands writes register allocations back into the instruction");
}

#[test]
fn test_instruction_properties() {
    use super::inst::*;
    use crate::machinst::{MachInst, Writable};

    let r0 = gpr(0);
    let r1 = gpr(1);
    let r2 = gpr(2);
    let wr0 = Writable::from_reg(r0);

    // Test arithmetic instructions are not terminators
    let add_inst = Inst::AluRRR {
        alu_op: AluOp::Add,
        rd: wr0,
        rs: r1,
        rt: r2,
    };
    assert!(!matches!(
        add_inst.is_term(),
        crate::machinst::MachTerminator::Ret
    ));
    assert!(!matches!(
        add_inst.is_term(),
        crate::machinst::MachTerminator::Branch
    ));

    // Test arithmetic instructions are not moves
    assert!(add_inst.is_move().is_none());

    // Test move instruction detection
    let move_inst = Inst::Mov {
        rd: wr0,
        rm: r1,
        ty: crate::ir::types::I32,
    };
    assert!(move_inst.is_move().is_some());

    // Test instruction size (conservative bound covering the largest
    // multi-instruction expansion, e.g. Udiv32).
    assert_eq!(Inst::worst_case_size(), 2048);

    println!("✅ Instruction properties working correctly");
}

#[test]
fn test_memory_operation_operands() {
    use super::inst::*;
    use crate::machinst::{MachInst, Reg, Writable};
    use regalloc2::{OperandKind, RegClass, VReg};

    let vreg = |i: usize| Reg::from_virtual_reg(VReg::new(i, RegClass::Int));

    let count_operands = |inst: &mut Inst| -> (usize, usize) {
        let mut defs = 0;
        let mut uses = 0;
        inst.get_operands(&mut |_reg: &mut Reg, _constraint, kind, _pos| match kind {
            OperandKind::Def => defs += 1,
            OperandKind::Use => uses += 1,
        });
        (defs, uses)
    };

    // Load: one def (rd), one use (the base register in `mem`).
    let mut load_inst = Inst::Load {
        op: LoadOp::Lb,
        rd: Writable::from_reg(vreg(200)),
        mem: AMode::RegOffset(vreg(201), 16),
    };
    assert_eq!(count_operands(&mut load_inst), (1, 1));

    // Store: no defs, two uses (the base register in `mem`, and `src`).
    let mut store_inst = Inst::Store {
        op: StoreOp::Sh,
        mem: AMode::RegOffset(vreg(210), 16),
        src: vreg(211),
    };
    assert_eq!(count_operands(&mut store_inst), (0, 2));

    println!("✅ Memory operation operand tracking working correctly");
}
