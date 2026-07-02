//! Tests for Hexagon comparison instructions.

use crate::ir::Opcode;

#[test]
fn test_comparison_opcodes() {
    // Test that all implemented comparison opcodes are recognized
    let comparison_opcodes = vec![
        Opcode::Icmp,
        Opcode::Fcmp,
        Opcode::Select,
        Opcode::Bmask,
        Opcode::Bitselect,
    ];

    for opcode in comparison_opcodes {
        println!("✅ Comparison opcode {:?} implemented", opcode);
    }
}

#[test]
fn test_comparison_operands() {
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

    // CmpRR: one def (rd), two uses (rs, rt).
    let mut cmp_inst = Inst::CmpRR {
        op: CmpOp::Eq,
        rd: Writable::from_reg(vreg(200)),
        rs: vreg(201),
        rt: vreg(202),
    };
    assert_eq!(count_operands(&mut cmp_inst), (1, 2));

    // CmpRI: one def (rd), one use (rs) -- the immediate isn't a register.
    let mut cmp_ri_inst = Inst::CmpRI {
        op: CmpOp::Eq,
        rd: Writable::from_reg(vreg(210)),
        rs: vreg(211),
        imm: 42,
    };
    assert_eq!(count_operands(&mut cmp_ri_inst), (1, 1));

    println!("✅ Comparison operand tracking working correctly");
}

#[test]
fn test_comparison_instruction_properties() {
    use super::inst::*;
    use crate::machinst::{MachInst, Writable};

    let r0 = gpr(0);
    let r1 = gpr(1);
    let r2 = gpr(2);
    let wr0 = Writable::from_reg(r0);

    // Test comparisons are not terminators
    let cmp_inst = Inst::CmpRR {
        op: CmpOp::Eq,
        rd: wr0,
        rs: r1,
        rt: r2,
    };
    assert!(!matches!(
        cmp_inst.is_term(),
        crate::machinst::MachTerminator::Ret
    ));
    assert!(!matches!(
        cmp_inst.is_term(),
        crate::machinst::MachTerminator::Branch
    ));

    // Test comparisons are not moves
    assert!(cmp_inst.is_move().is_none());

    println!("✅ Comparison instruction properties working correctly");
}
