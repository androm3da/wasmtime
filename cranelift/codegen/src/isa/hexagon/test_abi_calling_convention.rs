//! Tests for Hexagon ABI and calling convention functionality

use crate::ir::ArgumentExtension;
use crate::isa::CallConv;
use crate::isa::hexagon::abi::HexagonMachineDeps;
use crate::isa::hexagon::settings::Flags as HexagonFlags;
use crate::machinst::abi::ABIMachineSpec;
use crate::settings;
use regalloc2::{PReg, RegClass};

/// Helper function to create Hexagon flags for testing
fn create_hexagon_flags() -> HexagonFlags {
    let builder = settings::builder();
    let shared_flags = settings::Flags::new(builder);
    let hex_builder = crate::isa::hexagon::settings::builder();
    HexagonFlags::new(&shared_flags, &hex_builder)
}

#[test]
fn test_word_bits() {
    assert_eq!(HexagonMachineDeps::word_bits(), 32);
}

#[test]
fn test_stack_alignment() {
    let alignment = HexagonMachineDeps::stack_align(CallConv::SystemV);
    assert_eq!(alignment, 8); // Hexagon requires 8-byte stack alignment
}

#[test]
fn test_spillslot_calculation() {
    let hexagon_flags = create_hexagon_flags();

    let spillslots =
        HexagonMachineDeps::get_number_of_spillslots_for_value(RegClass::Int, 0, &hexagon_flags);

    assert_eq!(spillslots, 1); // One spillslot per register
}

#[test]
fn test_machine_environment() {
    let builder = settings::builder();
    let flags = settings::Flags::new(builder);
    let machine_env = HexagonMachineDeps::get_machine_env(&flags, CallConv::SystemV);

    // Check that we have register classes configured
    assert!(!machine_env.preferred_regs_by_class[RegClass::Int as usize].is_empty(RegClass::Int));

    // Check that we have some non-preferred registers (callee-saved R16-R26;
    // R27 is reserved as a second spill temp and is not allocatable at all).
    assert!(
        !machine_env.non_preferred_regs_by_class[RegClass::Int as usize].is_empty(RegClass::Int)
    );

    // This backend does not use `MachineEnv::scratch_by_class` (spill/stack-
    // limit temporaries are instead fixed registers returned directly from
    // `get_stacklimit_reg`/`spilltmp_reg`), so there is no scratch register
    // here.
    assert!(machine_env.scratch_by_class[RegClass::Int as usize].is_none());

    // Verify we have the expected number of preferred registers (R0-R15, R28)
    assert_eq!(
        machine_env.preferred_regs_by_class[RegClass::Int as usize].len(),
        17
    );

    // Verify we have the expected number of non-preferred registers (R16-R26)
    assert_eq!(
        machine_env.non_preferred_regs_by_class[RegClass::Int as usize].len(),
        11
    );
}

#[test]
fn test_clobbered_registers() {
    let clobbered = HexagonMachineDeps::get_regs_clobbered_by_call(CallConv::SystemV, false);

    // Should include R0-R15 (argument/scratch registers) and R28 (spill
    // temp); R16-R26 are callee-saved, and R27/R29-R31 (spilltmp2/SP/FP/LR)
    // are not part of the allocatable clobber set at all.
    let mut count = 0;
    for reg_idx in 0..32 {
        let preg = PReg::new(reg_idx, RegClass::Int);
        if clobbered.contains(preg) {
            count += 1;
        }
    }

    assert_eq!(count, 17); // R0-R15 (16 regs) + R28 (1 reg) = 17 total

    // Verify specific registers are clobbered
    for i in 0..=15 {
        let preg = PReg::new(i, RegClass::Int);
        assert!(clobbered.contains(preg), "R{} should be clobbered", i);
    }

    assert!(clobbered.contains(PReg::new(28, RegClass::Int)));

    // Verify callee-saved registers are not clobbered
    for i in 16..=27 {
        let preg = PReg::new(i, RegClass::Int);
        assert!(!clobbered.contains(preg), "R{} should not be clobbered", i);
    }

    // SP/FP/LR are not clobbered either.
    for i in 29..=31 {
        let preg = PReg::new(i, RegClass::Int);
        assert!(!clobbered.contains(preg), "R{} should not be clobbered", i);
    }
}

#[test]
fn test_argument_extension() {
    // get_ext_mode must honor the extension requested by the signature.
    let ext = HexagonMachineDeps::get_ext_mode(CallConv::SystemV, ArgumentExtension::None);
    assert_eq!(ext, ArgumentExtension::None);

    let ext_sext = HexagonMachineDeps::get_ext_mode(CallConv::SystemV, ArgumentExtension::Sext);
    assert_eq!(ext_sext, ArgumentExtension::Sext);

    let ext_uext = HexagonMachineDeps::get_ext_mode(CallConv::SystemV, ArgumentExtension::Uext);
    assert_eq!(ext_uext, ArgumentExtension::Uext);
}

#[test]
fn test_stacklimit_register() {
    let stacklimit_reg = HexagonMachineDeps::get_stacklimit_reg(CallConv::SystemV);

    // Should be R28
    assert_eq!(stacklimit_reg.to_real_reg().unwrap().hw_enc(), 28);
}

#[test]
fn test_retval_temp_register() {
    let retval_reg = HexagonMachineDeps::retval_temp_reg(CallConv::SystemV);

    // Should be R6 (caller-saved, not itself a return-value register).
    assert_eq!(retval_reg.to_reg().to_real_reg().unwrap().hw_enc(), 6);
}

#[test]
fn test_register_classes() {
    let builder = settings::builder();
    let flags = settings::Flags::new(builder);
    let machine_env = HexagonMachineDeps::get_machine_env(&flags, CallConv::SystemV);

    // Test that integer register class is set up correctly
    let int_regs = &machine_env.preferred_regs_by_class[RegClass::Int as usize];

    // Should have R0-R15 as preferred
    for i in 0..16 {
        let expected_preg = PReg::new(i, RegClass::Int);
        assert!(int_regs.contains(expected_preg), "Should contain R{}", i);
    }

    // Test non-preferred registers (callee-saved R16-R26; R27 is reserved as
    // a second spill temp and is deliberately excluded from both classes).
    let non_pref_regs = &machine_env.non_preferred_regs_by_class[RegClass::Int as usize];
    for i in 16..27 {
        let expected_preg = PReg::new(i, RegClass::Int);
        assert!(
            non_pref_regs.contains(expected_preg),
            "Should contain R{}",
            i
        );
    }
    assert!(!non_pref_regs.contains(PReg::new(27, RegClass::Int)));

    // This backend does not use a `MachineEnv` scratch register.
    assert!(machine_env.scratch_by_class[RegClass::Int as usize].is_none());
}

#[test]
fn test_calling_convention_properties() {
    // Test that the calling convention constants are reasonable
    assert!(HexagonMachineDeps::STACK_ARG_RET_SIZE_LIMIT > 1024 * 1024); // At least 1MB
    assert!(HexagonMachineDeps::STACK_ARG_RET_SIZE_LIMIT <= 128 * 1024 * 1024); // Not more than 128MB
}

#[test]
fn test_floating_point_register_handling() {
    let builder = settings::builder();
    let flags = settings::Flags::new(builder);
    let machine_env = HexagonMachineDeps::get_machine_env(&flags, CallConv::SystemV);

    // Floating point registers should be empty for basic Hexagon
    assert!(
        machine_env.preferred_regs_by_class[RegClass::Float as usize].is_empty(RegClass::Float)
    );
    assert!(
        machine_env.non_preferred_regs_by_class[RegClass::Float as usize].is_empty(RegClass::Float)
    );
    assert!(machine_env.scratch_by_class[RegClass::Float as usize].is_none());
}

#[test]
fn test_vector_register_handling() {
    let builder = settings::builder();
    let flags = settings::Flags::new(builder);
    let machine_env = HexagonMachineDeps::get_machine_env(&flags, CallConv::SystemV);

    // HVX vector registers should be available
    // Preferred registers: V0-V7 (8 caller-saved registers)
    assert_eq!(
        machine_env.preferred_regs_by_class[RegClass::Vector as usize].len(),
        8
    );

    // Non-preferred registers: V8-V31 (24 callee-saved registers)
    assert_eq!(
        machine_env.non_preferred_regs_by_class[RegClass::Vector as usize].len(),
        24
    );

    // This backend does not use a `MachineEnv` scratch register.
    assert!(machine_env.scratch_by_class[RegClass::Vector as usize].is_none());
}

#[test]
fn test_stack_register_operations() {
    use crate::isa::hexagon::inst::*;

    // Test stack pointer adjustment generation
    let instrs = HexagonMachineDeps::gen_sp_reg_adjust(16);

    assert_eq!(instrs.len(), 1);

    // Should generate an AluRRI(Add) instruction
    match &instrs[0] {
        Inst::AluRRI {
            alu_op: AluOpImm::Add,
            rd,
            rs,
            imm,
        } => {
            assert_eq!(rd.to_reg().to_real_reg().unwrap().hw_enc(), 29); // Stack pointer
            assert_eq!(rs.to_real_reg().unwrap().hw_enc(), 29); // Stack pointer
            assert_eq!(*imm, 16);
        }
        _ => panic!("Expected AluRRI(Add) instruction for stack adjustment"),
    }

    // Test zero adjustment (should generate no instructions)
    let no_instrs = HexagonMachineDeps::gen_sp_reg_adjust(0);
    assert!(no_instrs.is_empty());
}

#[test]
fn test_return_instruction_generation() {
    use crate::isa::hexagon::inst::*;
    use crate::machinst::abi::FrameLayout;

    let hexagon_flags = create_hexagon_flags();
    let layout = FrameLayout {
        incoming_args_size: 0,
        setup_area_size: 0,
        clobbered_callee_saves: alloc::vec![],
        fixed_frame_storage_size: 0,
        outgoing_args_size: 0,
        tail_args_size: 0,
        clobber_size: 0,
        function_calls: crate::machinst::FunctionCalls::Regular,
        stackslots_size: 0,
        word_bytes: 4,
    };

    let ret_instrs = HexagonMachineDeps::gen_return(CallConv::SystemV, &hexagon_flags, &layout);

    assert_eq!(ret_instrs.len(), 1);

    // Should generate a Ret instruction (the jump to the link register is
    // implicit in emission, not an explicit register operand).
    match &ret_instrs[0] {
        Inst::Ret => {}
        _ => panic!("Expected Ret instruction for return"),
    }
}

#[test]
fn test_gen_move_instruction() {
    use crate::isa::hexagon::inst::*;
    use crate::machinst::Writable;

    let from_reg = crate::isa::hexagon::inst::gpr(5);
    let to_reg = Writable::from_reg(crate::isa::hexagon::inst::gpr(10));

    let move_inst = HexagonMachineDeps::gen_move(to_reg, from_reg, crate::ir::types::I32);

    // Should generate a Mov instruction
    match move_inst {
        Inst::Mov { rd, rm, .. } => {
            assert_eq!(rd.to_reg().to_real_reg().unwrap().hw_enc(), 10);
            assert_eq!(rm.to_real_reg().unwrap().hw_enc(), 5);
        }
        _ => panic!("Expected Mov instruction"),
    }
}

#[test]
fn test_gen_extend_instruction() {
    use crate::isa::hexagon::inst::*;
    use crate::machinst::Writable;

    let from_reg = crate::isa::hexagon::inst::gpr(3);
    let to_reg = Writable::from_reg(crate::isa::hexagon::inst::gpr(7));

    let signed_inst = HexagonMachineDeps::gen_extend(to_reg, from_reg, true, 8, 32);
    match signed_inst {
        Inst::Extend {
            rd,
            rn,
            signed,
            from_bits,
            to_bits,
        } => {
            assert_eq!(rd.to_reg().to_real_reg().unwrap().hw_enc(), 7);
            assert_eq!(rn.to_real_reg().unwrap().hw_enc(), 3);
            assert!(signed);
            assert_eq!(from_bits, 8);
            assert_eq!(to_bits, 32);
        }
        _ => panic!("Expected Extend instruction for signed extension"),
    }

    let unsigned_inst = HexagonMachineDeps::gen_extend(to_reg, from_reg, false, 16, 32);
    match unsigned_inst {
        Inst::Extend {
            signed, from_bits, ..
        } => {
            assert!(!signed);
            assert_eq!(from_bits, 16);
        }
        _ => panic!("Expected Extend instruction for unsigned extension"),
    }
}
