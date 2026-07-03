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

/// Regression test for code-review item #7: `compute_arg_locs` used to
/// assign register-pair (64-bit) arguments via a plain linear counter with
/// no even-register rounding, despite Hexagon's documented calling
/// convention placing 64-bit values in even-odd pairs (R1:R0, R3:R2,
/// R5:R4). E.g. `fn(i32, i64)` used to place the `i64` in R2:R1 (odd-even)
/// instead of the correct R3:R2 (even-odd); `next_x_reg` is now rounded up
/// to the next even register before assigning a multi-register value's
/// first register, burning the odd register left over from a preceding
/// 32-bit argument.
///
/// Uses `SigSet` (the same ABI-argument-location machinery real
/// compilation goes through) directly, without a full compile, to inspect
/// exactly which registers each argument's slots were assigned.
#[test]
fn test_i64_arg_uses_even_odd_register_pair() {
    use crate::ir::{AbiParam, Function, Signature, UserFuncName, types};
    use crate::machinst::{ABIArg, ABIArgSlot, SigSet};
    use crate::settings;
    use alloc::vec::Vec;

    let reg_slots = |args: &[ABIArg], idx: usize| -> Vec<u8> {
        match &args[idx] {
            ABIArg::Slots { slots, .. } => slots
                .iter()
                .map(|s| match s {
                    ABIArgSlot::Reg { reg, .. } => reg.hw_enc(),
                    ABIArgSlot::Stack { .. } => {
                        panic!("expected a register slot, got a stack slot")
                    }
                })
                .collect(),
            _ => panic!("expected ABIArg::Slots"),
        }
    };

    let flags = settings::Flags::new(settings::builder());

    // fn(i32, i64) -> i64: the i32 takes R0 (next_x_reg becomes 1, odd), so
    // the i64 must skip R1 and land in R3:R2, not R2:R1.
    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I64));
    sig.returns.push(AbiParam::new(types::I64));
    let func = Function::with_name_signature(UserFuncName::testcase("mixed"), sig.clone());

    // `SigSet::new` already interns `func.signature` (that's the only
    // signature it needs here, since this function has no callees).
    let sig_set = SigSet::new::<HexagonMachineDeps>(&func, &flags).unwrap();
    let abi_sig = sig_set.abi_sig_for_signature(&sig);
    let args = sig_set.args(abi_sig).to_vec();

    assert_eq!(reg_slots(&args, 0), vec![0], "i32 arg should be in R0");
    assert_eq!(
        reg_slots(&args, 1),
        vec![2, 3],
        "i64 arg should skip R1 and use R3:R2 (low=R2, high=R3)"
    );

    // fn(i64, i32): the i64 starts at an already-even register (R0), so no
    // rounding is needed, and the following i32 continues linearly at R2.
    let mut sig2 = Signature::new(CallConv::SystemV);
    sig2.params.push(AbiParam::new(types::I64));
    sig2.params.push(AbiParam::new(types::I32));
    let func2 = Function::with_name_signature(UserFuncName::testcase("mixed2"), sig2.clone());

    let sig_set2 = SigSet::new::<HexagonMachineDeps>(&func2, &flags).unwrap();
    let abi_sig2 = sig_set2.abi_sig_for_signature(&sig2);
    let args2 = sig_set2.args(abi_sig2).to_vec();

    assert_eq!(
        reg_slots(&args2, 0),
        vec![0, 1],
        "i64 arg should use R1:R0 (low=R0, high=R1) when already aligned"
    );
    assert_eq!(
        reg_slots(&args2, 1),
        vec![2],
        "i32 arg should continue at R2"
    );
}

/// Regression test for code-review item #8: when `gen_clobber_save`
/// relocates the setup area for a `tail` function needing extra incoming-
/// argument stack space (`tail_args_size > incoming_args_size`), it must
/// reload the *old* FP value to re-save it at the new location. Hexagon's
/// `gen_prologue_frame_setup` saves FP at the setup area's `+0` offset and
/// LR at `+4` (matching real Hexagon hardware's `allocframe`/`deallocframe`,
/// and riscv64's `+0`=FP layout that this code was adapted from). Before the
/// fix, the reload used `SPOffset(incoming_args_diff + 4)` (i.e. the old
/// *LR* slot) and stored that value as the new FP, silently substituting
/// the old LR value for the old FP value.
///
/// This drives `HexagonMachineDeps::gen_clobber_save` directly (as the
/// other tests in this file do for the sibling prologue/epilogue hooks) and
/// inspects the generated instruction sequence's load offset.
#[test]
fn test_clobber_save_tail_call_reloads_correct_fp_slot() {
    use crate::isa::hexagon::inst::*;
    use crate::machinst::abi::FrameLayout;

    let builder = settings::builder();
    let flags = settings::Flags::new(builder);

    // A `tail`-convention function whose `tail_args_size` (8) exceeds its
    // `incoming_args_size` (0), forcing the setup-area-relocation path, with
    // `setup_area_size > 0` so the FP/LR save-slot code actually runs.
    let layout = FrameLayout {
        incoming_args_size: 0,
        tail_args_size: 8,
        setup_area_size: 8,
        clobbered_callee_saves: alloc::vec![],
        fixed_frame_storage_size: 0,
        outgoing_args_size: 0,
        clobber_size: 0,
        function_calls: crate::machinst::FunctionCalls::Regular,
        stackslots_size: 0,
        word_bytes: 4,
    };

    let insts = HexagonMachineDeps::gen_clobber_save(CallConv::Tail, &flags, &layout);

    // Expect: sp -= 8; store lr at sp+4; load fp from sp+<old-fp-offset>;
    // store fp at sp+0; fp = sp. The old FP was saved (by
    // `gen_prologue_frame_setup`) at `+0` within the *old* setup area, which
    // is now at `sp + incoming_args_diff` (== `sp + 8`), so the reload must
    // read from `sp + 8 + 0 = sp + 8`, not `sp + 12` (which holds the old
    // LR, not the old FP).
    let mut found_fp_reload = false;
    for inst in insts.iter() {
        if let Inst::Load {
            op: LoadOp::Lw,
            rd,
            mem: AMode::SPOffset(offset),
        } = inst
        {
            if rd.to_reg().to_real_reg().unwrap().hw_enc() == 30 {
                assert_eq!(
                    *offset, 8,
                    "old FP must be reloaded from sp+8 (old setup area's +0 \
                     offset, after the sp -= 8 relocation adjustment), not \
                     sp+12 (which holds the old LR, not the old FP)"
                );
                found_fp_reload = true;
            }
        }
    }
    assert!(
        found_fp_reload,
        "expected a Load into the frame-pointer register (R30) among the \
         clobber-save instructions"
    );

    // Also sanity-check the surrounding sequence shape: a store of LR to
    // the new sp+4, and a store of the (reloaded) FP to sp+0.
    let stores_lr_at_4 = insts.iter().any(|inst| {
        matches!(
            inst,
            Inst::Store {
                op: StoreOp::Sw,
                mem: AMode::SPOffset(4),
                src,
            } if src.to_real_reg().unwrap().hw_enc() == 31
        )
    });
    assert!(stores_lr_at_4, "expected LR to be re-stored at sp+4");

    let stores_fp_at_0 = insts.iter().any(|inst| {
        matches!(
            inst,
            Inst::Store {
                op: StoreOp::Sw,
                mem: AMode::SPOffset(0),
                src,
            } if src.to_real_reg().unwrap().hw_enc() == 30
        )
    });
    assert!(stores_fp_at_0, "expected FP to be re-stored at sp+0");
}
