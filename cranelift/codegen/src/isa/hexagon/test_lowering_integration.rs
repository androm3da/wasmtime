//! Integration tests for Hexagon lowering functionality.
//!
//! Most of the old tests here constructed removed `Inst` variants (`Add`/
//! `AddImm`/`Sub`/`LoadWord`/`StoreWord`/`Fadd32`/`Fsub32`/`Fmul32`/`And`/
//! `Or`/`Xor`/`ShlImm`/`ShrImm`/`SarImm`/`LoadHalf`/`LoadByte`/`StoreHalf`/
//! `StoreByte`/`JumpReg`/`Move`) and a removed `MemArg` struct, then only
//! asserted the construction matched its own `matches!` pattern -- no real
//! behavior was exercised, and the current `Inst` shape (`AluRRR`/`AluRRI`/
//! `Load`/`Store`/`SfAlu`/`Mov`/...) is already covered by `test_arithmetic`,
//! `test_review_fixes` and `test_encoding`. The two tests kept below don't
//! touch `Inst` internals at all -- they check public backend properties and
//! register helper functions -- and have no overlap with `test_lowering`'s
//! ISA-construction/dispatch checks.

use crate::isa::hexagon::inst::*;
use crate::isa::hexagon::settings::Flags as HexagonFlags;
use crate::isa::{TargetIsa, hexagon::HexagonBackend};
use crate::machinst::Writable;
use crate::settings;
use target_lexicon::{Architecture, Triple};

fn create_hexagon_backend() -> HexagonBackend {
    let triple = Triple::unknown();
    let triple = Triple {
        architecture: Architecture::Hexagon,
        ..triple
    };
    let builder = settings::builder();
    let shared_flags = settings::Flags::new(builder);
    let hex_builder = crate::isa::hexagon::settings::builder();
    let isa_flags = HexagonFlags::new(&shared_flags, &hex_builder);
    HexagonBackend::new_with_flags(triple, shared_flags, isa_flags)
}

#[test]
fn test_backend_properties() {
    let backend = create_hexagon_backend();

    assert_eq!(backend.name(), "hexagon");
    assert_eq!(backend.triple().architecture, Architecture::Hexagon);

    // Dynamic vector bytes (HVX vectors).
    assert_eq!(backend.dynamic_vector_bytes(crate::ir::types::I32), 64);

    let alignment = backend.function_alignment();
    assert_eq!(alignment.minimum, 4);
    assert_eq!(alignment.preferred, 4);

    assert_eq!(backend.page_size_align_log2(), 12); // 4KB pages
}

#[test]
fn test_register_helper_functions() {
    let r0 = r0();
    let sp = stack_reg();
    let fp = fp_reg();
    let lr = link_reg();

    assert_eq!(r0.to_real_reg().unwrap().hw_enc(), 0);
    assert_eq!(sp.to_real_reg().unwrap().hw_enc(), 29); // R29 is stack pointer
    assert_eq!(fp.to_real_reg().unwrap().hw_enc(), 30); // R30 is frame pointer
    assert_eq!(lr.to_real_reg().unwrap().hw_enc(), 31); // R31 is link register

    let wr0 = writable_r0();
    let wr_sp = writable_stack_reg();

    assert_eq!(wr0.to_reg().to_real_reg().unwrap().hw_enc(), 0);
    assert_eq!(wr_sp.to_reg().to_real_reg().unwrap().hw_enc(), 29);

    // Sanity-check the pinned-vreg convention that all the above rely on:
    // low-numbered virtual register indices (< PINNED_VREGS) map directly to
    // real GPRs, so `.to_real_reg()` succeeds without going through regalloc.
    let wr_custom = Writable::from_reg(gpr(5));
    assert_eq!(wr_custom.to_reg().to_real_reg().unwrap().hw_enc(), 5);
}
