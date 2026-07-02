//! Hexagon Instruction Set Architecture.

use crate::dominator_tree::DominatorTree;
use crate::ir;
use crate::ir::{Function, Type};
use crate::isa::hexagon::settings as hexagon_settings;
#[cfg(feature = "unwind")]
use crate::isa::unwind::{UnwindInfo, systemv};
use crate::isa::{
    Builder as IsaBuilder, FunctionAlignment, IsaFlagsHashKey, OwnedTargetIsa, TargetIsa,
};
use crate::machinst::{
    CompiledCode, CompiledCodeStencil, MachTextSectionBuilder, Reg, SigSet, TextSectionBuilder,
    VCode, compile,
};
use crate::result::CodegenResult;
use crate::settings::{self as shared_settings, Flags};
use alloc::{boxed::Box, vec::Vec};
use core::fmt;
use cranelift_control::ControlPlane;
use std::string::String;
use target_lexicon::{Architecture, Triple};

mod abi;
pub(crate) mod inst;
mod lower;

mod settings;
// NB: most of the `test_*` submodules that used to be declared here tested
// the internals of the hand-written `Inst` enum that this ISLE-based backend
// replaces. See `upstreaming_todo_jul1.md` for the disposition of each one
// (kept/adapted as `.clif` filetests, or dropped as superseded).
//
// `test_call_smoke` and `test_verify` are exceptions: they only exercise the
// public `Context::compile` pipeline (no `Inst`-enum internals), so they're
// re-wired in directly rather than waiting on the full test-suite rework.
#[cfg(test)]
mod test_call_smoke;
#[cfg(test)]
mod test_verify;
// `test_abi_calling_convention` mostly tests the public `ABIMachineSpec`
// static methods on `HexagonMachineDeps`; the handful of tests that touched
// `Inst` internals have been adapted to the current `MInst` enum shape.
#[cfg(test)]
mod test_abi_calling_convention;
// `test_lowering` exercises ISA construction and a couple of low-level
// register/helper sanity checks; adapted to the current `inst` module API.
#[cfg(test)]
mod test_lowering;
// `test_encoding` checks binary instruction encoding against `llvm-mc`
// golden values, ported from `Inst`-round-trip checks to the current
// `MInst` enum shape and `inst::encode` helpers.
#[cfg(test)]
mod test_encoding;
// `test_review_fixes` is a regression suite for a past code-review defect in
// the scalar load/store encoders; the other two defects it originally
// covered (an HVX immediate-splat truncation and register-field
// conflation) were specific to `Inst` variants that no longer exist.
#[cfg(test)]
mod test_review_fixes;
// `test_arithmetic_correctness` pins the (intentionally Rs/Rt-swapped)
// `Sub` encoding against `llvm-mc` golden values; the `Sub64` and fuzzer-
// libcall-dispatch defects it originally covered don't have equivalents in
// the current backend (no 64-bit integer lowering yet; the fuzzer's
// libcall dispatch lives outside `isa::hexagon`).
#[cfg(test)]
mod test_arithmetic_correctness;
// `test_arithmetic` exercises register-class mapping, operand collection
// (including a register-allocation write-back regression) and basic
// `MachInst` properties; adapted to the current `MInst` enum shape (the
// old hand-written per-op `Inst` variants like `Add`/`Add64`/`Fadd32` are
// gone, unified into `AluRRR`/`SfAlu`/libcalls respectively).
#[cfg(test)]
mod test_arithmetic;
// `test_comparisons` exercises operand collection and basic `MachInst`
// properties for `CmpRR`/`CmpRI`; the old dedicated `Select`/`BMask`/
// `BitSelect` `Inst` variants it also covered no longer exist (those ops
// are now lowered as compositions of `AluRRR`, not standalone variants).
#[cfg(test)]
mod test_comparisons;
// `test_hvx_lowering` exercises HVX vector-instruction operand collection,
// golden-value encodings and pseudo-instruction expansion length; the old
// version tested a removed `Inst` shape (`VAdd`/`VSplat{imm}`/etc. with a
// dedicated `VectorElementSize` enum) and wrongly assumed every HVX
// instruction is 4 bytes, which does not hold for `VecLoad`/`VecStore`.
#[cfg(test)]
mod test_hvx_lowering;
// `test_lowering_integration` originally constructed removed `Inst` variants
// and only asserted the construction matched its own pattern (no real
// behavior exercised); the two tests kept here check public backend
// properties and register helper functions instead, with no overlap with
// `test_lowering`'s ISA-construction/dispatch checks.
#[cfg(test)]
mod test_lowering_integration;

use self::inst::EmitInfo;

/// A Hexagon backend.
pub struct HexagonBackend {
    triple: Triple,
    flags: shared_settings::Flags,
    isa_flags: hexagon_settings::Flags,
}

impl HexagonBackend {
    /// Create a new Hexagon backend with the given (shared) flags.
    pub fn new_with_flags(
        triple: Triple,
        flags: shared_settings::Flags,
        isa_flags: hexagon_settings::Flags,
    ) -> HexagonBackend {
        HexagonBackend {
            triple,
            flags,
            isa_flags,
        }
    }

    /// This performs lowering to VCode, register-allocates the code, computes block layout and
    /// finalizes branches. The result is ready for binary emission.
    fn compile_vcode(
        &self,
        func: &Function,
        domtree: &DominatorTree,
        ctrl_plane: &mut ControlPlane,
    ) -> CodegenResult<(VCode<inst::Inst>, regalloc2::Output)> {
        let emit_info = EmitInfo::new(self.isa_flags.clone());
        let sigs = SigSet::new::<abi::HexagonMachineDeps>(func, &self.flags)?;
        let abi = abi::HexagonCallee::new(func, self, &self.isa_flags, &sigs)?;
        compile::compile::<HexagonBackend>(func, domtree, self, abi, emit_info, sigs, ctrl_plane)
    }
}

impl TargetIsa for HexagonBackend {
    fn compile_function(
        &self,
        func: &Function,
        domtree: &DominatorTree,
        want_disasm: bool,
        ctrl_plane: &mut ControlPlane,
    ) -> CodegenResult<CompiledCodeStencil> {
        let (vcode, regalloc_result) = self.compile_vcode(func, domtree, ctrl_plane)?;

        let want_disasm = want_disasm || log::log_enabled!(log::Level::Debug);
        let emit_result = vcode.emit(&regalloc_result, want_disasm, &self.flags, ctrl_plane);
        let value_labels_ranges = emit_result.value_labels_ranges;
        let buffer = emit_result.buffer;

        if let Some(disasm) = emit_result.disasm.as_ref() {
            log::debug!("disassembly:\n{disasm}");
        }

        Ok(CompiledCodeStencil {
            buffer,
            vcode: emit_result.disasm,
            value_labels_ranges,
            bb_starts: emit_result.bb_offsets,
            bb_edges: emit_result.bb_edges,
        })
    }

    fn name(&self) -> &'static str {
        "hexagon"
    }

    fn dynamic_vector_bytes(&self, _dynamic_ty: ir::Type) -> u32 {
        // HVX vector length can be 64 or 128 bytes depending on configuration
        64 // Default to 64-byte vectors for now
    }

    fn triple(&self) -> &Triple {
        &self.triple
    }

    fn flags(&self) -> &shared_settings::Flags {
        &self.flags
    }

    fn isa_flags(&self) -> Vec<shared_settings::Value> {
        self.isa_flags.iter().collect()
    }

    fn isa_flags_hash_key(&self) -> IsaFlagsHashKey<'_> {
        IsaFlagsHashKey(self.isa_flags.hash_key())
    }

    #[cfg(feature = "unwind")]
    fn emit_unwind_info(
        &self,
        result: &CompiledCode,
        kind: crate::isa::unwind::UnwindInfoKind,
    ) -> CodegenResult<Option<crate::isa::unwind::UnwindInfo>> {
        use crate::isa::unwind::UnwindInfoKind;
        Ok(match kind {
            UnwindInfoKind::SystemV => {
                let mapper = self::inst::unwind::systemv::RegisterMapper;
                Some(UnwindInfo::SystemV(
                    crate::isa::unwind::systemv::create_unwind_info_from_insts(
                        &result.buffer.unwind_info[..],
                        result.buffer.data().len(),
                        &mapper,
                    )?,
                ))
            }
            UnwindInfoKind::Windows => None,
            _ => None,
        })
    }

    #[cfg(feature = "unwind")]
    fn create_systemv_cie(&self) -> Option<gimli::write::CommonInformationEntry> {
        Some(inst::unwind::systemv::create_cie())
    }

    fn text_section_builder(&self, num_funcs: usize) -> Box<dyn TextSectionBuilder> {
        Box::new(MachTextSectionBuilder::<inst::Inst>::new(num_funcs))
    }

    #[cfg(feature = "unwind")]
    fn map_regalloc_reg_to_dwarf(&self, reg: Reg) -> Result<u16, systemv::RegisterMappingError> {
        inst::unwind::systemv::map_reg(reg).map(|r| r.0)
    }

    fn function_alignment(&self) -> FunctionAlignment {
        // Hexagon instructions are 4-byte aligned
        FunctionAlignment {
            minimum: 4,
            preferred: 4,
        }
    }

    fn page_size_align_log2(&self) -> u8 {
        // Hexagon typically uses 4KB pages
        debug_assert_eq!(1 << 12, 0x1000);
        12
    }

    #[cfg(feature = "disas")]
    fn to_capstone(&self) -> Result<capstone::Capstone, capstone::Error> {
        // Capstone doesn't currently support Hexagon
        Err(capstone::Error::UnsupportedArch)
    }

    fn pretty_print_reg(&self, reg: Reg, _size: u8) -> String {
        inst::regs::pretty_print_reg(reg)
    }

    fn has_native_fma(&self) -> bool {
        // Hexagon doesn't have native FMA in baseline
        false
    }

    fn has_round(&self) -> bool {
        // Hexagon doesn't have native rounding instructions in baseline
        false
    }

    fn has_blendv_lowering(&self, _: Type) -> bool {
        false
    }

    fn has_x86_pshufb_lowering(&self) -> bool {
        false
    }

    fn has_x86_pmulhrsw_lowering(&self) -> bool {
        false
    }

    fn has_x86_pmaddubsw_lowering(&self) -> bool {
        false
    }

    fn default_argument_extension(&self) -> ir::ArgumentExtension {
        // Hexagon sign-extends smaller-than-32-bit values
        ir::ArgumentExtension::Sext
    }
}

impl fmt::Display for HexagonBackend {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("HexagonBackend")
            .field("name", &self.name())
            .field("triple", &self.triple())
            .field("flags", &format!("{}", self.flags()))
            .finish()
    }
}

/// Create a new `isa::Builder`.
pub fn isa_builder(triple: Triple) -> IsaBuilder {
    match triple.architecture {
        Architecture::Hexagon => {}
        _ => unreachable!(),
    }
    IsaBuilder::new(triple, hexagon_settings::builder(), isa_constructor)
}

fn isa_constructor(
    triple: Triple,
    shared_flags: Flags,
    builder: &shared_settings::Builder,
) -> CodegenResult<OwnedTargetIsa> {
    let isa_flags = hexagon_settings::Flags::new(&shared_flags, builder);

    let backend = HexagonBackend::new_with_flags(triple, shared_flags, isa_flags);
    Ok(backend.wrapped())
}
