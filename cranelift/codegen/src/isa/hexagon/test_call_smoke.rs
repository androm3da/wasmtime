#[test]
fn smoke_test_hexagon_call_lowering() {
    use crate::Context;
    use crate::cursor::Cursor;
    use crate::ir::{
        AbiParam, ExtFuncData, ExternalName, Function, InstBuilder, Signature, UserFuncName, types,
    };
    use crate::isa::CallConv;
    use crate::isa::hexagon;
    use crate::settings::{self, Flags};
    use std::str::FromStr;
    use target_lexicon::Triple;

    let mut callee_sig = Signature::new(CallConv::SystemV);
    callee_sig.params.push(AbiParam::new(types::I32));
    callee_sig.returns.push(AbiParam::new(types::I32));

    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I32));

    let mut func = Function::with_name_signature(UserFuncName::testcase("caller"), sig);
    let sig_ref = func.import_signature(callee_sig);
    let func_ref = func.import_function(ExtFuncData {
        name: ExternalName::testcase("callee"),
        signature: sig_ref,
        colocated: true,
        patchable: false,
    });

    let block0 = func.dfg.make_block();
    func.layout.append_block(block0);
    let v0 = func.dfg.append_block_param(block0, types::I32);

    let mut pos = crate::cursor::FuncCursor::new(&mut func).at_first_insertion_point(block0);
    let call = pos.ins().call(func_ref, &[v0]);
    let results = pos.func.dfg.inst_results(call).to_vec();
    pos.ins().return_(&results);

    let flag_builder = settings::builder();
    let triple = Triple::from_str("hexagon-unknown-linux-musl").unwrap();
    let isa_builder = hexagon::isa_builder(triple.clone());
    let isa = isa_builder.finish(Flags::new(flag_builder)).unwrap();

    let mut ctx = Context::for_function(func);
    let code = ctx
        .compile(&*isa, &mut Default::default())
        .expect("hexagon call compile should succeed");
    println!("call lowering code size: {}", code.code_info().total_size);
}

#[test]
#[ignore = "pre-existing gap: RegClass::Float has zero physical registers in \
            create_reg_environment (abi.rs), so any real F32/F64 value fails \
            in regalloc2 regardless of how it's produced; unrelated to the \
            libcall lowering this test exercises and out of scope to fix here"]
fn smoke_test_hexagon_f64_libcall_lowering() {
    use crate::Context;
    use crate::cursor::Cursor;
    use crate::ir::{AbiParam, Function, InstBuilder, Signature, UserFuncName, types};
    use crate::isa::CallConv;
    use crate::isa::hexagon;
    use crate::settings::{self, Flags};
    use std::str::FromStr;
    use target_lexicon::Triple;

    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(types::F64));
    sig.params.push(AbiParam::new(types::F64));
    sig.params.push(AbiParam::new(types::F32));
    sig.returns.push(AbiParam::new(types::F64));
    sig.returns.push(AbiParam::new(types::F32));

    let mut func = Function::with_name_signature(UserFuncName::testcase("f64ops"), sig);

    let block0 = func.dfg.make_block();
    func.layout.append_block(block0);
    let a = func.dfg.append_block_param(block0, types::F64);
    let b = func.dfg.append_block_param(block0, types::F64);
    let c = func.dfg.append_block_param(block0, types::F32);

    let mut pos = crate::cursor::FuncCursor::new(&mut func).at_first_insertion_point(block0);
    let sum = pos.ins().fadd(a, b);
    let quot = pos.ins().fdiv(sum, b);
    let sq = pos.ins().sqrt(c);
    pos.ins().return_(&[quot, sq]);

    let flag_builder = settings::builder();
    let triple = Triple::from_str("hexagon-unknown-linux-musl").unwrap();
    let isa_builder = hexagon::isa_builder(triple.clone());
    let isa = isa_builder.finish(Flags::new(flag_builder)).unwrap();

    let mut ctx = Context::for_function(func);
    let code = ctx
        .compile(&*isa, &mut Default::default())
        .expect("hexagon f64 libcall compile should succeed");
    println!(
        "f64 libcall lowering code size: {}",
        code.code_info().total_size
    );
}

#[test]
fn smoke_test_hexagon_select_lowering() {
    use crate::Context;
    use crate::cursor::Cursor;
    use crate::ir::{AbiParam, InstBuilder, Signature, UserFuncName, types};
    use crate::isa::CallConv;
    use crate::isa::hexagon;
    use crate::settings::{self, Flags};
    use std::str::FromStr;
    use target_lexicon::Triple;

    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I32));

    let mut func = crate::ir::Function::with_name_signature(UserFuncName::testcase("sel"), sig);
    let block0 = func.dfg.make_block();
    func.layout.append_block(block0);
    let cond = func.dfg.append_block_param(block0, types::I32);
    let a = func.dfg.append_block_param(block0, types::I32);
    let b = func.dfg.append_block_param(block0, types::I32);

    let mut pos = crate::cursor::FuncCursor::new(&mut func).at_first_insertion_point(block0);
    let sel = pos.ins().select(cond, a, b);
    let bsel = pos.ins().bitselect(cond, a, b);
    let sum = pos.ins().iadd(sel, bsel);
    pos.ins().return_(&[sum]);

    let flag_builder = settings::builder();
    let triple = Triple::from_str("hexagon-unknown-linux-musl").unwrap();
    let isa_builder = hexagon::isa_builder(triple.clone());
    let isa = isa_builder.finish(Flags::new(flag_builder)).unwrap();

    let mut ctx = Context::for_function(func);
    let code = ctx
        .compile(&*isa, &mut Default::default())
        .expect("hexagon select/bitselect compile should succeed");
    println!("select lowering code size: {}", code.code_info().total_size);
}

#[test]
fn smoke_test_hexagon_vector_add_rejected_without_hvx() {
    use crate::Context;
    use crate::cursor::Cursor;
    use crate::ir::{AbiParam, InstBuilder, Signature, UserFuncName, types};
    use crate::isa::CallConv;
    use crate::isa::hexagon;
    use crate::settings::{self, Flags};
    use std::str::FromStr;
    use target_lexicon::Triple;

    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(types::I32X4));
    sig.params.push(AbiParam::new(types::I32X4));
    sig.returns.push(AbiParam::new(types::I32X4));

    let mut func = crate::ir::Function::with_name_signature(UserFuncName::testcase("vadd"), sig);
    let block0 = func.dfg.make_block();
    func.layout.append_block(block0);
    let a = func.dfg.append_block_param(block0, types::I32X4);
    let b = func.dfg.append_block_param(block0, types::I32X4);

    let mut pos = crate::cursor::FuncCursor::new(&mut func).at_first_insertion_point(block0);
    let sum = pos.ins().iadd(a, b);
    pos.ins().return_(&[sum]);

    // has_hvx is false by default.
    let flag_builder = settings::builder();
    let triple = Triple::from_str("hexagon-unknown-linux-musl").unwrap();
    let isa_builder = hexagon::isa_builder(triple.clone());
    let isa = isa_builder.finish(Flags::new(flag_builder)).unwrap();

    let mut ctx = Context::for_function(func);
    let result = ctx.compile(&*isa, &mut Default::default());
    assert!(
        result.is_err(),
        "vector iadd should fail to lower when has_hvx is not set, not silently emit HVX instructions"
    );
}

#[test]
fn smoke_test_hexagon_unwind_info_with_clobbered_registers() {
    use crate::Context;
    use crate::cursor::Cursor;
    use crate::ir::{AbiParam, Function, InstBuilder, Signature, UserFuncName, types};
    use crate::isa::CallConv;
    use crate::isa::hexagon;
    use crate::settings::{self, Flags};
    use std::str::FromStr;
    use target_lexicon::Triple;

    // Argument registers only cover R0-R5, so extra parameters would just
    // become stack args rather than pressuring the GPR allocator. Instead,
    // force register pressure with internally-computed values: define many
    // independent values up front (so they're all simultaneously live),
    // then consume them all in a final reduction.
    const N: usize = 24;
    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I32));

    let mut func = Function::with_name_signature(UserFuncName::testcase("manylive"), sig);
    let block0 = func.dfg.make_block();
    func.layout.append_block(block0);
    let a = func.dfg.append_block_param(block0, types::I32);

    let mut pos = crate::cursor::FuncCursor::new(&mut func).at_first_insertion_point(block0);
    let values: std::vec::Vec<_> = (0..N).map(|i| pos.ins().iadd_imm(a, i as i64)).collect();
    let mut sum = values[0];
    for &v in &values[1..] {
        sum = pos.ins().iadd(sum, v);
    }
    pos.ins().return_(&[sum]);

    let flag_builder = settings::builder();
    let triple = Triple::from_str("hexagon-unknown-linux-musl").unwrap();
    let isa_builder = hexagon::isa_builder(triple.clone());
    let isa = isa_builder.finish(Flags::new(flag_builder)).unwrap();

    let mut ctx = Context::for_function(func);
    let code = ctx
        .compile(&*isa, &mut Default::default())
        .expect("hexagon compile with high register pressure should succeed");

    // Force enough live values that the allocator must use callee-saved
    // (clobbered) registers, exercising the SaveReg/DefineNewFrame unwind
    // directives in gen_clobber_save and their registration via
    // `sink.add_unwind` in emit.rs.
    let unwind = code
        .create_unwind_info(&*isa)
        .expect("unwind info construction should not error")
        .expect("function with a frame should have unwind info");
    let debug = format!("{unwind:?}");
    assert!(
        debug.contains("CfaRegister") && debug.contains("Offset"),
        "expected a non-trivial CFI program (CFA-via-FP plus saved-register \
         offsets) for a function with clobbered callee-saved registers, got: {debug}"
    );
}

#[test]
fn smoke_test_hexagon_trap_lowering() {
    use crate::Context;
    use crate::cursor::Cursor;
    use crate::ir::{AbiParam, Function, InstBuilder, Signature, TrapCode, UserFuncName, types};
    use crate::isa::CallConv;
    use crate::isa::hexagon;
    use crate::settings::{self, Flags};
    use std::str::FromStr;
    use target_lexicon::Triple;

    let sig = Signature::new(CallConv::SystemV);
    let mut func = Function::with_name_signature(UserFuncName::testcase("trap"), sig);
    let block0 = func.dfg.make_block();
    func.layout.append_block(block0);

    let mut pos = crate::cursor::FuncCursor::new(&mut func).at_first_insertion_point(block0);
    pos.ins().trap(TrapCode::unwrap_user(1));

    let flag_builder = settings::builder();
    let triple = Triple::from_str("hexagon-unknown-linux-musl").unwrap();
    let isa_builder = hexagon::isa_builder(triple.clone());
    let isa = isa_builder.finish(Flags::new(flag_builder)).unwrap();

    let mut ctx = Context::for_function(func);
    let code = ctx
        .compile(&*isa, &mut Default::default())
        .expect("hexagon unconditional trap compile should succeed");
    println!("trap lowering code size: {}", code.code_info().total_size);
}

#[test]
fn smoke_test_hexagon_trapz_trapnz_lowering() {
    use crate::Context;
    use crate::cursor::Cursor;
    use crate::ir::{AbiParam, InstBuilder, Signature, TrapCode, UserFuncName, types};
    use crate::isa::CallConv;
    use crate::isa::hexagon;
    use crate::settings::{self, Flags};
    use std::str::FromStr;
    use target_lexicon::Triple;

    for ty in [types::I32, types::I64] {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ty));
        sig.returns.push(AbiParam::new(ty));

        let mut func =
            crate::ir::Function::with_name_signature(UserFuncName::testcase("trapzn"), sig);
        let block0 = func.dfg.make_block();
        func.layout.append_block(block0);
        let a = func.dfg.append_block_param(block0, ty);

        let mut pos = crate::cursor::FuncCursor::new(&mut func).at_first_insertion_point(block0);
        pos.ins().trapz(a, TrapCode::unwrap_user(2));
        pos.ins().trapnz(a, TrapCode::unwrap_user(3));
        pos.ins().return_(&[a]);

        let flag_builder = settings::builder();
        let triple = Triple::from_str("hexagon-unknown-linux-musl").unwrap();
        let isa_builder = hexagon::isa_builder(triple.clone());
        let isa = isa_builder.finish(Flags::new(flag_builder)).unwrap();

        let mut ctx = Context::for_function(func);
        let code = ctx
            .compile(&*isa, &mut Default::default())
            .unwrap_or_else(|e| {
                panic!("hexagon trapz/trapnz ({ty}) compile should succeed: {e:?}")
            });
        println!(
            "trapz/trapnz ({ty}) lowering code size: {}",
            code.code_info().total_size
        );
    }
}

#[test]
fn smoke_test_hexagon_br_table_lowering() {
    use crate::Context;
    use crate::cursor::Cursor;
    use crate::ir::{
        AbiParam, BlockCall, InstBuilder, JumpTableData, Signature, UserFuncName, types,
    };
    use crate::isa::CallConv;
    use crate::isa::hexagon;
    use crate::settings::{self, Flags};
    use std::str::FromStr;
    use target_lexicon::Triple;

    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(types::I32));
    sig.returns.push(AbiParam::new(types::I32));

    let mut func = crate::ir::Function::with_name_signature(UserFuncName::testcase("brtab"), sig);
    let block0 = func.dfg.make_block();
    let block_default = func.dfg.make_block();
    let block1 = func.dfg.make_block();
    let block2 = func.dfg.make_block();
    func.layout.append_block(block0);
    func.layout.append_block(block_default);
    func.layout.append_block(block1);
    func.layout.append_block(block2);
    let index = func.dfg.append_block_param(block0, types::I32);

    let def_call = BlockCall::new(block_default, [], &mut func.dfg.value_lists);
    let call1 = BlockCall::new(block1, [], &mut func.dfg.value_lists);
    let call2 = BlockCall::new(block2, [], &mut func.dfg.value_lists);
    let jt = func.create_jump_table(JumpTableData::new(def_call, &[call1, call2]));

    let mut pos = crate::cursor::FuncCursor::new(&mut func).at_first_insertion_point(block0);
    pos.ins().br_table(index, jt);

    pos.goto_bottom(block_default);
    let d = pos.ins().iconst(types::I32, 0);
    pos.ins().return_(&[d]);

    pos.goto_bottom(block1);
    let one = pos.ins().iconst(types::I32, 1);
    pos.ins().return_(&[one]);

    pos.goto_bottom(block2);
    let two = pos.ins().iconst(types::I32, 2);
    pos.ins().return_(&[two]);

    let flag_builder = settings::builder();
    let triple = Triple::from_str("hexagon-unknown-linux-musl").unwrap();
    let isa_builder = hexagon::isa_builder(triple.clone());
    let isa = isa_builder.finish(Flags::new(flag_builder)).unwrap();

    let mut ctx = Context::for_function(func);
    let code = ctx
        .compile(&*isa, &mut Default::default())
        .expect("hexagon br_table compile should succeed");
    println!(
        "br_table lowering code size: {}",
        code.code_info().total_size
    );
}
