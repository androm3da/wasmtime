//! Simple verification test for Hexagon code generation

#[cfg(test)]
mod tests {
    use crate::Context;
    use crate::cursor::Cursor;
    use crate::ir::types;
    use crate::ir::{AbiParam, Function, InstBuilder, Signature, UserFuncName};
    use crate::isa::CallConv;
    use crate::isa::hexagon;
    use crate::settings::{self, Flags};
    use std::str::FromStr;
    use target_lexicon::Triple;

    #[test]
    fn test_hexagon_simple_add() {
        println!("Testing Hexagon simple addition...");

        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(types::I32));
        sig.params.push(AbiParam::new(types::I32));
        sig.returns.push(AbiParam::new(types::I32));

        let mut func = Function::with_name_signature(UserFuncName::testcase("add_test"), sig);

        let block0 = func.dfg.make_block();
        func.layout.append_block(block0);
        let v0 = func.dfg.append_block_param(block0, types::I32);
        let v1 = func.dfg.append_block_param(block0, types::I32);

        let mut pos = crate::cursor::FuncCursor::new(&mut func).at_first_insertion_point(block0);
        let v2 = pos.ins().iadd(v0, v1);
        pos.ins().return_(&[v2]);

        // Create Hexagon ISA
        let flag_builder = settings::builder();
        let triple = Triple::from_str("hexagon-unknown-linux-musl").unwrap();
        let isa_builder = hexagon::isa_builder(triple.clone());
        let isa = isa_builder.finish(Flags::new(flag_builder)).unwrap();

        // Compile the function
        let mut ctx = Context::for_function(func);
        match ctx.compile(&*isa, &mut Default::default()) {
            Ok(code) => {
                println!("✅ Hexagon compilation successful!");
                println!("   Code size: {} bytes", code.code_info().total_size);

                // Print first few bytes as hex
                let buffer = code.code_buffer();
                print!("   First 16 bytes: ");
                for i in 0..16.min(buffer.len()) {
                    print!("{:02x} ", buffer[i]);
                }
                println!();
            }
            Err(e) => {
                panic!("❌ Compilation failed: {:?}", e);
            }
        }
    }

    #[test]
    fn test_hexagon_constant() {
        println!("Testing Hexagon constant generation...");

        let mut sig = Signature::new(CallConv::SystemV);
        sig.returns.push(AbiParam::new(types::I32));

        let mut func = Function::with_name_signature(UserFuncName::testcase("const_test"), sig);

        let block0 = func.dfg.make_block();
        func.layout.append_block(block0);
        let mut pos = crate::cursor::FuncCursor::new(&mut func).at_first_insertion_point(block0);
        let v0 = pos.ins().iconst(types::I32, 0x42);
        pos.ins().return_(&[v0]);

        // Create Hexagon ISA
        let flag_builder = settings::builder();
        let triple = Triple::from_str("hexagon-unknown-linux-musl").unwrap();
        let isa_builder = hexagon::isa_builder(triple.clone());
        let isa = isa_builder.finish(Flags::new(flag_builder)).unwrap();

        // Compile the function
        let mut ctx = Context::for_function(func);
        match ctx.compile(&*isa, &mut Default::default()) {
            Ok(code) => {
                println!("✅ Hexagon constant compilation successful!");
                println!("   Code size: {} bytes", code.code_info().total_size);
            }
            Err(e) => {
                panic!("❌ Compilation failed: {:?}", e);
            }
        }
    }
}
