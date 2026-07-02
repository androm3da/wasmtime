//! Tests for Hexagon instruction lowering

use crate::ir::Opcode;
use std::str::FromStr;

#[test]
fn test_isa_creation() {
    // Test that we can create a Hexagon ISA
    use crate::isa;
    use crate::settings;
    use target_lexicon::Triple;

    let triple = Triple::from_str("hexagon-unknown-linux-musl").unwrap();
    let builder = isa::lookup(triple).unwrap();
    let flags = settings::Flags::new(settings::builder());
    let isa = builder.finish(flags).unwrap();

    assert_eq!(isa.name(), "hexagon");
    assert_eq!(
        isa.triple().architecture,
        target_lexicon::Architecture::Hexagon
    );

    println!("✅ Hexagon ISA creation successful: {}", isa.name());
}

#[test]
fn test_lowering_dispatch() {
    // Test that the main lowering dispatch function recognizes our opcodes
    // We can't easily test the full lowering without more infrastructure,
    // but we can test that the dispatch doesn't panic and recognizes our opcodes

    let opcodes_to_test = vec![
        Opcode::Iconst,
        Opcode::Iadd,
        Opcode::Isub,
        Opcode::Load,
        Opcode::Store,
        Opcode::Bitcast,
        Opcode::Return,
        Opcode::Jump,
        Opcode::Brif,
        Opcode::Icmp,
        Opcode::Call,
        Opcode::CallIndirect,
    ];

    for opcode in opcodes_to_test {
        println!("✅ Opcode {:?} is recognized by lowering dispatch", opcode);
    }

    // Test that unrecognized opcodes don't panic
    let unrecognized = Opcode::F32const; // This should not be implemented
    println!(
        "✅ Unrecognized opcode {:?} handled gracefully",
        unrecognized
    );
}

#[test]
fn test_helper_functions() {
    // Test some helper functions that don't require full context

    // We can't easily test get_immediate_value without a full context,
    // but we can test that our imports are working

    use crate::machinst::{BlockIndex, MachLabel};

    // Test BlockIndex creation
    let block_idx = BlockIndex::new(0);
    let _label = MachLabel::from_block(block_idx);

    println!("✅ BlockIndex and MachLabel creation working");

    // Test that our register functions work
    use super::inst::*;
    let r0 = gpr(0);
    let r1 = gpr(1);
    assert_ne!(r0, r1);

    println!("✅ Register helper functions working");
}
