#!/usr/bin/env python3

# Excludes:
#
# - test-programs: just programs used in tests.
#
# - wasmtime-wasi-nn: mutually-exclusive features that aren't available for all
#   targets, needs its own CI job.
#
# - wasmtime-wasi-tls: the openssl dependency does not play nice with
#   cross compilation. This crate is tested in a separate CI job.
#
# - wasmtime-fuzzing: enabling all features brings in OCaml which is a pain to
#   configure for all targets, so it has its own CI job.
#
# - wasm-spec-interpreter: brings in OCaml which is a pain to configure for all
#   targets, tested as part of the wastime-fuzzing CI job.
#
# - calculator (under examples/wasip2-plugins): an example that's tested separately.
#
# - cranelift-isle-veri. requires an SMT solver (z3 or cvc5)

import subprocess
import sys
import os

target = os.environ.get('CARGO_BUILD_TARGET', '')

# For hexagon, we try broader compilation with linux-raw-sys 0.12.1 hexagon support,
# but fall back to cranelift-codegen only if other dependencies still fail.
if target == 'hexagon-unknown-linux-musl':
    # First try compiling more packages to test linux-raw-sys support
    args = ['cargo', 'check', '-p', 'cranelift-codegen', '-p', 'wasmtime-environ', '--features', 'hexagon,std']
    args.append('-Zbuild-std=core,alloc,std')
    args.extend(sys.argv[1:])

    result = subprocess.run(args)
    if result.returncode != 0:
        # Fall back to cranelift-codegen only if broader compilation fails
        args = ['cargo', 'check', '-p', 'cranelift-codegen', '--features', 'hexagon,std']
        args.append('-Zbuild-std=core,alloc,std')
        args.extend(sys.argv[1:])
        result = subprocess.run(args)
        if result.returncode != 0:
            sys.exit(result.returncode)

    # Then run unit tests on host (no cross-compilation)
    # Clear the target environment variable to run on host
    host_env = os.environ.copy()
    if 'CARGO_BUILD_TARGET' in host_env:
        del host_env['CARGO_BUILD_TARGET']

    args = ['cargo', 'test', '-p', 'cranelift-codegen', '--features', 'hexagon,std', 'hexagon']
    result = subprocess.run(args, env=host_env)
    sys.exit(result.returncode)
else:
    args = ['cargo', 'test', '--workspace', '--all-features']
    args.append('--exclude=test-programs')
    args.append('--exclude=wasmtime-wasi-nn')
    args.append('--exclude=wasmtime-wasi-tls')
    args.append('--exclude=wasmtime-fuzzing')
    args.append('--exclude=wasm-spec-interpreter')
    args.append('--exclude=calculator')
    args.append('--exclude=cranelift-isle-veri')
    args.extend(sys.argv[1:])

result = subprocess.run(args)
sys.exit(result.returncode)
