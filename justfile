# misa77 development recipes

# Run tests with default features (safe Rust, std, compress, simd)
test:
    cargo test

# Run tests across all safe and experimental feature tiers
test-all-tiers:
    cargo test
    cargo test --no-default-features
    cargo test --no-default-features --features simd
    cargo test --no-default-features --features alloc
    cargo test --no-default-features --features std,simd,forbid-unsafe
    cargo test --no-default-features --features decode-entropy
    cargo test --no-default-features --features decode-entropy,compress,simd
    cargo test --features avx512
    cargo test --no-default-features --features alloc,compress
    cargo test --no-default-features --features alloc,compress,simd
    cargo test --no-default-features --features std,compress,simd
    cargo test --features heavy-batched
    cargo test --features heavy-windowed
    cargo test --no-default-features --features heavy-batched
    cargo test --features __unchecked
    cargo test --features __asm
    cargo test --features __asm-commands
    cargo test --features __asm-commands,forbid-unsafe

# Check every supported feature combination (including no_std and wasm32)
check-features:
    cargo check --no-default-features
    cargo check --no-default-features --features alloc
    cargo check --no-default-features --features std
    cargo check --no-default-features --features decode-entropy
    cargo check --no-default-features --features compress
    cargo check --no-default-features --features alloc,simd
    cargo check --no-default-features --features std,compress,simd
    cargo check --no-default-features --features std,compress,avx512
    cargo check --features __unchecked
    cargo check --features __asm
    cargo check --features __asm-commands
    cargo check --features __asm-commands,forbid-unsafe

# Check wasm32-unknown-unknown across minimal and full safe feature sets
check-wasm:
    cargo check --target wasm32-unknown-unknown --no-default-features
    cargo check --target wasm32-unknown-unknown --no-default-features --features heavy-windowed
    cargo check --target wasm32-unknown-unknown --no-default-features --features alloc
    cargo check --target wasm32-unknown-unknown --no-default-features --features decode-entropy,compress,simd
    cargo check --target wasm32-unknown-unknown --no-default-features --features alloc,compress
    cargo check --target wasm32-unknown-unknown --no-default-features --features alloc,compress,simd
    cargo check --target wasm32-unknown-unknown --no-default-features --features std,compress,simd
    cargo check --target wasm32-unknown-unknown --features __asm-commands,forbid-unsafe

# Run debug-profile WASI tests under wasmtime on the default 1 MiB Wasm stack
test-wasi:
    CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime CARGO_PROFILE_TEST_OPT_LEVEL=0 cargo test --locked --target wasm32-wasip1 --features forbid-unsafe --all-targets
    CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime CARGO_PROFILE_TEST_OPT_LEVEL=0 cargo test --locked --target wasm32-wasip1 --no-default-features --features decode-entropy,compress,heavy-batched,simd,forbid-unsafe --test formats debug_wasi_roundtrips_with_caller_stack_in_use -- --exact
    CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime CARGO_PROFILE_TEST_OPT_LEVEL=0 RUSTFLAGS="-C target-feature=+simd128" cargo test --locked --target wasm32-wasip1 --features heavy-windowed,forbid-unsafe --test formats debug_wasi_roundtrips_with_caller_stack_in_use -- --exact

# Strict Clippy across default and experimental tiers
clippy:
    cargo clippy --all-targets -- -D warnings
    cargo clippy --all-targets --features avx512 -- -D warnings
    cargo clippy --all-targets --no-default-features -- -D warnings
    cargo clippy --all-targets --no-default-features --features alloc -- -D warnings
    cargo clippy --all-targets --no-default-features --features std,compress,simd -- -D warnings
    cargo clippy --all-targets --no-default-features --features decode-entropy -- -D warnings
    cargo clippy --all-targets --features heavy-windowed -- -D warnings
    cargo clippy --all-targets --features __asm-commands -- -D warnings
    cargo clippy --all-targets --features __asm-commands,forbid-unsafe -- -D warnings

# Format check
fmt:
    cargo fmt -- --check

# Format in place
fmt-fix:
    cargo fmt

# Rustdoc warning check (default and no-default-features)
check-docs:
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features

# Regenerate public API snapshots under docs/public-api/
api-doc:
    cargo test --manifest-path apidoc/Cargo.toml

# Verify docs/public-api/ matches the live public surface
api-doc-check:
    ZEN_API_DOC=check cargo test --manifest-path apidoc/Cargo.toml

# Verify publishable crate tarball
package:
    cargo package --list
    cargo package

# Run bidirectional differential parity vs upstream C++ libmisa77.a
# Requires MISA77_CPP_DIR pointing to upstream misa77 v0.9.0 with built libmisa77.a
parity-cpp:
    cargo run --release --manifest-path tools/parity/Cargo.toml

# Full verification suite
check: fmt clippy test-all-tiers check-features check-wasm check-docs
