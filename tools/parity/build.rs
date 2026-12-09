use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=MISA77_CPP_DIR");
    println!("cargo:rerun-if-env-changed=MISA77_CPP_BUILD_DIR");
    println!("cargo:rerun-if-changed=shim.cpp");

    let cpp_dir = PathBuf::from(
        std::env::var("MISA77_CPP_DIR")
            .expect("MISA77_CPP_DIR must point to upstream misa77 v0.9.0 source or build root containing include/misa77/misa77.h"),
    );
    let lib_dir = std::env::var("MISA77_CPP_BUILD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            if cpp_dir.join("libmisa77.a").exists() {
                cpp_dir.clone()
            } else {
                cpp_dir.join("build")
            }
        });

    let inc_dir = cpp_dir.join("include");
    let lib_file = lib_dir.join("libmisa77.a");
    assert!(
        inc_dir.join("misa77/misa77.h").exists(),
        "missing upstream header: {}",
        inc_dir.join("misa77/misa77.h").display()
    );
    assert!(
        lib_file.exists(),
        "missing upstream static library: {}",
        lib_file.display()
    );

    cc::Build::new()
        .cpp(true)
        .file("shim.cpp")
        .include(&inc_dir)
        .flag_if_supported("-std=c++20")
        .flag_if_supported("/std:c++20")
        .opt_level(3)
        .compile("misa77_parity_shim");

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=misa77");

    // Re-emit the C++ standard library after static `libmisa77.a` so single-pass
    // GNU `ld` (e.g. ubuntu-24.04-arm) resolves C++ runtime symbols from libmisa77.a.
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" || target_os == "ios" {
        println!("cargo:rustc-link-lib=c++");
    } else if target_os != "windows" {
        println!("cargo:rustc-link-lib=stdc++");
    }
}
