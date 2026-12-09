use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_misa77_cpp)");
    println!("cargo:rerun-if-env-changed=MISA77_CPP_DIR");
    println!("cargo:rerun-if-changed=shim.cpp");

    if !cfg!(feature = "cpp") {
        return;
    }
    let Ok(dir) = std::env::var("MISA77_CPP_DIR") else {
        return;
    };
    let dir = PathBuf::from(dir);
    let lib_a = dir.join("libmisa77.a");
    let inc_dir = dir.join("include");
    if !lib_a.exists() || !inc_dir.exists() {
        panic!(
            "MISA77_CPP_DIR={} missing libmisa77.a or include/",
            dir.display()
        );
    }

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let obj = out_dir.join("shim.o");
    let lib = out_dir.join("libmisa77_shim.a");

    let status = Command::new("g++")
        .args(["-O3", "-std=c++20", "-c", "shim.cpp"])
        .arg(format!("-I{}", inc_dir.display()))
        .arg("-o")
        .arg(&obj)
        .status()
        .expect("failed to invoke g++");
    assert!(status.success(), "g++ failed compiling shim.cpp");

    let status = Command::new("ar")
        .arg("rcs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed archiving libmisa77_shim.a");

    println!("cargo:rustc-cfg=has_misa77_cpp");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=misa77_shim");
    println!("cargo:rustc-link-lib=static=misa77");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
