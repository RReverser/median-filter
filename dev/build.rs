fn main() {
    #[cfg(feature = "itk")]
    {
        let dst = cmake::Config::new("benches/itk").build();
        let lib_dir = dst.join("lib");
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        println!("cargo:rustc-link-lib=dylib=itk_median");
        // Found at run time where it was built.
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
        println!("cargo:rerun-if-changed=benches/itk");
    }

    // The benchmark waits for WebGPU in a browser by suspending with JSPI;
    // see `benches/jspi.js`.
    #[cfg(feature = "webgpu")]
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "emscripten" {
        let library = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap())
            .join("benches/jspi.js");
        println!("cargo:rustc-link-arg-benches=-sJSPI");
        println!(
            "cargo:rustc-link-arg-benches=--js-library={}",
            library.display()
        );
        println!("cargo:rerun-if-changed=benches/jspi.js");
    }

    {
        // Checkouts that don't populate submodules (e.g. `git worktree add`) lack the C++ sources.
        if !std::path::Path::new("tests/abseil-cpp/CMakeLists.txt").exists() {
            let status = std::process::Command::new("git")
                .args(["submodule", "update", "--init", "--recursive"])
                .status()
                .expect("failed to run `git submodule update`");
            assert!(status.success(), "`git submodule update` failed: {status}");
        }

        let target = std::env::var("TARGET").unwrap();
        let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap();
        let mut build = cc::Build::new();
        build.prefer_clang_cl_over_msvc(true);
        // On Linux, clang rather than GCC, unless `CXX` names a compiler, as
        // `cc` reads it: GCC rejects the NEON code, which passes vectors
        // between intrinsics of other element types without casts, and the
        // benchmarks compare with clang's build.
        let cxx = [
            format!("CXX_{target}"),
            format!("CXX_{}", target.replace('-', "_")),
            "TARGET_CXX".to_owned(),
            "CXX".to_owned(),
        ]
        .into_iter()
        .filter(|var| {
            println!("cargo:rerun-if-env-changed={var}");
            std::env::var_os(var).is_some()
        })
        .count()
            > 0;
        if target_os == "linux" && !cxx {
            build.compiler("clang++");
        }
        // MSVC has no such flag, and needs none.
        let pthread = !build.get_compiler().is_like_msvc();

        // GNU ld needs static libraries in the order they depend on each
        // other, which Abseil's aren't in, and can't link clang's thin LTO;
        // lld can. Rust already links with lld on x86-64 Linux.
        if target_os == "linux" && std::env::var("CARGO_CFG_TARGET_ARCH").unwrap() != "x86_64" {
            println!("cargo:rustc-link-arg=-fuse-ld=lld");
        }

        let mut abseil = cmake::Config::new("tests/abseil-cpp");
        // With the same compiler as the reference.
        abseil.init_cxx_cfg(build.clone());
        abseil.define("CMAKE_CXX_STANDARD", "17");
        if pthread {
            abseil.cflag("-pthread").cxxflag("-pthread");
        }
        let dst = abseil.build();

        let abseil_lib_dir = dst.join("lib");
        abseil_lib_dir
            .read_dir()
            .unwrap()
            .map(Result::unwrap)
            .filter(|entry| entry.metadata().unwrap().is_file())
            .for_each(|lib| {
                println!(
                    "cargo:rustc-link-arg={}",
                    abseil_lib_dir.join(lib.file_name()).display()
                );
            });

        if pthread {
            build.flag("-pthread");
        }
        build
            .include(dst.join("include"))
            .include("tests/cpp")
            .files([
                "tests/filter_wrapper.cpp",
                "tests/cpp/fast_isotropic_median_filter.cc",
                "tests/cpp/ordinal_transform.cc",
            ])
            .cpp(true)
            .warnings(false)
            .std("c++17");

        // Builds the reference for the same target and processor as the
        // crate: `cc` already passes Cargo's target and any explicit target
        // features, but not the target CPU, and this script itself runs on
        // the host, so its own `cfg`s and feature detection describe the host.
        let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();
        let target_features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
        let has_feature = |feature: &str| target_features.split(',').any(|f| f == feature);

        match target_arch.as_str() {
            "x86_64" => {
                if has_feature("avx512f") {
                    build.file("tests/cpp/fast_isotropic_median_filter_avx512.cc");
                }
                if has_feature("avx2") {
                    build.files([
                        "tests/cpp/fast_isotropic_median_filter_avx2.cc",
                        "tests/cpp/ordinal_transform_avx2.cc",
                    ]);
                }
            }
            "aarch64" => {
                build.files([
                    "tests/cpp/fast_isotropic_median_filter_neon.cc",
                    "tests/cpp/ordinal_transform_neon.cc",
                ]);
            }
            "wasm32" => {
                // Emscripten translates the AVX2 code to Wasm SIMD. `cc`
                // doesn't link its C++ standard library, as it does elsewhere.
                println!("cargo:rustc-link-arg=-sDEFAULT_TO_CXX");
                build.flag("-msimd128").flag("-mavx2").files([
                    "tests/cpp/fast_isotropic_median_filter_avx2.cc",
                    "tests/cpp/ordinal_transform_avx2.cc",
                ]);
                if has_feature("relaxed-simd") {
                    build.flag("-mrelaxed-simd");
                }
            }
            _ => {}
        }

        if build.get_compiler().is_like_msvc() {
            if let Some(arch) = [
                ("avx512f", "/arch:AVX512"),
                ("avx2", "/arch:AVX2"),
                ("avx", "/arch:AVX"),
                ("sse4.2", "/arch:SSE4.2"),
            ]
            .into_iter()
            .find_map(|(feature, arch)| has_feature(feature).then_some(arch))
            {
                build.flag(arch);
            }
        } else if let Some(cpu) = rustc_target_cpu() {
            // Clang and GCC name x86 CPUs with `-march` and Arm ones with
            // `-mcpu`. Rust's CPU names are LLVM's, which they share. The
            // host's own CPU only describes the target when building for it.
            let for_host = std::env::var("HOST").unwrap() == std::env::var("TARGET").unwrap();
            if cpu != "native" || for_host {
                match target_arch.as_str() {
                    "x86" | "x86_64" => {
                        build.flag(format!("-march={cpu}"));
                    }
                    "aarch64" | "arm" => {
                        build.flag(format!("-mcpu={cpu}"));
                    }
                    _ => {}
                }
            }
        }

        // Thin LTO, as the benchmarks build this crate with. Only with clang:
        // the linkers that link with it, lld and Emscripten's, do the LTO
        // themselves, while GCC's needs its own linker plugin, and MSVC has
        // no thin LTO.
        if build.get_compiler().is_like_clang() {
            build.flag("-flto=thin");
        }

        build.compile("fast_median_cpp");

        // Cargo doesn't rerun build scripts when the target's flags change,
        // only for the variables named here. Flags set in config files
        // aren't covered: `cargo clean` after changing those.
        let target_flags = format!(
            "CARGO_TARGET_{}_RUSTFLAGS",
            std::env::var("TARGET")
                .unwrap()
                .to_uppercase()
                .replace(['-', '.'], "_")
        );
        for flags in [
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "CARGO_BUILD_RUSTFLAGS",
            &target_flags,
        ] {
            println!("cargo:rerun-if-env-changed={flags}");
        }
        println!("cargo:rerun-if-changed=tests/filter_wrapper.cpp");
        println!("cargo:rerun-if-changed=tests/abseil-cpp");
        println!("cargo:rerun-if-changed=tests/cpp");
    }
}

/// The last `-C target-cpu` among the flags Cargo passes to rustc for the
/// target, as `cc` reads them for its own flags.
fn rustc_target_cpu() -> Option<String> {
    let flags = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    let mut flags = flags.split('\x1f');
    let mut cpu = None;
    while let Some(flag) = flags.next() {
        let codegen = match flag {
            "-C" | "--codegen" => flags.next(),
            _ => flag
                .strip_prefix("-C")
                .or_else(|| flag.strip_prefix("--codegen=")),
        };
        if let Some(value) = codegen.and_then(|codegen| codegen.strip_prefix("target-cpu=")) {
            cpu = Some(value.to_owned());
        }
    }
    cpu
}
