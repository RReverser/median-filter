fn main() {
    #[cfg(feature = "test")]
    {
        // Checkouts that don't populate submodules (e.g. `git worktree add`) lack the C++ sources.
        if !std::path::Path::new("tests/abseil-cpp/CMakeLists.txt").exists() {
            let status = std::process::Command::new("git")
                .args(["submodule", "update", "--init", "--recursive"])
                .status()
                .expect("failed to run `git submodule update`");
            assert!(status.success(), "`git submodule update` failed: {status}");
        }

        let dst = cmake::Config::new("tests/abseil-cpp")
            .define("CMAKE_CXX_STANDARD", "17")
            .build();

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

        let mut build = cc::Build::new();

        build
            .prefer_clang_cl_over_msvc(true)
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

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if cfg!(target_arch = "x86_64") {
            if std::is_x86_feature_detected!("avx512f") {
                build.file("tests/cpp/fast_isotropic_median_filter_avx512.cc");
            }

            if std::is_x86_feature_detected!("avx2") {
                build.files([
                    "tests/cpp/fast_isotropic_median_filter_avx2.cc",
                    "tests/cpp/ordinal_transform_avx2.cc",
                ]);
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            build.files([
                "tests/cpp/fast_isotropic_median_filter_neon.cc",
                "tests/cpp/ordinal_transform_neon.cc",
            ]);
        }

        if build.get_compiler().is_like_msvc() {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::is_x86_feature_detected!("avx512f") {
                build.flag("/arch:AVX512");
            } else if std::is_x86_feature_detected!("avx2") {
                build.flag("/arch:AVX2");
            } else if std::is_x86_feature_detected!("avx") {
                build.flag("/arch:AVX");
            } else if std::is_x86_feature_detected!("sse4.2") {
                build.flag("/arch:SSE4.2");
            }
        } else {
            build.flag("-march=native");
        }

        build.compile("fast_median_cpp");

        println!("cargo:rerun-if-changed=tests/filter_wrapper.cpp");
        println!("cargo:rerun-if-changed=tests/abseil-cpp");
        println!("cargo:rerun-if-changed=tests/cpp");
    }
}
