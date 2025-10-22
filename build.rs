fn main() {
    #[cfg(feature = "cc")]
    {
        let mut build = cc::Build::new();

        let compiler = build.get_compiler();
        let msvc = compiler.is_like_msvc();

        build
            .file("tests/cpp/filter_wrapper.cpp")
            .file("tests/cpp/fast_isotropic_median_filter_simple.cc")
            .std("c++20")
            // enable exceptions
            .flag_if_supported(if msvc { "/EHsc" } else { "-fexceptions" })
            // .flag(if msvc { "/openmp" } else { "-fopenmp" })
            // .flag(if msvc {
            //     "/fsanitize=address"
            // } else {
            //     "-fsanitize=address"
            // })
            .warnings(false)
            .compile("fast_median_cpp");

        println!(
            "cargo:rustc-link-search=cdylib={}",
            compiler.path().parent().unwrap().display()
        );

        println!("cargo:rerun-if-changed=tests/cpp");
    }
}
