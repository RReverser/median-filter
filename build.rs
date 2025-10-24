fn main() {
    #[cfg(feature = "cc")]
    {
        let mut build = cc::Build::new();
        // build.prefer_clang_cl_over_msvc(true);
        build.compiler("clang");
        // panic!("{:?}", build.get_compiler());

        let flags = if build.get_compiler().is_like_msvc() {
            ["/EHsc", "/fsanitize=address"]
        } else {
            ["-fexceptions", "-fsanitize=address"]
        };

        build
            .file("tests/cpp/filter_wrapper.cpp")
            .file("tests/cpp/fast_isotropic_median_filter_simple.cc")
            .cpp(true)
            .std("c++20")
            // enable exceptions
            .flags(flags)
            .warnings(false)
            .compile("fast_median_cpp");

        println!("cargo:rerun-if-changed=tests/cpp");
    }
}
