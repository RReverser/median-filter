fn main() {
    #[cfg(feature = "cc")]
    {
        let mut build = cc::Build::new();

        let msvc = build.get_compiler().is_like_msvc();

        build
            .file("tests/cpp/filter_wrapper.cpp")
            .file("tests/cpp/fast_isotropic_median_filter_simple.cc")
            .std("c++20")
            .flag(if msvc { "/openmp" } else { "-fopenmp" })
            .compile("fast_median_cpp");

        println!("cargo:rerun-if-changed=tests/cpp");
    }
}
