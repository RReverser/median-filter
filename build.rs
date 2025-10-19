fn main() {
    #[cfg(feature = "cc")]
    {
        let mut build = cc::Build::new();

        let msvc = build.get_compiler().is_like_msvc();

        build
            .file("tests/cpp/wavelet_wrapper.cpp")
            .std("c++20")
            .flag(if msvc { "/openmp" } else { "-fopenmp" })
            .compile("wavelet_matrix_cpp");

        println!("cargo:rerun-if-changed=tests/cpp");
    }
}
