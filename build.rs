fn main() {
    #[cfg(feature = "cc")]
    {
        cc::Build::new()
            .file("tests/cpp/wavelet_wrapper.cpp")
            .std("c++20")
            .compile("wavelet_matrix_cpp");

        println!("cargo:rerun-if-changed=tests/cpp");
    }
}
