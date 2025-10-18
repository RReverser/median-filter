fn main() {
    cc::Build::new()
        .cpp(true)
        .file("wavelet_wrapper.cpp")
        .flag_if_supported("-std=c++17")
        .compile("wavelet_matrix_cpp");
}
