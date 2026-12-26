fn main() {
    println!("cargo:rerun-if-env-changed=CUOPT_LIB_DIR");
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    if std::env::var_os("CARGO_FEATURE_LINKED").is_some()
        && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && std::env::var_os("DOCS_RS").is_none()
    {
        if let Some(path) = std::env::var_os("CUOPT_LIB_DIR") {
            println!("cargo:rustc-link-search=native={}", path.to_string_lossy());
        }
        println!("cargo:rustc-link-lib=dylib=cuopt_mathopt");
    }
}
