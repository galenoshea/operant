//! Shared CUDA availability policy for integration and example tests.

#[track_caller]
pub(crate) fn gpu_available(test: &str) -> bool {
    if operant::is_cuda_available() {
        return true;
    }
    assert!(
        std::env::var("OPERANT_REQUIRE_GPU").as_deref() != Ok("1"),
        "{test}: CUDA device unavailable (OPERANT_REQUIRE_GPU=1)"
    );
    eprintln!("skipping {test}: CUDA device unavailable");
    false
}
