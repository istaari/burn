# Setup and Verification

This page covers the prerequisites, installation steps, test commands, and environment variables needed to build and verify Burn locally. Follow these steps from the repository root unless a command states otherwise.

## Prerequisites

Burn requires a modern Rust toolchain and Git to fetch workspace dependencies. Optional tools unlock GPU backends, Python-backed example datasets, and local book builds.

| Requirement | Version or Scope | Purpose | Notes |
| --- | --- | --- | --- |
| Rust toolchain (`rustc`, `cargo`) | `>= 1.96`, Edition `2024` | Compile workspace crates | No `rust-toolchain.toml` at root; MSRV in [crates/burn/Cargo.toml](../../crates/burn/Cargo.toml) |
| Git | Any recent version | Clone repo and fetch deps | `cubecl` and `cubek` use Git revisions in [Cargo.toml](../../Cargo.toml) |
| GPU drivers or SDK | CUDA, ROCm, Vulkan, or Metal | Run GPU backends | Optional; pure-Rust `flex` runs on CPU |
| Python + `datasets` | Python 3 | Download HuggingFace datasets | Only needed by examples like [simple-regression](../../examples/simple-regression/README.md) |
| `mdbook`, `typos-cli` | Optional CLI tools | Build books or check spelling | Installed automatically by `cargo xtask` when needed |

## Install and Run

Burn enables no execution backend in its default Cargo features. You must select a backend feature flag when building or running examples.

1. Clone the repository and enter the workspace root.

```sh
git clone https://github.com/tracel-ai/burn.git
cd burn
```

2. Verify that your Rust compiler meets the `1.96` minimum version.

```sh
rustc --version
```

3. Compile the public `burn` crate using the pure-Rust `flex` CPU backend.

```sh
cargo check -p burn --features flex
```

4. Run the `simple-regression` example on CPU, or run `guide` on WGPU (WebGPU API).

```sh
cargo run -p simple-regression --example regression --release --features flex
cargo run -p guide --bin print
```

## Verify and Test

Burn provides workspace aliases in [.cargo/config.toml](../../.cargo/config.toml) and backend test aliases in [crates/burn-backend-tests/.cargo/config.toml](../../crates/burn-backend-tests/.cargo/config.toml).

### Repository Validation

1. Run the standard local validation suite from the repository root.

```sh
cargo run-checks
```

This alias runs `cargo xtask validate` in [xtask/src/commands/validate.rs](../../xtask/src/commands/validate.rs). It checks formatting, typos, dependency audits, Clippy lints, `no_std` builds, feature isolation, and release `flex` tests.

2. Override the validation backend when testing GPU or alternative runtimes.

```sh
cargo run-checks --backend wgpu
```

Supported backends in [xtask/src/commands/test.rs](../../xtask/src/commands/test.rs) include Flex, WGPU, CUDA, Metal, Vulkan, and ROCm.

### Targeted Backend Suites

1. Change into the shared backend test crate directory.

```sh
cd crates/burn-backend-tests
```

2. Run tensor or autodiff suites using a backend alias.

```sh
cargo test-flex --test tensor
cargo test-flex --test autodiff
```

3. Test both fused and unfused modes when modifying GPU operations.

```sh
cargo test-cuda --test tensor
cargo test-cuda-no-fusion --test tensor
```

### Continuous Integration (CI) Shards and Books

Run specific CI shards or preview local documentation from the repository root.

| Task | Command | Source |
| --- | --- | --- |
| Workspace and capture tests | `cargo xtask test --ci crates` | [xtask/src/commands/test.rs](../../xtask/src/commands/test.rs) |
| Flex and CPU transfer tests | `cargo xtask test --ci backends` | [xtask/src/commands/test.rs](../../xtask/src/commands/test.rs) |
| Compile all example packages | `cargo xtask test --ci examples` | [xtask/src/commands/test.rs](../../xtask/src/commands/test.rs) |
| Preview Contributor Book | `cargo xtask books contributor open` | [contributor-book setup](../../contributor-book/src/getting-started/setting-up-the-environment.md) |
| Preview Burn Book | `cargo xtask books burn open` | [contributor-book setup](../../contributor-book/src/getting-started/setting-up-the-environment.md) |

## Environment Variables

Burn reads runtime settings from `burn.toml` or `Burn.toml` via `BurnConfig` in [crates/burn-std/src/config/base.rs](../../crates/burn-std/src/config/base.rs), then applies environment overrides.

### Essential

| Variable | Purpose | Defined In |
| --- | --- | --- |
| `BURN_DEVICE` | Override `Device::default()` (`cuda`, `metal`, `rocm`, `vulkan`, `webgpu`, `wgpu`, `wgpu-msl`, `cpu`, `flex`, `remote`) | [crates/burn-dispatch/src/device.rs](../../crates/burn-dispatch/src/device.rs) |
| `BURN_REMOTE_ADDRESS` | Remote backend server address | [crates/burn-remote/src/client/runner.rs](../../crates/burn-remote/src/client/runner.rs) |

### Advanced and Test

| Variable | Purpose | Defined In |
| --- | --- | --- |
| `BURN_FUSION_LOG` | Fusion logger level (`disabled`, `off`, `0`, `basic`, `medium`, `full`, `1`) | [crates/burn-std/src/config/base.rs](../../crates/burn-std/src/config/base.rs) |
| `BURN_FUSION_MAX_EXPLORATIONS` | Maximum beam-search explorations for fusion | [crates/burn-std/src/config/base.rs](../../crates/burn-std/src/config/base.rs) |
| `BURN_REMOTE_LOG` | Remote logger level (`disabled`, `off`, `0`, `basic`, `1`, `full`, `2`) | [crates/burn-std/src/config/base.rs](../../crates/burn-std/src/config/base.rs) |
| `BURN_TEST_ENVIRONMENT` | Prefix for shared CubeCL test environments | [xtask/src/commands/test.rs](../../xtask/src/commands/test.rs) |
| `CUBECL_AUTOTUNE_RACE` | Set to `0` to pick first ranked autotune candidate | [xtask/src/commands/test.rs](../../xtask/src/commands/test.rs) |
| `DISABLE_WGPU` | Skip WGPU compilation in `xtask build` | [xtask/src/commands/build.rs](../../xtask/src/commands/build.rs) |
| `RUSTC_BOOTSTRAP` / `RUSTFLAGS` | Enable `-Zmacro-backtrace` for tensor macro diagnostics | [contributor-book setup](../../contributor-book/src/getting-started/setting-up-the-environment.md) |
