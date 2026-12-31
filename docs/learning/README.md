# Burn Learning Guide

This guide explains how the Burn deep learning framework is structured, built, and executed across compute backends. It maps the codebase from the public tensor API down to backend kernels and model serialization.

## Project Summary

Burn (`0.23.0-pre.4` in [Cargo.toml](../../Cargo.toml)) is a Rust deep learning framework targeting Edition `2024`. The public `burn` crate declares a Minimum Supported Rust Version (MSRV) of `1.96` in [crates/burn/Cargo.toml](../../crates/burn/Cargo.toml).

Unlike earlier versions with backend type parameters, this codebase selects backends at runtime through `Device`. Tensors carry rank and kind in their Rust type while dispatching operations dynamically to enabled backends.

| Property | Value | Source |
| --- | --- | --- |
| Workspace version | `0.23.0-pre.4` | [Cargo.toml](../../Cargo.toml) |
| Rust edition | `2024` | [Cargo.toml](../../Cargo.toml) |
| Declared MSRV | `1.96` | [crates/burn/Cargo.toml](../../crates/burn/Cargo.toml) |
| Public tensor type | `Tensor<const D: usize, K = Float>` | [crates/burn-tensor/src/tensor/api/base.rs](../../crates/burn-tensor/src/tensor/api/base.rs) |
| Default backend features | None (`std` and `optim` only) | [crates/burn/Cargo.toml](../../crates/burn/Cargo.toml) |

## Reading Order

Read the guide in numbered order to build a complete mental model before editing code.

| Order | Document | Focus |
| --- | --- | --- |
| 00 | [Setup and Verification](./00-setup.md) | Prerequisites, install steps, test commands, environment variables |
| 01 | [Architecture and Flow](./01-architecture-and-flow.md) | Directory layout, crate layers, end-to-end addition trace |
| 02 | [Technical Concepts](./02-technical-concepts.md) | Core abstractions, runtime dispatch, autodiff, fusion, serialization |
| 03 | [Unique Ideas and Principles](./03-unique-ideas-and-principles.md) | Design rationale, trade-offs, do-versus-don't guidelines |

## Diagram Index

Three standalone Scalable Vector Graphics (SVG) diagrams illustrate the system structure and execution flow.

| Diagram | Topic | Referenced In |
| --- | --- | --- |
| [architecture.svg](./diagrams/architecture.svg) | Four-tier crate dependency hierarchy | [Architecture and Flow](./01-architecture-and-flow.md) |
| [end-to-end-flow.svg](./diagrams/end-to-end-flow.svg) | Seven-step addition trace across layers | [Architecture and Flow](./01-architecture-and-flow.md) |
| [concept-map.svg](./diagrams/concept-map.svg) | Relationships across core abstractions | [Technical Concepts](./02-technical-concepts.md) |

## Coverage and Gaps

Every claim in this guide comes from files inspected directly in this workspace.

### Inspected in Depth

- Root manifests and automation: [Cargo.toml](../../Cargo.toml), [.cargo/config.toml](../../.cargo/config.toml), [xtask/src/main.rs](../../xtask/src/main.rs), [xtask/src/commands/validate.rs](../../xtask/src/commands/validate.rs), and [xtask/src/commands/test.rs](../../xtask/src/commands/test.rs).
- Tensor, bridge, dispatch, and backend contract: [crates/burn/src/lib.rs](../../crates/burn/src/lib.rs), [crates/burn-tensor/src/](../../crates/burn-tensor/src/lib.rs), [crates/burn-dispatch/src/](../../crates/burn-dispatch/src/tensor.rs), [crates/burn-backend/src/backend/base.rs](../../crates/burn-backend/src/backend/base.rs), and [crates/burn-backend-extension/src/catalog.rs](../../crates/burn-backend-extension/src/catalog.rs).
- Decorators, IR, and core backends: [crates/burn-autodiff/src/](../../crates/burn-autodiff/src/backend.rs), [crates/burn-fusion/src/](../../crates/burn-fusion/src/backend.rs), [crates/burn-cubecl/src/](../../crates/burn-cubecl/src/lib.rs), [crates/burn-flex/src/backend.rs](../../crates/burn-flex/src/backend.rs), [crates/burn-ir/src/lib.rs](../../crates/burn-ir/src/lib.rs), and [crates/burn-router/src/lib.rs](../../crates/burn-router/src/lib.rs).
- Modules, serialization, and config: [crates/burn-core/src/](../../crates/burn-core/src/lib.rs), [crates/burn-pack/src/lib.rs](../../crates/burn-pack/src/lib.rs), [crates/burn-store/src/lib.rs](../../crates/burn-store/src/lib.rs), and [crates/burn-std/src/config/base.rs](../../crates/burn-std/src/config/base.rs).
- Contributor documentation and test aliases: [contributor-book/src/](../../contributor-book/src/SUMMARY.md) and [crates/burn-backend-tests/.cargo/config.toml](../../crates/burn-backend-tests/.cargo/config.toml).

### Sampled or Skipped

- **Sampled**: Neural layers ([crates/burn-nn/src/modules/linear.rs](../../crates/burn-nn/src/modules/linear.rs)), optimizers ([crates/burn-optim/src/optim/module/base.rs](../../crates/burn-optim/src/optim/module/base.rs)), training ([crates/burn-train/src/lib.rs](../../crates/burn-train/src/lib.rs)), fused CubeCL kernels ([crates/burn-cubecl-fusion/src/lib.rs](../../crates/burn-cubecl-fusion/src/lib.rs)), and examples ([examples/guide/](../../examples/guide/Cargo.toml), [examples/simple-regression/](../../examples/simple-regression/Cargo.toml)).
- **Skipped**:
  - Lockfiles (`Cargo.lock`), build outputs (`target/`), and user book prose (`burn-book/`).
  - Thin CubeCL runtime wrappers for CUDA, ROCm, WGPU, and CPU.
  - Domain crates for datasets, vision, signal processing, linear algebra, reinforcement learning, and Einstein summation.
  - Auxiliary crates for remote execution, graph capture, sharding, and instrumentation.

### Explicit Gaps

- **No local GPU execution**: Hardware GPU backends (CUDA, ROCm, Vulkan, Metal) were not executed in this environment.
- **Auxiliary protocols**: Wire formats for remote, sharded, capture, and instrumentation crates were not inspected in depth.
- **No root toolchain pin**: The repository root has no `rust-toolchain.toml`; the MSRV (`1.96`) is declared in crate manifests.
