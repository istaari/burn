# Architecture and Flow

Burn separates the user-facing tensor and module APIs from concrete compute backends through an opaque bridge and a runtime dispatch layer. This page maps the workspace layout, summarizes each architectural tier, and traces one tensor operation from user code to execution.

## Top-Level Directory Layout

The workspace organizes library crates under `crates/`, runnable applications under `examples/`, and developer tooling under `xtask/`.

```text
burn/
├── .cargo/                 # Workspace aliases (`xtask`, `run-checks`)
├── Cargo.toml              # Workspace members, dependencies, and dev profile overrides
├── crates/
│   ├── burn/               # Public facade crate re-exporting user APIs and features
│   ├── burn-core/          # Module, Param, Config, data loaders, and ModuleRecord
│   ├── burn-nn/            # Neural network layers (Linear, Conv, activations, losses)
│   ├── burn-optim/         # Optimizer, ModuleOptimizer, and learning rate schedulers
│   ├── burn-train/         # Learner, SupervisedTraining, metrics, and TUI dashboard
│   ├── burn-tensor/        # Public Tensor<D, K>, Device, and opaque BridgeTensor
│   ├── burn-dispatch/      # Runtime Dispatch, DispatchTensor, and DispatchDevice
│   ├── burn-backend/       # Low-level Backend and BackendTypes trait contracts
│   ├── burn-backend-extension/ # Fixed BACKENDS catalog and dispatch/extension macros
│   ├── burn-autodiff/      # Autodiff<B, C> reverse-mode differentiation decorator
│   ├── burn-fusion/        # Stream operation queuing and Fusion<B> decorator
│   ├── burn-ir/            # Serializable OperationIr and IrBackend trait
│   ├── burn-cubecl/        # Shared CubeBackend for CUDA, ROCm, Metal, WGPU, CPU
│   ├── burn-cubecl-fusion/ # Fused CubeCL kernel generation and autotuning
│   ├── burn-flex/          # Pure-Rust CPU backend (std, no_std, WebAssembly)
│   ├── burn-router/        # BackendRouter forwarding OperationIr over channels
│   ├── burn-pack/          # Compact 256-byte-aligned .bpk binary container
│   ├── burn-store/         # Burnpack, SafeTensors, and PyTorch model stores
│   ├── burn-std/           # Shared DType, Shape, Bytes, obfuscate!, BurnConfig
│   └── burn-backend-tests/ # Shared tensor, autodiff, and attention test suites
├── examples/               # Standalone example binaries (guide, simple-regression, mnist)
├── xtask/                  # Build, validation, book, and CI test runner
├── burn-book/              # User-facing mdBook documentation
├── contributor-book/       # Architecture and contributor mdBook documentation
└── docs/                   # Additional documentation assets and learning guide
```

## System Architecture

![Burn Layered Crate Architecture](./diagrams/architecture.svg)

Each layer owns a narrow boundary so application code stays free of backend generic parameters. See [Technical Concepts](./02-technical-concepts.md) for detailed mechanics of each abstraction.

| Component | Responsibility | Key Files |
| --- | --- | --- |
| Public Facade (`burn`) | Re-exports user modules and gates backend features | [crates/burn/src/lib.rs](../../crates/burn/src/lib.rs), [crates/burn/Cargo.toml](../../crates/burn/Cargo.toml) |
| Modules and Training | Organizes `Module` trees, `Param<T>`, `Optimizer`, and `Learner` | [crates/burn-core/src/module/base.rs](../../crates/burn-core/src/module/base.rs), [crates/burn-optim/src/optim/module/base.rs](../../crates/burn-optim/src/optim/module/base.rs), [crates/burn-train/src/lib.rs](../../crates/burn-train/src/lib.rs) |
| Public Tensor and Bridge | Checks ranks and shapes; hides `DispatchTensor` inside `BridgeTensor` | [crates/burn-tensor/src/tensor/api/base.rs](../../crates/burn-tensor/src/tensor/api/base.rs), [crates/burn-tensor/src/bridge/kind.rs](../../crates/burn-tensor/src/bridge/kind.rs) |
| Runtime Dispatch | Routes `DispatchTensor` and merges `DispatchAutodiffContext` | [crates/burn-dispatch/src/tensor.rs](../../crates/burn-dispatch/src/tensor.rs), [crates/burn-dispatch/src/device.rs](../../crates/burn-dispatch/src/device.rs), [crates/burn-backend-extension/src/catalog.rs](../../crates/burn-backend-extension/src/catalog.rs) |
| Backend Contract | Defines `BackendTypes`, `Backend`, and primitive operation traits | [crates/burn-backend/src/backend/base.rs](../../crates/burn-backend/src/backend/base.rs) |
| Decorators (`Autodiff`, `Fusion`) | Records backward tape steps; queues `OperationIr` for kernel fusion | [crates/burn-autodiff/src/backend.rs](../../crates/burn-autodiff/src/backend.rs), [crates/burn-fusion/src/backend.rs](../../crates/burn-fusion/src/backend.rs), [crates/burn-ir/src/lib.rs](../../crates/burn-ir/src/lib.rs) |
| Concrete Backends | Executes kernels on GPU/CPU via `CubeBackend` or `Flex` | [crates/burn-cubecl/src/backend.rs](../../crates/burn-cubecl/src/backend.rs), [crates/burn-cubecl-fusion/src/lib.rs](../../crates/burn-cubecl-fusion/src/lib.rs), [crates/burn-flex/src/backend.rs](../../crates/burn-flex/src/backend.rs) |
| Router and Storage | Forwards IR (`BackendRouter`); reads/writes `.bpk`, SafeTensors, PyTorch | [crates/burn-router/src/lib.rs](../../crates/burn-router/src/lib.rs), [crates/burn-pack/src/lib.rs](../../crates/burn-pack/src/lib.rs), [crates/burn-store/src/lib.rs](../../crates/burn-store/src/lib.rs) |

## End-to-End Trace: Float Tensor Addition

Consider adding two tracked floating-point tensors on the default autodiff-enabled device.

```rust
use burn::prelude::*;

let device = Device::default().autodiff();
let lhs = Tensor::<2>::from_floats([[1.0, 2.0]], &device).require_grad();
let rhs = Tensor::<2>::from_floats([[3.0, 4.0]], &device).require_grad();
let out = lhs + rhs;
let grads = out.sum().backward();
```

![End-to-End Trace: Float Tensor Addition](./diagrams/end-to-end-flow.svg)

The `lhs + rhs` expression travels through seven layers before returning a new `Tensor<2>`.

1. `Tensor::add` in [crates/burn-tensor/src/tensor/api/numeric.rs](../../crates/burn-tensor/src/tensor/api/numeric.rs) validates shapes via `check!` and forwards both `BridgeTensor` handles.
2. `Float::add` in [crates/burn-tensor/src/bridge/ops/float.rs](../../crates/burn-tensor/src/bridge/ops/float.rs) unwraps both bridge handles and calls `Dispatch::float_add`.
3. `Dispatch::float_add` in [crates/burn-dispatch/src/ops/tensor.rs](../../crates/burn-dispatch/src/ops/tensor.rs) merges autodiff contexts and matches `DispatchTensorKind::Autodiff`.
4. `Autodiff::float_add` in [crates/burn-autodiff/src/ops/tensor.rs](../../crates/burn-autodiff/src/ops/tensor.rs) prepares `NodeGuard` handles, records the `Add` backward step, and delegates inward.
5. On CubeCL backends with `fusion`, `Fusion::float_add` in [crates/burn-fusion/src/ops/tensor.rs](../../crates/burn-fusion/src/ops/tensor.rs) registers an `Add` operation in Intermediate Representation (IR).
6. Either `burn-cubecl-fusion` compiles a fused kernel for `CubeBackend::float_add`, or `Flex::float_add` runs directly on CPU.
7. The backend primitive wraps back into `DispatchTensor`, `BridgeTensor`, and the returned `Tensor<2>`.
