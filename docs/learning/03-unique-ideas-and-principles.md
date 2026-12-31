# Unique Ideas and Principles

Burn makes several non-obvious architectural trade-offs to combine fast Rust compile times, multi-backend portability, and zero-copy execution. This page explains why those choices exist and shows recommended usage patterns by linking to [Technical Concepts](./02-technical-concepts.md).

## Runtime Backend Selection Over Backend Generics

Older Burn releases parameterized tensors and models over a generic backend type (`Tensor<B, D>`). Burn now puts rank and kind in `Tensor<D, K>` and moves backend selection to runtime `Device` values.

- **Why**: Model definitions stay clean, multiple backends run side by side, and changing devices needs no type changes.
- **Trade-off**: Device compatibility and autodiff participation are checked at runtime instead of compile time. See [Public Tensor and Device](./02-technical-concepts.md#public-tensor-and-device).

```rust
// Do: write backend-agnostic modules using Device
fn build(device: &Device) -> Linear {
    LinearConfig::new(784, 128).init(device)
}

// Don't: look for legacy <B: Backend> generics on Tensor or Module
// fn build<B: Backend>(device: &B::Device) -> Linear<B> { ... }
```

## Opaque Type Erasure and Outlined Helpers

`Tensor` hides `DispatchTensor` inside `BridgeTensor` via type-erased opaque storage. Public generic methods then forward to non-generic `*_impl` helpers.

- **Why**: Exposing `DispatchTensor` directly would force `rustc` to resolve every CubeCL type inside downstream user code.
- **Trade-off**: Contributors adding tensor operations must preserve the bridge boundary and `*_impl` helper split. See [Opaque Bridge and Outlined Helpers](./02-technical-concepts.md#opaque-bridge-and-outlined-helpers).

```rust
// Do: keep generic Tensor methods thin and outline dispatch calls
pub fn sin(self) -> Self {
    Self::new(sin_impl(self.primitive))
}

// Don't: expose DispatchTensor in burn-tensor public signatures
```

## Backend-Free Default Features

Enabling `burn` with default features includes `std` and `optim`, but selects no execution backend.

- **Why**: Libraries can define models and tensor code without pulling heavy GPU or CPU dependencies into every consumer.
- **Trade-off**: Calling `Device::default()` without a backend feature flag panics at runtime. See [Install and Run](./00-setup.md#install-and-run).

```toml
# Do: select at least one execution backend in applications
burn = { version = "0.23.0-pre.4", features = ["flex"] }

# Don't: rely on default features alone when running tensors
# burn = "0.23.0-pre.4"
```

## Owned Tensor Operations for Lock-Free In-Place Reuse

Most `Tensor` operations consume `self` by value rather than borrowing `&self`.

- **Why**: Backends inspect handle reference counts via `can_mut()` and mutate uniquely owned buffers in place without locks.
- **Trade-off**: Callers must call `.clone()` (a cheap handle clone) when reusing a tensor across multiple operations. See [Low-Level Backend Contract](./02-technical-concepts.md#low-level-backend-contract).

```rust
// Do: clone the handle only where another consumer needs it
let y = x.clone().matmul(x.transpose());

// Don't: mutate through shared references; use inplace() when updating &mut Tensor
```

## Single-Use Autodiff Tape and `fork` vs. `to_device`

Calling `backward()` consumes all reachable graph steps, and Burn provides no `retain_graph` option.

- **Why**: Consuming steps immediately frees intermediate activations and avoids holding stale graph references across iterations.
- **Trade-off**: Combine losses before `backward()`, and use `module.fork(&device)` rather than `to_device` when training on a new device. See [Autodiff Decorator](./02-technical-concepts.md#autodiff-decorator).

```rust
// Do: fork a module to create independent trainable leaves on the target device
let model = model.fork(&new_device);

// Don't: call to_device() and expect the transferred weights to be leaf parameters
```

## Lazy Parameters and Streaming Burnpack Records

`Param<T>` defers tensor allocation until first access. Likewise, `burn-pack` streams tensors via `Tensor::deferred`.

- **Why**: Loading a checkpoint into an uninitialized model avoids allocating and overwriting random initial weights.
- **Trade-off**: Inspecting `module.devices()` must use `Param::lazy_device` to avoid triggering premature allocation. See [Burnpack Serialization and Stores](./02-technical-concepts.md#burnpack-serialization-and-stores).

```rust
// Do: stream weights through ModuleSnapshot or ModuleRecord
let record = model.into_record();
record.save("model.bpk").unwrap();

// Don't: look for legacy Recorder traits or #[derive(Record)]
```
