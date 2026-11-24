# Custom Rust inference for Policies

The Viewer runs Checkpoints with a small hand-written MLP forward pass in Rust, reading weights exported from PyTorch to a simple file, instead of using ONNX Runtime. This avoids a heavy native dependency (and its DLL hassle on Windows), keeps a future WASM build trivial, and is plenty fast for networks this small. A parity test checks that Rust and PyTorch outputs match within a small tolerance (1e-5) on exported weights.

## Consequences

Policy architectures are restricted to what the Rust side implements (stacked dense layers with standard activations). Adding memory (an LSTM/GRU) means extending the Rust inference too.
