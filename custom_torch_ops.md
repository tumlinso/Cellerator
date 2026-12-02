# Custom Torch operations

## SELL matrix multiplication

| Property | Contract |
|---|---|
| Owner | Native sparse matrix operations and the optional SELL Torch adapter |
| Status | Validated for first-order eager training on V100 with Torch 2.7.0 |
| Python | A SELL tensor constructed by `cellerator.tensor` participates in eager `torch.mm(A, W)`, `A.mm(W)`, and rank-two `A @ W`. |
| C++ | The optional typed SELL handle supplies `A.mm(W)` and returns a dense ATen tensor. |
| CUDA | A row-packed Sliced-ELL matrix multiplies a strided dense weight on the current stream. The operation reads the original packet and skips padding. |
| Precision | The two operands have the same FP16 or FP32 dtype. Accumulation uses FP32 and the result has the operand dtype. |
| Backward | Fixed SELL input and first-order dense weight gradient. A retained input keeps its numerical value across staging slot reuse. |
| Placement | Operands share one device. Each process owns its local stream dependencies and packet residency. |
| Implementation | [Torch adapter](src/interop/torch/sell.cc) and [CUDA multiplication](src/ops/matrix/sparse/sliced_ell.cu) |
| Evidence | [C++ public tests](tests/interop/torch_sell_test.cc), [Python public tests](tests/interop/test_sell_tensor.py), and [performance qualification](bench/torch_sell/README.md) |
