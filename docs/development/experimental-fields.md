# Experimental prepared execution fields

A CPU `ExecutionField` composes two existing prepared Product2 operations.
The first stage emits two pairwise products, and the second multiplies those
results. Each stage retains its native prepared topology and trainable Torch
coefficient parameters.

```python
import torch
from cellerator.experimental.fields import ExecutionField
from cellerator.torch.product2 import Product2Module

first = Product2Module(
    torch.tensor([0.5, 1.25], dtype=torch.float32),
    torch.tensor([0, 1], dtype=torch.int64),
    torch.tensor([1, 2], dtype=torch.int64),
)
second = Product2Module(
    torch.tensor([2.0], dtype=torch.float32),
    torch.tensor([0], dtype=torch.int64),
    torch.tensor([1], dtype=torch.int64),
)
field = ExecutionField((("pairwise", first), ("combine", second)), input_extent=3)
x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, requires_grad=True)
result = field(field.bind(x))
result.sum().backward()
```

Forward runs in stage order. Torch applies the first-order custom backwards
in reverse and owns the optimizer lifecycle. The test compares the forward and all input and
coefficient gradients against the independent Torch expression
`(x[0] * x[1] * first.coefficients[0]) * (x[1] * x[2] * first.coefficients[1]) * second.coefficients[0]`.
See the [prepared field test](../../tests/experimental/test_fields.py) and
[Product2 binding contract](python-bindings.md#host-python-and-product2).

## Contract

- A field uses ordered stage names, fixed packet extents and Product2 index
  buffers. Change indices through `rebind_structure()`, which prepares
  the changed stage and advances the structure epoch. Bind inputs again
  because earlier input bindings belong to the previous epoch.
- `bind(tensor)` accepts a rank-one strided CPU FP32 tensor of the required
  extent. A compatible new input advances its binding generation while
  keeping the prepared topology. The existing Product2 Torch adapter
  materializes NumPy-compatible inputs as needed.
- A coefficient update advances the observed value generation, including
  after an ordinary Torch optimizer step. Compatible value updates keep
  the prepared handles. The field borrows the supplied input tensor.
- The implemented route is ordered CPU Product2 composition. See
  [research and evidence](../experiments_and_history.qmd) for the broader
  execution programs and [Texo](https://github.com/tumlinso/Texo) for the
  language compiler.
