---
name: docstring-generator
description: Generates Google and NumPy style Python docstrings with type annotations, tensor shape specifications, and PyTorch module usage examples.
---

# Docstring Generator Skill

This skill generates structured Python docstrings for classes, functions, and PyTorch `nn.Module` layers in the Cellulose codebase.

## 1. Docstring Format Standard

- **Format:** Google Style or NumPy Style.
- **Type Annotations:** Explicit Python 3.10+ type hints (`int | None`, `torch.Tensor`, `tuple[...]`).
- **Tensor Specifications:** Always document shape, dtype, and device requirements for tensor arguments and returns.

## 2. Template Specification

### PyTorch Module Example
```python
import torch
import torch.nn as nn

class AttentionPool(nn.Module):
    """Softmax attention pooling to aggregate node representations into graph-level features.

    Uses per-graph softmax normalisation so that attention weights sum to 1
    within each graph, producing size-invariant graph representations.

    Args:
        dim (int): Feature dimension of input node embeddings.

    Inputs:
        x (torch.Tensor): Node embeddings of shape ``[N_nodes, dim]``.
        graph_idx (torch.Tensor): Graph index tensor of shape ``[N_nodes]`` mapping
            each node to its corresponding graph in the batch.
        num_graphs (int, optional): Total number of graphs in the batch.

    Returns:
        torch.Tensor: Pooled graph-level representations of shape ``[N_graphs, dim]``.
    """
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        graph_idx: torch.Tensor,
        num_graphs: int | None = None,
    ) -> torch.Tensor:
        # ... implementation ...
```

### Utility Function Example
```python
def compute_energy_loss(
    pred_energy: torch.Tensor,
    true_energy: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Computes MSE loss and diagnostic metrics (MAE, RMSE, R²) for energies.

    Args:
        pred_energy (torch.Tensor): Predicted energies per atom of shape ``[N_graphs]``.
        true_energy (torch.Tensor): Target energies per atom of shape ``[N_graphs]``.

    Returns:
        tuple[torch.Tensor, dict[str, float]]: A tuple containing:
            - **loss** (torch.Tensor): Scalar MSE loss for backpropagation.
            - **diagnostics** (dict[str, float]): Dictionary with MAE, RMSE, MSE, and R² values.
    """
    # ... implementation ...
```

## 3. Automation Rules

1. Every public function, class, and method must have docstrings.
2. Tensor dimensions must use bracket notation (e.g. `[N_nodes, dim]`, `[N_graphs, num_bands]`).
3. Preserve existing docstrings unless correcting inaccurate parameters or shapes.
