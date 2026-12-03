# Rule: Testing Standards & Coverage

*Activation Mode: Glob (`**/tests/**`, `**/*_test.py`, `**/test_*.py`)*

## 1. Test Targets & Execution

| Mode | Command | Scope |
| :--- | :--- | :--- |
| **Unit Tests** | `uv run pytest tests/` | Model heads, data transformations, loss functions |
| **Dry-Run Training** | `uv run python train.py --data_fraction 0.01 --max_epochs 1` | Full training orchestrator integration test |
| **Compilation Gate** | `python -m py_compile *.py` | Python syntax & compilation check |

## 2. Naming Conventions

- **Test Files:** `test_<component>.py` inside `tests/` (e.g., `test_models.py`, `test_losses.py`, `test_data.py`).
- **Test Classes:** PascalCase class name + `Test` suffix (e.g., `AttentionPoolTest`, `ElectronicLossesTest`).
- **Test Cases:** Descriptive snake_case verbs (e.g., `test_attention_pool_output_shape`, `test_energy_loss_non_negative`).

## 3. Framework & Assertions

- **Framework:** `pytest` and `torch.testing` exclusively.
- **Floating Point Comparisons:** Use `torch.testing.assert_close` or `pytest.approx` for tensor comparisons with explicit tolerances (`rtol`, `atol`).
- **Device Safety:** Ensure tests run on CPU by default and explicitly guard CUDA tests with `pytest.mark.skipif(not torch.cuda.is_available(), ...)`.

## 4. Verification Gate

- All modified Python source files must pass `python -m py_compile` and relevant unit tests before task completion.
- New public classes or loss functions require corresponding unit tests.
- Never modify test assertions to force failing tests to pass — fix the root cause in source code instead.
