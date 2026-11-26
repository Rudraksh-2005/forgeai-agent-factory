# Factory vs Human Baseline Comparison (HR Policy Assistant)

Evaluated on identical auto-generated test set (`24` cases) using `qwen2.5:1.5b`.

| Metric | Factory Agent (`v1.0.0`) | Hand-Written Baseline |
|---|---:|---:|
| Pass Rate | 83.3% (20/24) | 83.3% (20/24) |
| Grounded Rate | 100.0% | 100.0% |
| Avg Fact Recall | 83.3% | 83.3% |
| Refusal Accuracy | 100.0% | 100.0% |
| Avg Context Recall | 100.0% | 100.0% |

## Where the Factory Beats the Human Baseline (1 cases)
- **EV-01** (`single_doc`): Baseline failed with `prompt_defect` — What is the hybrid work schedule for shore staff at OceanLine Maritime?

## Where the Human Baseline Beats the Factory (1 cases)
- **EV-16** (`ambiguous_phrasing`): Factory failed with `prompt_defect` — How many compensatory days off are shore staff entitled to for spending more than 4 consecutive days in port or at anchorage?
