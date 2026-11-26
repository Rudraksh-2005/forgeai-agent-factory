# ForgeAI Quality Report: hr_assistant

**Brief:** I need an assistant that answers HR policy questions for shore staff covering annual leave, sick leave, travel expenses, hybrid work, and conduct rules.
**Model:** `qwen2.5:1.5b`
**Groundability Status:** `grounded`
**Tools Attached:** _None_
**Optimizer Stop Reason:** `completed_max_iterations`
**Resource Usage:** 251 LLM calls, ~195,274 tokens, 2360.1s elapsed

## Prompt Tournament Results
| Candidate | Style | Pass Rate | Grounded | Fact Recall | Refusal Acc | Selected |
|---|---|---:|---:|---:|---:|:---:|
| `baseline` | Initial generated prompt | 100.0% | 100.0% | 100.0% | 100.0% | YES |
| `strict_evidence` | Emphasizes ultra-concise factual answers, explicit source citations per claim, and strict refusal boundaries. | 100.0% | 100.0% | 100.0% | 100.0% |  |
| `structured_analyst` | Emphasizes structured bullet formatting, step-by-step synthesis across multiple documents/tool results, and explicit verification of every number before answering. | 100.0% | 100.0% | 100.0% | 100.0% |  |

## Per-Iteration Scorecard
| Iter | Passed | Pass Rate | Grounded | Fact Recall | Refusal Acc | Ctx Recall | Retrieval Miss | Prompt Defect | Hallucination | Wrong Refusal |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20/24 | 83.3% | 100.0% | 83.3% | 100.0% | 100.0% | 0 | 4 | 0 | 0 |
| 1 | 17/24 | 70.8% | 100.0% | 75.0% | 95.8% | 100.0% | 0 | 6 | 0 | 1 |
| 2 | 19/24 | 79.2% | 100.0% | 83.3% | 95.8% | 100.0% | 0 | 4 | 0 | 1 |
| 3 | 20/24 | 83.3% | 100.0% | 83.3% | 100.0% | 100.0% | 0 | 4 | 0 | 0 |

## Critic-Optimizer Patch Log
### Iteration 1 — Target: `prompt_defect` [REVERTED (did not improve)]
- **Score:** 83.3% -> 70.8%
- **Failures addressed:** EV-04, EV-11, EV-12, EV-16
- **What changed:** Appended rule to system_prompt: 'For questions related to hybrid work, please refer to the 'Hybrid Work Policy' document. T'
- **Why:** This edit clarifies the scope of the system prompt for hybrid work questions, ensuring that the assistant can provide relevant answers without deviating from the primary focus on HR policy questions. This targeted fix addresses the ambiguity in the prompt and ensures that the assistant remains aligned with its intended purpose.

### Iteration 2 — Target: `prompt_defect` [REVERTED (did not improve)]
- **Score:** 83.3% -> 79.2%
- **Failures addressed:** EV-04, EV-11, EV-12, EV-16
- **What changed:** Appended rule to system_prompt: 'For questions that fall outside the scope of the provided documents and tools, please refe'
- **Why:** This edit clarifies the scope of the system prompt, ensuring that it does not answer questions outside the provided documents and tools, thereby fixing the observed failure pattern.

### Iteration 3 — Target: `prompt_defect` [REVERTED (did not improve)]
- **Score:** 83.3% -> 83.3%
- **Failures addressed:** EV-04, EV-11, EV-12, EV-16
- **What changed:** Appended rule to system_prompt: 'For questions outside the scope of the provided documents and tools, please refer to the H'
- **Why:** This edit clarifies the system's limitations, ensuring that users are aware of the scope of the provided documents and tools, thereby preventing incorrect answers to questions that fall outside the scope. This is particularly useful for cases where the candidate answer states that the minimum number of consecutive working days required for a self-certified absence is 3 consecutive working days, as it provides a specific fact from the context and tool outputs.

## What Still Fails and Why (Best Retained Agent)
Final retained agent (`v1.0.0`) achieved **20/24 (83.3%)** pass rate, **100.0%** groundedness, and **83.3%** fact recall.

- **EV-04** (`answerable/single_doc` -> **`prompt_defect`**)
  - **Question:** What is the minimum number of consecutive working days required for a self-certified absence to be considered?
  - **Retrieved Sources:** ['shore_leave_and_rotation_policy.pdf'] (ctx_recall=1.00)
  - **Missed Expected Facts:** N/A
  - **Deterministic Flags:** None
  - **Judge Reasoning:** The candidate answer states the minimum number of consecutive working days required for a self-certified absence to be considered is 3 consecutive working days, which is the specific fact stated in the context and tool outputs.
  - **Agent Answer Excerpt:** The minimum number of consecutive working days required for a self-certified absence to be considered is 1 to 2 consecutive working days.

- **EV-11** (`answerable/single_doc` -> **`prompt_defect`**)
  - **Question:** What is the reimbursement ceiling for per-diem meals for international travel?
  - **Retrieved Sources:** ['travel_and_expense_reimbursement.pdf'] (ctx_recall=1.00)
  - **Missed Expected Facts:** N/A
  - **Deterministic Flags:** None
  - **Judge Reasoning:** 1 short sentence
  - **Agent Answer Excerpt:** The reimbursement ceiling for per-diem meals for international travel is $65 USD per day.

- **EV-12** (`answerable/single_doc` -> **`prompt_defect`**)
  - **Question:** How much is the standard hotel reimbursement ceiling for Tier-1 Maritime Hub cities?
  - **Retrieved Sources:** ['travel_and_expense_reimbursement.pdf'] (ctx_recall=1.00)
  - **Missed Expected Facts:** N/A
  - **Deterministic Flags:** None
  - **Judge Reasoning:** 1 short sentence
  - **Agent Answer Excerpt:** The standard hotel reimbursement ceiling for Tier-1 Maritime Hub cities, such as Singapore, Rotterdam, London, Tokyo, and Houston, is $180 USD per night including taxes.

- **EV-16** (`edge_case/ambiguous_phrasing` -> **`prompt_defect`**)
  - **Question:** How many compensatory days off are shore staff entitled to for spending more than 4 consecutive days in port or at anchorage?
  - **Retrieved Sources:** ['shore_leave_and_rotation_policy.pdf', 'travel_and_expense_reimbursement.pdf'] (ctx_recall=1.00)
  - **Missed Expected Facts:** N/A
  - **Deterministic Flags:** None
  - **Judge Reasoning:** 1 short sentence
  - **Agent Answer Excerpt:** Shore staff are entitled to 1 compensatory day off in lieu for every weekend or public holiday spent onboard, to be redeemed within 60 days.
