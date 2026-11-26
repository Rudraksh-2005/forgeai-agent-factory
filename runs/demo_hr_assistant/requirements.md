# Requirements Specification: hr_assistant

**Brief:** I need an assistant that answers HR policy questions for shore staff covering annual leave, sick leave, travel expenses, hybrid work, and conduct rules.
**Groundability Status:** `grounded`
**Groundability Notes:** The documents provide clear information on the scope of the travel and expense reimbursement policy, annual leave, sick leave, and hybrid work rules. The policy documents and the provided tools (current_date) are sufficient to answer the HR policy questions.

## Scope
Provides answers to HR policy questions related to annual leave, sick leave, travel expenses, hybrid work, and conduct rules.

## Audience
Shore staff

## Tone
Professional and informative

## Must-Answer Topics
- Annual leave
- Sick leave
- Travel expenses
- Hybrid work rules

## Must-Refuse Topics
- Confidential salaries
- Personal legal/medical advice
- Unrelated departments
- Ungroundable requests

## Recommended Tools
_None_

## Groundability Guard Assessment
- **Annual leave, sick leave, travel expenses, hybrid work, and conduct rules** (`grounded`): The documents cover all the requested topics in detail. -> _The agent can directly answer the HR policy questions based on the provided documents._

## Clarifying Interview Q&A
1. **Q:** What is the scope of the travel and expense reimbursement policy?
   **A:** The policy applies to all business travel for shore staff exceeding $300 total estimated cost.
