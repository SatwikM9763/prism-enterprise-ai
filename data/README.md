# Dataset

All content is fictional and was written for PRISM. Kaveri Ridge Technologies is not a real company, and these policies are not legal or HR guidance.

## Policies

| ID | Policy | Version | Effective |
|---|---|---|---|
| TRV-001 | Travel and Expense | 3.2 | 2026-04-01 |
| RMT-002 | Remote and Hybrid Work | 2.0 | 2026-07-01 |
| SEC-003 | Information Security and Acceptable Use | 5.1 | 2026-02-15 |
| PRV-004 | Data Privacy and Retention | 1.4 | 2025-10-01 |
| PRC-005 | Procurement and Vendor Management | 2.3 | 2026-01-10 |
| LVE-006 | Leave and Attendance | 4.0 | 2026-01-01 |

## Evaluation questions

`evaluation/questions.jsonl` holds 40 questions, one per line.

| Category | Count | What a finished system should do |
|---|---|---|
| `answerable` | 24 | Answer and cite the evidence |
| `conflicting` | 8 | Show both rules and flag the disagreement |
| `unsupported` | 8 | Say that the policies do not answer the question |

Each question has a `reference_answer` and a list of `evidence`. Evidence is quoted word for word, and a test checks that every quote still exists in its policy. If you edit a policy, that test shows which questions need an update.

Some answerable questions use everyday words that the policies do not, such as "vacation" for "annual leave". Three need two passages. Two of the unsupported questions are close to real policy text: one asks for a hotel limit in London, and one asks about sick leave for contractors.

### Newer questions for written answers

`evaluation/fresh_questions.jsonl` holds 44 more questions about the same policies: 20 answerable, 8 conflicting and 16 unsupported. They were written before the answering step was changed and were used once, to compare the old and new versions. Answerable ones also list `facts`, the key words a full answer must contain. The conflicting ones cover the same eight contradictions as the table below, in new situations.

`evaluation/day8_questions.jsonl` holds another 44: 24 answerable, 8 conflicting and 12 unsupported. They were saved before the Day 8 redesign and were used once, to compare it with the existing version. The conflicting ones cover the same eight contradictions again.

## Practice questions

`development/` holds five other invented policies and 34 questions about them. Prompts are written and adjusted using these only, so the evaluation questions stay a fair test.

`training/practice.jsonl` holds 162 questions about 75 sentences in the six main policies, used to fine-tune the search model. An AI assistant wrote them. A test checks that none of those sentences is evidence for an evaluation question. As an extra check, every practice question was compared with the 40 by meaning. The closest pair, with a similarity of 0.67, asks how often the logs are checked and how long they are kept.

## Policy PDFs

`policy-pdfs/` holds three made-up files for trying out PDF reading. They are not part of the six main policies, because that would change what the evaluation questions mean.

| File | What it tests |
|---|---|
| `health-and-wellness.pdf` | Numbered sections, a table of contents, a table, and a sentence that continues on the next page |
| `internships-and-referrals.pdf` | Headings without numbers, "Rs." amounts, and no version or date |
| `scanned-page.pdf` | A picture of a page, which PRISM should refuse |

The health policy disagrees with LVE-006 on purpose: it asks for a medical certificate after 2 days of sick leave instead of 3. `questions.jsonl` holds 8 questions, which were used once. `source/` holds the HTML the PDFs were made from.

## Receipts

`receipts/receipts.jsonl` lists 33 made-up files: 29 receipts and 4 that are not receipts, to check that PRISM refuses them. Each record holds the printed lines and the details PRISM should find. The shops do not exist, and every file says "SAMPLE". Three receipts have a wrong total on purpose.

Thirteen are for practice and ten are for testing the reader. The ten named `policy-` test the comparison with the policies: each also holds the expected result of every check and the date to check it on, because a claim that is in time today is late next month. To draw the files again, run `swift data/receipts/make_samples.swift` from the project folder.

## Deliberate contradictions

| Question | Topic | One policy says | Another says |
|---|---|---|---|
| Q25 | Receipt threshold | TRV-001: above ₹500 | PRC-005: above ₹1,000 on corporate cards |
| Q26 | Claim deadline | TRV-001: 30 days | PRC-005: 15 days |
| Q27 | Home internet | RMT-002: up to ₹1,200 per month | TRV-001: not reimbursed |
| Q28 | Public Wi-Fi | RMT-002: allowed with VPN | SEC-003: never allowed |
| Q29 | Notice for work abroad | RMT-002: 15 business days | LVE-006: 30 business days around a holiday |
| Q30 | Small software purchases | PRC-005: no prior review | SEC-003: review always required |
| Q31 | Reporting exposed personal data | SEC-003: within 1 hour | PRV-004: within 24 hours |
| Q32 | Access log retention | SEC-003: 12 months | PRV-004: 180 days |

The newer policy is not automatically the right one. Deciding which rule wins belongs to the policy owners, so PRISM should report both.
