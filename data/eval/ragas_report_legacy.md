# RAG Evaluation Report (Ragas)

Items: 8 | k = 6 | judge: `gpt-4.1-mini` | generator: `Qwen/Qwen3-32B`

## Overall
| metric | mean |
|---|---|
| context_recall | 0.5000 |
| llm_context_precision_with_reference | 0.6667 |
| answer_relevancy | 0.6859 |
| faithfulness | 0.4643 |
| retrieval_hit_rate (deterministic) | 0.7500 |

## Per language
| group | n | context_recall | llm_context_precision_with_reference | answer_relevancy | faithfulness | hit_rate |
|---|---|---|---|---|---|---|
| en | 3 | 0.667 | 1.000 | 1.000 | 0.405 | 1.000 |
| hi | 2 | 0.250 | 1.000 | 0.425 | 0.417 | 0.500 |
| hi_latn | 2 | 0.250 | 0.000 | 0.394 | 0.333 | 0.500 |
| mixed | 1 | 1.000 | nan | 0.849 | 1.000 | 1.000 |

## Per document
| group | n | context_recall | llm_context_precision_with_reference | answer_relevancy | faithfulness | hit_rate |
|---|---|---|---|---|---|---|
| CPWD-GCC-2020_construction-contract_EN_selectable-text.pdf | 2 | 0.500 | 1.000 | 0.925 | 0.607 | 1.000 |
| IS13920-1993_ductile-detailing_EN_image-only-scan.pdf | 2 | 0.250 | 0.500 | 0.500 | 0.000 | 0.500 |
| PMGSY-III-guidelines_HINDI_image-only-scan.pdf | 1 | 1.000 | nan | 1.000 | 0.500 | 1.000 |
| PMGSY-III-summary_HINDI_selectable-text.pdf | 1 | 1.000 | nan | 0.849 | 1.000 | 1.000 |
| RHB-BSR-2024_schedule-of-rates_EN.pdf | 1 | 0.500 | nan | 0.788 | 0.667 | 1.000 |
| SP16-1980_design-aids-RC_dense-tables_EN.pdf | 1 | 0.000 | nan | 0.000 | 0.333 | 0.000 |
