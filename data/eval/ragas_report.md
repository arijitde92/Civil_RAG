# RAG Evaluation Report (Ragas)

Items: 8 | k = 6 | judge: `gpt-4.1-mini` | generator: `Qwen/Qwen3-32B`

## Overall
| metric | mean | n scored |
|---|---|---|
| context_recall | 0.8125 | 8/8 |
| context_precision_with_reference | 1.0000 | 1/8 |
| answer_relevancy | 0.7060 | 2/8 |
| faithfulness | 0.5643 | 8/8 |
| retrieval_hit_rate (deterministic) | 0.8750 | 8/8 |

## Per language
| group | n | context_recall | context_precision_with_reference | answer_relevancy | faithfulness | hit_rate |
|---|---|---|---|---|---|---|
| en | 3 | 0.833 | 1.000 | 1.000 | 0.516 | 1.000 |
| hi | 2 | 0.500 | nan | nan | 0.500 | 0.500 |
| hi_latn | 2 | 1.000 | nan | 0.412 | 0.583 | 1.000 |
| mixed | 1 | 1.000 | nan | nan | 0.800 | 1.000 |

## Per document
| group | n | context_recall | context_precision_with_reference | answer_relevancy | faithfulness | hit_rate |
|---|---|---|---|---|---|---|
| CPWD-GCC-2020_construction-contract_EN_selectable-text.pdf | 2 | 0.750 | nan | nan | 0.607 | 1.000 |
| IS13920-1993_ductile-detailing_EN_image-only-scan.pdf | 2 | 1.000 | 1.000 | 0.706 | 0.417 | 1.000 |
| PMGSY-III-guidelines_HINDI_image-only-scan.pdf | 1 | 1.000 | nan | nan | 0.500 | 1.000 |
| PMGSY-III-summary_HINDI_selectable-text.pdf | 1 | 1.000 | nan | nan | 0.800 | 1.000 |
| RHB-BSR-2024_schedule-of-rates_EN.pdf | 1 | 1.000 | nan | nan | 0.667 | 1.000 |
| SP16-1980_design-aids-RC_dense-tables_EN.pdf | 1 | 0.000 | nan | nan | 0.500 | 0.000 |
