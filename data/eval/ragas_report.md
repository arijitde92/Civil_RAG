# RAG Evaluation Report (Ragas)

Items: 12 | k = 6 | judge: `gpt-4.1-mini` | generator: `Qwen/Qwen3-32B`

## Overall
| metric | mean | n scored |
|---|---|---|
| context_recall | 0.7639 | 12/12 |
| context_precision | 0.9416 | 12/12 |
| answer_relevancy | 0.8488 | 12/12 |
| faithfulness | 0.6631 | 12/12 |
| retrieval_hit_rate (deterministic) | 0.9167 | 12/12 |

## Per language
| group | n | context_recall | context_precision | answer_relevancy | faithfulness | hit_rate |
|---|---|---|---|---|---|---|
| en | 7 | 0.810 | 0.982 | 0.955 | 0.670 | 1.000 |
| hi | 2 | 0.250 | 0.819 | 0.710 | 0.550 | 0.500 |
| hi_latn | 2 | 1.000 | 0.892 | 0.600 | 0.583 | 1.000 |
| mixed | 1 | 1.000 | 1.000 | 0.883 | 1.000 | 1.000 |

## Per document
| group | n | context_recall | context_precision | answer_relevancy | faithfulness | hit_rate |
|---|---|---|---|---|---|---|
| CPWD-GCC-2020_construction-contract_EN_selectable-text.pdf | 4 | 0.667 | 0.969 | 0.908 | 0.839 | 1.000 |
| IS13920-1993_ductile-detailing_EN_image-only-scan.pdf | 2 | 0.750 | 0.908 | 0.706 | 0.250 | 1.000 |
| PMGSY-III-guidelines_HINDI_image-only-scan.pdf | 1 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 |
| PMGSY-III-summary_HINDI_selectable-text.pdf | 1 | 1.000 | 1.000 | 0.883 | 1.000 | 1.000 |
| RHB-BSR-2024_schedule-of-rates_EN.pdf | 2 | 1.000 | 0.983 | 0.894 | 0.667 | 1.000 |
| SP16-1980_design-aids-RC_dense-tables_EN.pdf | 1 | 0.000 | 0.639 | 0.511 | 0.600 | 0.000 |
| diagram_IS13920-fig8-column-shear-force.png | 1 | 1.000 | 1.000 | 0.958 | 0.667 | 1.000 |
