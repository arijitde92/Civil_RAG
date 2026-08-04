# Golden dataset — human review pass

Generated 64 items (`golden_qa.jsonl.raw`), kept **52**, dropped 12.

Criterion: the question must be answerable from its source chunk alone, and must
concern document content rather than scan artifacts or publisher boilerplate.

## Dropped

| id | reason |
|---|---|
| golden-003 | source table is entirely empty cells; reference itself states no data present |
| golden-004 | drishtiias.com website logo caption — publisher branding, not construction content |
| golden-019 | OCR-garbled chart headers (DAL/HAR SPACINO); reference '0-00 and 20228' is nonsense |
| golden-023 | handwritten date on a signature stamp; caption reads 10/6/2022 vs reference 10/03/2022 |
| golden-025 | source chunk is corrupted OCR; reference itself states no rate/rule is present |
| golden-029 | reference fact ('quick sand, loose fills') does not appear in the source chunk |
| golden-036 | question is G.I.-sheet-specific but the chunk holds only generic rate inclusions |
| golden-037 | Right to Information Act scan stamp (Public.Resource.Org artifact), not document content |
| golden-050 | '150 cm' slab thickness is an OCR error for 15.0 cm; reference '15 N/mm to 415 N/m' garbled |
| golden-051 | reference '200 times the rent' does not appear in the source chunk |
| golden-062 | malformed premise — asks for 'IS 13920 headquarters'; source lists BIS branch offices |
| golden-063 | answer is the drishtiias.com source URL, not construction-document content |
