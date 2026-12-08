# Phase 7b: llama -> qwen: dark facts with the recipient's own key, multiple choice (10 candidates: the true answer + other answers of the same relation)

Blank carrier, last subject token patched at layers 0..12, rotation fitted on the phase-5 pool. Cells: top-1 accuracy (95% interval), mean rank of the true answer (1 = best).

Dark facts (donor knows, recipient doesn't): recipient's OWN key (7b) next to phase 7's conditions:

| relation | n | chance | blank (no patch) | self (own key) | rot (donor, rotated) | control |
|---|---|---|---|---|---|---|
| person_father | 273 | 10% | 12% (8%-16%), rank 5.1 | 89% (84%-92%), rank 1.3 | 76% (70%-81%), rank 1.6 | 10% (7%-14%), rank 5.2 |
| person_mother | 240 | 10% | 12% (8%-16%), rank 4.9 | 70% (64%-75%), rank 1.9 | 54% (47%-60%), rank 2.5 | 10% (7%-14%), rank 5.1 |
| company_ceo | 54 | 10% | 4% (1%-13%), rank 5.4 | 70% (57%-81%), rank 2.1 | 65% (51%-76%), rank 2.1 | 2% (0%-10%), rank 5.4 |
| person_occupation | 99 | 10% | 40% (31%-50%), rank 2.9 | 51% (41%-60%), rank 2.1 | 81% (72%-87%), rank 1.4 | 40% (31%-50%), rank 2.7 |
| person_native_language | 40 | 10% | 55% (40%-69%), rank 1.9 | 70% (55%-82%), rank 1.6 | 92% (80%-97%), rank 1.1 | 42% (29%-58%), rank 2.1 |
| person_plays_instrument | 113 | 17% | 20% (14%-29%), rank 2.7 | 24% (17%-33%), rank 2.3 | 72% (63%-79%), rank 1.4 | 12% (7%-19%), rank 2.7 |
| company_hq | 136 | 10% | 42% (34%-50%), rank 2.9 | 71% (62%-78%), rank 1.7 | 84% (77%-89%), rank 1.3 | 31% (24%-39%), rank 3.6 |
| **name answers pooled** | 567 | 10% | 11% (9%-14%), rank 5.0 | 79% (75%-82%), rank 1.6 | 65% (61%-69%), rank 2.0 | 9% (7%-12%), rank 5.2 |
| **category answers pooled** | 388 | 12% | 37% (32%-42%), rank 2.8 | 52% (47%-57%), rank 2.0 | 80% (76%-84%), rank 1.3 | 29% (25%-34%), rank 2.9 |
