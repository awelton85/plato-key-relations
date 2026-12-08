# Phase 7: llama -> qwen: multiple choice (10 candidates: the true answer + other answers of the same relation)

Blank carrier, last subject token patched at layers 0..12, rotation fitted on the phase-5 pool. Cells: top-1 accuracy (95% interval), mean rank of the true answer (1 = best).

Shared-known facts (test + validation):

| relation | n | chance | blank (no patch) | self | rot | control |
|---|---|---|---|---|---|---|
| person_father | 111 | 10% | 14% (9%-22%), rank 3.8 | 99% (95%-100%), rank 1.0 | 95% (90%-98%), rank 1.1 | 17% (11%-25%), rank 4.3 |
| person_mother | 58 | 10% | 17% (10%-29%), rank 4.6 | 98% (91%-100%), rank 1.1 | 86% (75%-93%), rank 1.2 | 14% (7%-25%), rank 5.0 |
| company_ceo | 45 | 10% | 24% (14%-39%), rank 3.6 | 91% (79%-96%), rank 1.3 | 84% (71%-92%), rank 1.4 | 27% (16%-41%), rank 3.8 |
| person_occupation | 174 | 10% | 81% (75%-86%), rank 1.6 | 98% (94%-99%), rank 1.0 | 98% (94%-99%), rank 1.0 | 71% (64%-77%), rank 1.7 |
| person_native_language | 381 | 10% | 55% (50%-60%), rank 1.9 | 99% (98%-100%), rank 1.0 | 98% (96%-99%), rank 1.0 | 48% (43%-53%), rank 2.0 |
| person_plays_instrument | 123 | 17% | 36% (28%-45%), rank 2.3 | 85% (78%-91%), rank 1.2 | 91% (85%-95%), rank 1.1 | 21% (15%-29%), rank 2.4 |
| company_hq | 168 | 10% | 42% (35%-50%), rank 2.8 | 95% (91%-98%), rank 1.1 | 94% (89%-97%), rank 1.2 | 33% (27%-41%), rank 3.4 |
| **name answers pooled** | 214 | 10% | 17% (13%-23%), rank 4.0 | 97% (94%-99%), rank 1.1 | 91% (86%-94%), rank 1.2 | 18% (14%-24%), rank 4.4 |
| **category answers pooled** | 846 | 11% | 55% (52%-58%), rank 2.1 | 96% (95%-97%), rank 1.1 | 96% (94%-97%), rank 1.1 | 46% (43%-49%), rank 2.3 |

Dark facts (donor knows, recipient doesn't):

| relation | n | chance | blank (no patch) | rot | control |
|---|---|---|---|---|---|
| person_father | 273 | 10% | 12% (8%-16%), rank 5.1 | 76% (70%-81%), rank 1.6 | 10% (7%-14%), rank 5.2 |
| person_mother | 240 | 10% | 12% (8%-16%), rank 4.9 | 54% (47%-60%), rank 2.5 | 10% (7%-14%), rank 5.1 |
| company_ceo | 54 | 10% | 4% (1%-13%), rank 5.4 | 65% (51%-76%), rank 2.1 | 2% (0%-10%), rank 5.4 |
| person_occupation | 99 | 10% | 40% (31%-50%), rank 2.9 | 81% (72%-87%), rank 1.4 | 40% (31%-50%), rank 2.7 |
| person_native_language | 40 | 10% | 55% (40%-69%), rank 1.9 | 92% (80%-97%), rank 1.1 | 42% (29%-58%), rank 2.1 |
| person_plays_instrument | 113 | 17% | 20% (14%-29%), rank 2.7 | 72% (63%-79%), rank 1.4 | 12% (7%-19%), rank 2.7 |
| company_hq | 136 | 10% | 42% (34%-50%), rank 2.9 | 84% (77%-89%), rank 1.3 | 31% (24%-39%), rank 3.6 |
| **name answers pooled** | 567 | 10% | 11% (9%-14%), rank 5.0 | 65% (61%-69%), rank 2.0 | 9% (7%-12%), rank 5.2 |
| **category answers pooled** | 388 | 12% | 37% (32%-42%), rank 2.8 | 80% (76%-84%), rank 1.3 | 29% (25%-34%), rank 2.9 |
