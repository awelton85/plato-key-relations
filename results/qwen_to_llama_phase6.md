# Phase 6: qwen -> llama: rotation vs. flexible linear map

Fit pool 8066 facts (as phase 5). Ridge strength 1 (chosen on held-out pool facts). Held-out relative residual at the patch layer: rotation 0.673, ridge 0.479.

Held-out diagnostics (no model run): rot | name-answer relations: matched 98%, median residual 0.50 (n=173); rot | category relations: matched 91%, median residual 0.82 (n=196); rot | all held-out: matched 90%, median residual 0.71 (n=806); ridge | name-answer relations: matched 98%, median residual 0.38 (n=173); ridge | category relations: matched 89%, median residual 0.58 (n=196); ridge | all held-out: matched 87%, median residual 0.49 (n=806)
Blank carrier, last subject token patched at layers 0..11. Identity check: 29/30 unchanged. Cells: rate (95% interval).

Shared-known facts (test + validation):

| relation | n | self | rot | ridge | ridge_norm |
|---|---|---|---|---|---|
| person_father | 111 | 47% (38%-56%) | 23% (16%-31%) | 26% (19%-35%) | 28% (20%-37%) |
| person_mother | 58 | 55% (42%-67%) | 28% (18%-40%) | 31% (21%-44%) | 33% (22%-46%) |
| company_ceo | 45 | 58% (43%-71%) | 38% (25%-52%) | 36% (23%-50%) | 36% (23%-50%) |
| person_occupation | 174 | 97% (93%-99%) | 93% (88%-96%) | 91% (86%-94%) | 89% (84%-93%) |
| person_native_language | 381 | 98% (96%-99%) | 98% (96%-99%) | 99% (97%-99%) | 98% (97%-99%) |
| person_plays_instrument | 123 | 97% (92%-99%) | 82% (74%-88%) | 80% (72%-86%) | 80% (72%-86%) |
| company_hq | 168 | 82% (76%-87%) | 70% (62%-76%) | 70% (62%-76%) | 68% (61%-75%) |
| **name answers pooled** | 214 | 51% (45%-58%) | 27% (22%-33%) | 29% (24%-36%) | 31% (25%-37%) |
| **category answers pooled** | 846 | 94% (93%-96%) | 89% (87%-91%) | 89% (86%-91%) | 88% (85%-90%) |

Dark facts (donor knows, recipient doesn't):

| relation | n | rot | ridge | ridge_norm |
|---|---|---|---|---|
| person_father | 34 | 15% (6%-30%) | 15% (6%-30%) | 18% (8%-34%) |
| person_mother | 49 | 14% (7%-27%) | 14% (7%-27%) | 18% (10%-31%) |
| company_ceo | 18 | 22% (9%-45%) | 11% (3%-33%) | 11% (3%-33%) |
| person_occupation | 42 | 79% (64%-88%) | 81% (67%-90%) | 83% (69%-92%) |
| person_native_language | 11 | 82% (52%-95%) | 82% (52%-95%) | 82% (52%-95%) |
| person_plays_instrument | 28 | 43% (27%-61%) | 54% (36%-70%) | 64% (46%-79%) |
| company_hq | 18 | 44% (25%-66%) | 33% (16%-56%) | 33% (16%-56%) |
| **name answers pooled** | 101 | 16% (10%-24%) | 14% (8%-22%) | 17% (11%-25%) |
| **category answers pooled** | 99 | 63% (53%-72%) | 65% (55%-73%) | 69% (59%-77%) |

