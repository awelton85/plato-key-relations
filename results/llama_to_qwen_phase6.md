# Phase 6: llama -> qwen: rotation vs. flexible linear map

Fit pool 7110 facts (as phase 5). Ridge strength 1 (chosen on held-out pool facts). Held-out relative residual at the patch layer: rotation 0.682, ridge 0.493.

Held-out diagnostics (no model run): rot | name-answer relations: matched 99%, median residual 0.48 (n=117); rot | category relations: matched 95%, median residual 0.82 (n=154); rot | all held-out: matched 94%, median residual 0.69 (n=711); ridge | name-answer relations: matched 99%, median residual 0.44 (n=117); ridge | category relations: matched 98%, median residual 0.59 (n=154); ridge | all held-out: matched 94%, median residual 0.53 (n=711)
Blank carrier, last subject token patched at layers 0..12. Identity check: 30/30 unchanged. Cells: rate (95% interval).

Shared-known facts (test + validation):

| relation | n | self | rot | ridge | ridge_norm |
|---|---|---|---|---|---|
| person_father | 111 | 51% (42%-60%) | 11% (6%-18%) | 17% (11%-25%) | 17% (11%-25%) |
| person_mother | 58 | 67% (54%-78%) | 22% (14%-35%) | 17% (10%-29%) | 19% (11%-31%) |
| company_ceo | 45 | 64% (50%-77%) | 31% (20%-46%) | 31% (20%-46%) | 33% (21%-48%) |
| person_occupation | 174 | 94% (90%-97%) | 91% (86%-94%) | 90% (84%-93%) | 92% (87%-95%) |
| person_native_language | 381 | 97% (94%-98%) | 96% (94%-98%) | 98% (96%-99%) | 98% (96%-99%) |
| person_plays_instrument | 123 | 85% (77%-90%) | 92% (86%-96%) | 85% (77%-90%) | 89% (82%-93%) |
| company_hq | 168 | 74% (67%-80%) | 65% (58%-72%) | 66% (59%-73%) | 68% (60%-74%) |
| **name answers pooled** | 214 | 58% (52%-65%) | 18% (14%-24%) | 20% (15%-26%) | 21% (16%-27%) |
| **category answers pooled** | 846 | 90% (88%-92%) | 88% (86%-90%) | 88% (86%-90%) | 89% (87%-91%) |

Dark facts (donor knows, recipient doesn't):

| relation | n | rot | ridge | ridge_norm |
|---|---|---|---|---|
| person_father | 273 | 3% (1%-6%) | 4% (2%-7%) | 4% (2%-7%) |
| person_mother | 240 | 3% (1%-6%) | 2% (1%-5%) | 3% (1%-6%) |
| company_ceo | 54 | 4% (1%-13%) | 6% (2%-15%) | 4% (1%-13%) |
| person_occupation | 99 | 48% (39%-58%) | 32% (24%-42%) | 41% (32%-51%) |
| person_native_language | 40 | 75% (60%-86%) | 80% (65%-90%) | 72% (57%-84%) |
| person_plays_instrument | 113 | 70% (61%-78%) | 50% (41%-59%) | 55% (46%-64%) |
| company_hq | 136 | 38% (30%-47%) | 37% (29%-45%) | 39% (31%-47%) |
| **name answers pooled** | 567 | 3% (2%-5%) | 3% (2%-5%) | 3% (2%-5%) |
| **category answers pooled** | 388 | 54% (49%-59%) | 44% (39%-49%) | 48% (43%-53%) |

