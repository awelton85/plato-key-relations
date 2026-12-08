# Phase 4: llama -> qwen: rotation fitted on the same kind of subject

Blank carrier, last subject token patched at layers 0..12. Fit-set sizes: global 3158, typed_person 1519, random_person 1519, typed_company 263, random_company 263.
Identity check: 30/30 unchanged. Cells: rate (95% interval).

Shared-known facts (test + validation):

| relation | n | self | global | typed | random (same size as typed) |
|---|---|---|---|---|---|
| person_father (name answer) | 111 | 51% (42%-60%) | 15% (10%-23%) | 12% (7%-19%) | 6% (3%-12%) |
| person_mother (name answer) | 58 | 67% (54%-78%) | 29% (19%-42%) | 24% (15%-37%) | 14% (7%-25%) |
| company_ceo (name answer) | 45 | 64% (50%-77%) | 27% (16%-41%) | 18% (9%-31%) | 2% (0%-12%) |
| person_occupation | 174 | 94% (90%-97%) | 91% (86%-95%) | 90% (85%-94%) | 90% (85%-94%) |
| person_native_language | 381 | 97% (94%-98%) | 96% (94%-98%) | 96% (93%-97%) | 96% (93%-97%) |
| person_plays_instrument | 123 | 85% (77%-90%) | 92% (86%-96%) | 89% (83%-94%) | 91% (85%-95%) |
| company_hq | 168 | 74% (67%-80%) | 61% (53%-68%) | 47% (40%-55%) | 35% (28%-43%) |
| **name answers pooled** | 214 | 58% (52%-65%) | 21% (17%-27%) | 16% (12%-22%) | 7% (5%-12%) |
| **category answers pooled** | 846 | 90% (88%-92%) | 87% (85%-90%) | 84% (81%-86%) | 82% (79%-84%) |

Dark facts (donor knows, recipient doesn't):

| relation | n | global | typed | random |
|---|---|---|---|---|
| person_father | 273 | 3% (2%-6%) | 3% (1%-5%) | 3% (1%-6%) |
| person_mother | 240 | 3% (1%-6%) | 2% (1%-4%) | 2% (1%-5%) |
| company_ceo | 54 | 4% (1%-13%) | 0% (0%-7%) | 0% (0%-7%) |
| person_occupation | 99 | 47% (38%-57%) | 48% (39%-58%) | 44% (35%-54%) |
| person_native_language | 40 | 80% (65%-90%) | 82% (68%-91%) | 82% (68%-91%) |
| person_plays_instrument | 113 | 73% (64%-80%) | 74% (66%-81%) | 72% (63%-79%) |
| company_hq | 136 | 39% (31%-47%) | 32% (24%-40%) | 24% (17%-31%) |
| **name answers pooled** | 567 | 3% (2%-5%) | 2% (1%-3%) | 2% (1%-4%) |
| **category answers pooled** | 388 | 55% (50%-60%) | 54% (49%-59%) | 49% (44%-54%) |
