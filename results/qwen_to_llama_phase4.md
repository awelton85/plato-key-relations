# Phase 4: qwen -> llama: rotation fitted on the same kind of subject

Blank carrier, last subject token patched at layers 0..11. Fit-set sizes: global 3158, typed_person 1519, random_person 1519, typed_company 263, random_company 263.
Identity check: 30/30 unchanged. Cells: rate (95% interval).

Shared-known facts (test + validation):

| relation | n | self | global | typed | random (same size as typed) |
|---|---|---|---|---|---|
| person_father (name answer) | 111 | 47% (38%-56%) | 16% (11%-24%) | 13% (8%-20%) | 15% (10%-23%) |
| person_mother (name answer) | 58 | 55% (42%-67%) | 31% (21%-44%) | 28% (18%-40%) | 22% (14%-35%) |
| company_ceo (name answer) | 45 | 58% (43%-71%) | 31% (20%-46%) | 24% (14%-39%) | 11% (5%-23%) |
| person_occupation | 174 | 97% (93%-99%) | 90% (85%-94%) | 87% (81%-91%) | 91% (86%-94%) |
| person_native_language | 381 | 98% (96%-99%) | 97% (95%-98%) | 98% (96%-99%) | 98% (96%-99%) |
| person_plays_instrument | 123 | 97% (92%-99%) | 80% (73%-87%) | 81% (74%-87%) | 81% (74%-87%) |
| company_hq | 168 | 82% (76%-87%) | 65% (57%-72%) | 51% (44%-59%) | 45% (38%-53%) |
| **name answers pooled** | 214 | 51% (45%-58%) | 23% (18%-29%) | 19% (14%-25%) | 16% (12%-22%) |
| **category answers pooled** | 846 | 94% (93%-96%) | 87% (84%-89%) | 84% (81%-86%) | 83% (81%-86%) |

Dark facts (donor knows, recipient doesn't):

| relation | n | global | typed | random |
|---|---|---|---|---|
| person_father | 34 | 9% (3%-23%) | 9% (3%-23%) | 21% (10%-37%) |
| person_mother | 49 | 8% (3%-19%) | 8% (3%-19%) | 12% (6%-24%) |
| company_ceo | 18 | 28% (12%-51%) | 6% (1%-26%) | 0% (0%-18%) |
| person_occupation | 42 | 81% (67%-90%) | 86% (72%-93%) | 81% (67%-90%) |
| person_native_language | 11 | 82% (52%-95%) | 73% (43%-90%) | 73% (43%-90%) |
| person_plays_instrument | 28 | 43% (27%-61%) | 46% (30%-64%) | 39% (24%-58%) |
| company_hq | 18 | 44% (25%-66%) | 33% (16%-56%) | 33% (16%-56%) |
| **name answers pooled** | 101 | 12% (7%-20%) | 8% (4%-15%) | 13% (8%-21%) |
| **category answers pooled** | 99 | 64% (54%-72%) | 64% (54%-72%) | 60% (50%-69%) |
