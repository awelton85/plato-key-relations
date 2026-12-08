# Phase 7: qwen -> llama: multiple choice (10 candidates: the true answer + other answers of the same relation)

Blank carrier, last subject token patched at layers 0..11, rotation fitted on the phase-5 pool. Cells: top-1 accuracy (95% interval), mean rank of the true answer (1 = best).

Shared-known facts (test + validation):

| relation | n | chance | blank (no patch) | self | rot | control |
|---|---|---|---|---|---|---|
| person_father | 111 | 10% | 14% (9%-22%), rank 3.8 | 99% (95%-100%), rank 1.0 | 95% (89%-97%), rank 1.1 | 14% (9%-22%), rank 4.2 |
| person_mother | 58 | 10% | 21% (12%-33%), rank 4.3 | 95% (86%-98%), rank 1.1 | 95% (86%-98%), rank 1.1 | 7% (3%-16%), rank 4.7 |
| company_ceo | 45 | 10% | 22% (13%-36%), rank 3.4 | 89% (77%-95%), rank 1.3 | 89% (77%-95%), rank 1.3 | 20% (11%-34%), rank 4.1 |
| person_occupation | 174 | 10% | 81% (75%-86%), rank 1.6 | 99% (97%-100%), rank 1.0 | 98% (95%-99%), rank 1.0 | 76% (69%-82%), rank 1.7 |
| person_native_language | 381 | 10% | 55% (50%-60%), rank 1.9 | 99% (97%-99%), rank 1.0 | 99% (98%-100%), rank 1.0 | 41% (37%-46%), rank 2.1 |
| person_plays_instrument | 123 | 17% | 36% (28%-45%), rank 2.3 | 96% (91%-98%), rank 1.1 | 81% (74%-87%), rank 1.3 | 25% (18%-34%), rank 2.4 |
| company_hq | 168 | 10% | 38% (31%-46%), rank 3.2 | 95% (90%-97%), rank 1.1 | 93% (89%-96%), rank 1.1 | 28% (22%-35%), rank 3.8 |
| **name answers pooled** | 214 | 10% | 18% (13%-23%), rank 3.8 | 96% (92%-98%), rank 1.1 | 93% (89%-96%), rank 1.1 | 14% (10%-19%), rank 4.3 |
| **category answers pooled** | 846 | 11% | 54% (51%-58%), rank 2.1 | 98% (96%-98%), rank 1.1 | 95% (94%-97%), rank 1.1 | 43% (40%-47%), rank 2.4 |

Dark facts (donor knows, recipient doesn't):

| relation | n | chance | blank (no patch) | rot | control |
|---|---|---|---|---|---|
| person_father | 34 | 10% | 9% (3%-23%), rank 4.4 | 91% (77%-97%), rank 1.2 | 12% (5%-27%), rank 4.4 |
| person_mother | 49 | 10% | 20% (11%-34%), rank 3.9 | 92% (81%-97%), rank 1.1 | 18% (10%-31%), rank 4.3 |
| company_ceo | 18 | 10% | 22% (9%-45%), rank 4.2 | 72% (49%-88%), rank 1.8 | 11% (3%-33%), rank 3.8 |
| person_occupation | 42 | 10% | 86% (72%-93%), rank 1.5 | 95% (84%-99%), rank 1.0 | 69% (54%-81%), rank 1.7 |
| person_native_language | 11 | 10% | 36% (15%-65%), rank 3.1 | 91% (62%-98%), rank 1.1 | 27% (10%-57%), rank 3.5 |
| person_plays_instrument | 28 | 17% | 29% (15%-47%), rank 2.5 | 43% (27%-61%), rank 2.2 | 14% (6%-31%), rank 2.6 |
| company_hq | 18 | 10% | 28% (12%-51%), rank 2.6 | 83% (61%-94%), rank 1.2 | 28% (12%-51%), rank 3.1 |
| **name answers pooled** | 101 | 10% | 17% (11%-25%), rank 4.1 | 88% (80%-93%), rank 1.3 | 15% (9%-23%), rank 4.2 |
| **category answers pooled** | 99 | 12% | 54% (44%-63%), rank 2.2 | 78% (69%-85%), rank 1.4 | 41% (32%-51%), rank 2.4 |
