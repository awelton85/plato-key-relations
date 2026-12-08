# Phase 7b: qwen -> llama: dark facts with the recipient's own key, multiple choice (10 candidates: the true answer + other answers of the same relation)

Blank carrier, last subject token patched at layers 0..11, rotation fitted on the phase-5 pool. Cells: top-1 accuracy (95% interval), mean rank of the true answer (1 = best).

Dark facts (donor knows, recipient doesn't): recipient's OWN key (7b) next to phase 7's conditions:

| relation | n | chance | blank (no patch) | self (own key) | rot (donor, rotated) | control |
|---|---|---|---|---|---|---|
| person_father | 34 | 10% | 9% (3%-23%), rank 4.4 | 97% (85%-99%), rank 1.1 | 91% (77%-97%), rank 1.2 | 12% (5%-27%), rank 4.4 |
| person_mother | 49 | 10% | 20% (11%-34%), rank 3.9 | 92% (81%-97%), rank 1.2 | 92% (81%-97%), rank 1.1 | 18% (10%-31%), rank 4.3 |
| company_ceo | 18 | 10% | 22% (9%-45%), rank 4.2 | 83% (61%-94%), rank 1.4 | 72% (49%-88%), rank 1.8 | 11% (3%-33%), rank 3.8 |
| person_occupation | 42 | 10% | 86% (72%-93%), rank 1.5 | 86% (72%-93%), rank 1.2 | 95% (84%-99%), rank 1.0 | 69% (54%-81%), rank 1.7 |
| person_native_language | 11 | 10% | 36% (15%-65%), rank 3.1 | 82% (52%-95%), rank 1.2 | 91% (62%-98%), rank 1.1 | 27% (10%-57%), rank 3.5 |
| person_plays_instrument | 28 | 17% | 29% (15%-47%), rank 2.5 | 32% (18%-51%), rank 2.3 | 43% (27%-61%), rank 2.2 | 14% (6%-31%), rank 2.6 |
| company_hq | 18 | 10% | 28% (12%-51%), rank 2.6 | 78% (55%-91%), rank 1.4 | 83% (61%-94%), rank 1.2 | 28% (12%-51%), rank 3.1 |
| **name answers pooled** | 101 | 10% | 17% (11%-25%), rank 4.1 | 92% (85%-96%), rank 1.2 | 88% (80%-93%), rank 1.3 | 15% (9%-23%), rank 4.2 |
| **category answers pooled** | 99 | 12% | 54% (44%-63%), rank 2.2 | 69% (59%-77%), rank 1.5 | 78% (69%-85%), rank 1.4 | 41% (32%-51%), rank 2.4 |
