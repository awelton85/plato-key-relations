# Phase 3: llama -> qwen: blank carrier and all-layer patches

Depth 0.35: patch layers 0..12 of qwen (donor layers at the same relative depth). Placeholder subject: "Xyz".
Identity check (carrier's own keys put back at all 13 layers): 50/50 unchanged.

| condition | says X's object |
|---|---|
| real carrier, own key, 1 layer (phase 2) | 66.9% |
| real carrier, rotated key, 1 layer (phase 2) | 61.1% |
| real carrier, own key, all layers | 73.5% |
| real carrier, rotated key, all layers | 65.6% |
| blank carrier, no patch (chance) | 25.3% |
| blank, own key, 1 layer | 84.7% |
| blank, rotated key, 1 layer | 78.3% |
| blank, own key, all layers | 86.6% |
| blank, rotated key, all layers | 78.9% |
| blank, unrelated rotated key, 1 layer | 1.9% |
| blank, unrelated rotated key, all layers | 1.3% |

Unrelated key produced its own fact's answer: 1 layer 80.4%, all layers 84.3%.

| relation | n | R_self_1 | R_tr_1 | R_self_all | R_tr_all | B_self_1 | B_tr_1 | B_self_all | B_tr_all | B_ctl_all |
|---|---|---|---|---|---|---|---|---|---|---|
| company_ceo | 30 | 40% | 13% | 60% | 20% | 67% | 37% | 67% | 30% | 0% |
| company_hq | 112 | 57% | 41% | 66% | 38% | 75% | 59% | 73% | 59% | 2% |
| landmark_in_country | 206 | 67% | 60% | 75% | 66% | 87% | 79% | 87% | 80% | 1% |
| landmark_on_continent | 264 | 78% | 78% | 88% | 91% | 98% | 97% | 98% | 97% | 1% |
| person_father | 74 | 24% | 9% | 46% | 8% | 23% | 11% | 47% | 14% | 0% |
| person_mother | 39 | 23% | 5% | 46% | 13% | 41% | 21% | 59% | 26% | 0% |
| person_native_language | 254 | 61% | 59% | 65% | 64% | 98% | 97% | 97% | 96% | 2% |
| person_occupation | 116 | 85% | 83% | 87% | 83% | 93% | 90% | 95% | 91% | 3% |
| person_plays_instrument | 82 | 83% | 88% | 80% | 85% | 76% | 83% | 83% | 90% | 4% |
| person_plays_position_in_sport | 169 | 88% | 91% | 95% | 95% | 96% | 96% | 98% | 96% | 1% |
| person_plays_pro_sport | 82 | 99% | 98% | 98% | 96% | 100% | 98% | 100% | 98% | 1% |
| product_by_company | 105 | 57% | 49% | 64% | 59% | 84% | 78% | 84% | 78% | 1% |
| star_constellation | 90 | 9% | 6% | 7% | 4% | 41% | 33% | 46% | 34% | 1% |
| (all low-n relations pooled) | 95 | 85% | 57% | 91% | 61% | 95% | 64% | 95% | 64% | 0% |

Dark facts (llama knows, qwen doesn't; n=600), blank carrier: rotated key 1 layer 31.3%, all layers 33.5%, unrelated key all layers 0.5%.
| relation | n | 1 layer | all layers | control |
|---|---|---|---|---|
| company_ceo | 25 | 0% | 0% | 0% |
| company_hq | 51 | 43% | 43% | 0% |
| landmark_in_country | 29 | 45% | 52% | 0% |
| landmark_on_continent | 12 | 92% | 100% | 8% |
| person_father | 123 | 3% | 5% | 0% |
| person_mother | 101 | 1% | 2% | 0% |
| person_native_language | 23 | 96% | 87% | 0% |
| person_occupation | 43 | 47% | 44% | 2% |
| person_plays_instrument | 49 | 67% | 73% | 2% |
| person_plays_position_in_sport | 93 | 58% | 60% | 0% |
| product_by_company | 15 | 20% | 27% | 0% |
