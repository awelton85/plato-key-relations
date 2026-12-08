# Phase 3: qwen -> llama: blank carrier and all-layer patches

Depth 0.35: patch layers 0..11 of llama (donor layers at the same relative depth). Placeholder subject: "Xyz".
Identity check (carrier's own keys put back at all 12 layers): 50/50 unchanged.

| condition | says X's object |
|---|---|
| real carrier, own key, 1 layer (phase 2) | 64.8% |
| real carrier, rotated key, 1 layer (phase 2) | 58.4% |
| real carrier, own key, all layers | 72.7% |
| real carrier, rotated key, all layers | 63.2% |
| blank carrier, no patch (chance) | 27.4% |
| blank, own key, 1 layer | 82.1% |
| blank, rotated key, 1 layer | 77.4% |
| blank, own key, all layers | 85.7% |
| blank, rotated key, all layers | 78.2% |
| blank, unrelated rotated key, 1 layer | 3.4% |
| blank, unrelated rotated key, all layers | 1.6% |

Unrelated key produced its own fact's answer: 1 layer 76.7%, all layers 81.8%.

| relation | n | R_self_1 | R_tr_1 | R_self_all | R_tr_all | B_self_1 | B_tr_1 | B_self_all | B_tr_all | B_ctl_all |
|---|---|---|---|---|---|---|---|---|---|---|
| company_ceo | 30 | 43% | 20% | 40% | 20% | 47% | 30% | 57% | 37% | 0% |
| company_hq | 112 | 53% | 38% | 64% | 41% | 79% | 63% | 80% | 64% | 0% |
| landmark_in_country | 206 | 61% | 49% | 68% | 58% | 85% | 82% | 87% | 84% | 0% |
| landmark_on_continent | 264 | 66% | 64% | 84% | 78% | 97% | 96% | 97% | 95% | 2% |
| person_father | 74 | 15% | 5% | 35% | 9% | 14% | 8% | 50% | 12% | 0% |
| person_mother | 39 | 10% | 8% | 33% | 15% | 26% | 15% | 46% | 21% | 0% |
| person_native_language | 254 | 80% | 80% | 81% | 78% | 96% | 96% | 98% | 97% | 3% |
| person_occupation | 116 | 88% | 78% | 92% | 84% | 93% | 89% | 97% | 91% | 3% |
| person_plays_instrument | 82 | 89% | 76% | 94% | 74% | 91% | 79% | 96% | 80% | 7% |
| person_plays_position_in_sport | 169 | 89% | 86% | 95% | 92% | 98% | 93% | 99% | 92% | 2% |
| person_plays_pro_sport | 82 | 95% | 95% | 93% | 93% | 99% | 100% | 100% | 100% | 1% |
| product_by_company | 105 | 45% | 43% | 60% | 47% | 85% | 79% | 89% | 82% | 1% |
| star_constellation | 90 | 3% | 0% | 4% | 4% | 24% | 19% | 14% | 14% | 1% |
| (all low-n relations pooled) | 95 | 74% | 58% | 74% | 58% | 75% | 66% | 85% | 67% | 0% |

Dark facts (qwen knows, llama doesn't; n=321), blank carrier: rotated key 1 layer 41.4%, all layers 42.1%, unrelated key all layers 2.5%.
| relation | n | 1 layer | all layers | control |
|---|---|---|---|---|
| company_ceo | 18 | 6% | 28% | 0% |
| company_hq | 18 | 44% | 44% | 0% |
| landmark_in_country | 13 | 46% | 46% | 0% |
| landmark_on_continent | 20 | 90% | 90% | 10% |
| person_father | 34 | 15% | 9% | 0% |
| person_mother | 49 | 16% | 8% | 0% |
| person_native_language | 11 | 82% | 82% | 0% |
| person_occupation | 42 | 76% | 81% | 10% |
| person_plays_instrument | 28 | 39% | 43% | 4% |
| person_plays_position_in_sport | 46 | 46% | 46% | 2% |
| product_by_company | 16 | 44% | 38% | 0% |
