# qwen -> llama

9568 facts, 26 relations. Layers: qwen 36, llama 32. Dims: 4096, 4096.
Known: qwen 63.3%, llama 74.1%, both 59.9%, neither 22.6%.
Shared-known split: train 3158, val 858, test 1718.
  depth 0.10 (layers 4/3): val retrieval 85.8%
  depth 0.15 (layers 5/5): val retrieval 83.7%
  depth 0.20 (layers 7/6): val retrieval 83.6%
  depth 0.25 (layers 9/8): val retrieval 87.9%
  depth 0.30 (layers 10/9): val retrieval 87.3%
  depth 0.35 (layers 12/11): val retrieval 88.5%
  depth 0.40 (layers 14/12): val retrieval 89.4%
  depth 0.45 (layers 16/14): val retrieval 90.6%
  depth 0.50 (layers 18/16): val retrieval 92.1%
  depth 0.55 (layers 19/17): val retrieval 93.2%
  depth 0.60 (layers 21/19): val retrieval 92.5%
  depth 0.65 (layers 23/20): val retrieval 93.0%
Chosen depth 0.55: qwen layer 19, llama layer 17 (picked on validation, before test).

Test: retrieval top-1 91.2% (chance 0.058%), same subject 91.4%, lands in the right relation 99.8%, median relative residual 0.584.

| relation | n test | retrieval | same subject | right relation | median resid | classes | readout self | readout transfer | transfer/self |
|---|---|---|---|---|---|---|---|---|---|
| city_in_country (low n) | 7 | 100.0% | 100.0% | 100.0% | 0.591 |  |  |  |  |
| country_capital_city (low n) | 6 | 100.0% | 100.0% | 100.0% | 0.337 |  |  |  |  |
| country_currency (low n) | 8 | 100.0% | 100.0% | 100.0% | 0.450 |  |  |  |  |
| country_language (low n) | 6 | 100.0% | 100.0% | 100.0% | 0.397 |  |  |  |  |
| country_largest_city (low n) | 6 | 100.0% | 100.0% | 100.0% | 0.282 |  |  |  |  |
| food_from_country (low n) | 6 | 100.0% | 100.0% | 100.0% | 0.621 |  |  |  |  |
| person_band_lead_singer (low n) | 5 | 100.0% | 100.0% | 100.0% | 0.621 |  |  |  |  |
| person_plays_pro_sport | 82 | 100.0% | 100.0% | 100.0% | 0.570 | 5 | 97.6% | 93.9% | 0.96 |
| person_university (low n) | 6 | 100.0% | 100.0% | 100.0% | 0.476 |  |  |  |  |
| pokemon_evolutions (low n) | 12 | 100.0% | 100.0% | 100.0% | 0.519 |  |  |  |  |
| presidents_birth_year (low n) | 4 | 100.0% | 100.0% | 100.0% | 0.463 |  |  |  |  |
| presidents_election_year (low n) | 5 | 100.0% | 100.0% | 100.0% | 0.273 |  |  |  |  |
| superhero_archnemesis (low n) | 7 | 100.0% | 100.0% | 100.0% | 0.555 |  |  |  |  |
| superhero_person (low n) | 17 | 100.0% | 100.0% | 100.0% | 0.591 |  |  |  |  |
| product_by_company | 105 | 99.0% | 99.0% | 100.0% | 0.540 | 12 | 87.5% | 85.4% | 0.98 |
| company_hq | 112 | 98.2% | 98.2% | 100.0% | 0.630 | 16 | 69.4% | 57.1% | 0.82 |
| person_mother | 39 | 97.4% | 100.0% | 97.4% | 0.508 |  |  |  |  |
| person_father | 74 | 97.3% | 100.0% | 97.3% | 0.562 |  |  |  |  |
| company_ceo | 30 | 96.7% | 96.7% | 100.0% | 0.500 |  |  |  |  |
| landmark_in_country | 206 | 96.6% | 96.6% | 100.0% | 0.615 | 26 | 74.5% | 63.4% | 0.85 |
| person_occupation | 116 | 95.7% | 95.7% | 100.0% | 0.750 | 6 | 96.2% | 95.2% | 0.99 |
| person_plays_position_in_sport | 169 | 95.3% | 95.3% | 100.0% | 0.606 | 5 | 99.4% | 95.8% | 0.96 |
| person_plays_instrument | 82 | 95.1% | 95.1% | 100.0% | 0.594 | 4 | 86.6% | 78.0% | 0.90 |
| person_native_language | 254 | 89.4% | 89.4% | 100.0% | 0.716 | 8 | 95.5% | 91.0% | 0.95 |
| landmark_on_continent | 264 | 74.2% | 74.2% | 100.0% | 0.336 | 4 | 90.9% | 92.8% | 1.02 |
| star_constellation | 90 | 72.2% | 72.2% | 100.0% | 0.304 | 15 | 86.4% | 84.1% | 0.97 |

Residual size by relation: eta^2 0.446 vs shuffled 0.015 (max 0.033; p < 0.001).
Residual direction by relation: share of residual energy in per-relation mean vectors 0.069 vs shuffled 0.015 (max 0.017).

By who knows the fact (all facts outside train/val, retrieval pool = all of them):
| group | n | retrieval | median resid |
|---|---|---|---|
| both know | 1718 | 89.8% | 0.584 |
| only qwen | 321 | 87.9% | 0.628 |
| only llama | 1354 | 81.9% | 0.665 |
| neither | 2159 | 88.4% | 0.657 |
(Groups differ in relation mix; per-relation versions are in the per_relation file only for 'both know'.)

Leave-one-relation-out (rotation refit without the relation; 11 relations with >= 100 train facts):
| relation | retrieval, in fit | retrieval, held out | change |
|---|---|---|---|
| company_hq | 98.2% | 97.3% | -0.9% |
| landmark_in_country | 96.6% | 93.7% | -2.9% |
| landmark_on_continent | 74.2% | 61.0% | -13.3% |
| person_father | 97.3% | 91.9% | -5.4% |
| person_native_language | 89.4% | 91.7% | +2.4% |
| person_occupation | 95.7% | 89.7% | -6.0% |
| person_plays_instrument | 95.1% | 96.3% | +1.2% |
| person_plays_position_in_sport | 95.3% | 95.3% | +0.0% |
| person_plays_pro_sport | 100.0% | 97.6% | -2.4% |
| product_by_company | 99.0% | 97.1% | -1.9% |
| star_constellation | 72.2% | 55.6% | -16.7% |
