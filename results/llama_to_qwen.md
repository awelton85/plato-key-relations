# llama -> qwen

9568 facts, 26 relations. Layers: llama 32, qwen 36. Dims: 4096, 4096.
Known: llama 74.1%, qwen 63.3%, both 59.9%, neither 22.6%.
Shared-known split: train 3158, val 858, test 1718.
  depth 0.10 (layers 3/4): val retrieval 93.4%
  depth 0.15 (layers 5/5): val retrieval 84.0%
  depth 0.20 (layers 6/7): val retrieval 78.7%
  depth 0.25 (layers 8/9): val retrieval 83.2%
  depth 0.30 (layers 9/10): val retrieval 87.2%
  depth 0.35 (layers 11/12): val retrieval 90.6%
  depth 0.40 (layers 12/14): val retrieval 91.6%
  depth 0.45 (layers 14/16): val retrieval 93.9%
  depth 0.50 (layers 16/18): val retrieval 93.2%
  depth 0.55 (layers 17/19): val retrieval 93.4%
  depth 0.60 (layers 19/21): val retrieval 90.8%
  depth 0.65 (layers 20/23): val retrieval 92.4%
Chosen depth 0.45: llama layer 14, qwen layer 16 (picked on validation, before test).

Test: retrieval top-1 91.0% (chance 0.058%), same subject 91.1%, lands in the right relation 99.7%, median relative residual 0.620.

| relation | n test | retrieval | same subject | right relation | median resid | classes | readout self | readout transfer | transfer/self |
|---|---|---|---|---|---|---|---|---|---|
| city_in_country (low n) | 7 | 100.0% | 100.0% | 100.0% | 0.627 |  |  |  |  |
| company_ceo | 30 | 100.0% | 100.0% | 100.0% | 0.590 |  |  |  |  |
| country_capital_city (low n) | 6 | 100.0% | 100.0% | 100.0% | 0.353 |  |  |  |  |
| country_currency (low n) | 8 | 100.0% | 100.0% | 100.0% | 0.367 |  |  |  |  |
| country_language (low n) | 6 | 100.0% | 100.0% | 100.0% | 0.392 |  |  |  |  |
| country_largest_city (low n) | 6 | 100.0% | 100.0% | 100.0% | 0.260 |  |  |  |  |
| food_from_country (low n) | 6 | 100.0% | 100.0% | 100.0% | 0.692 |  |  |  |  |
| person_band_lead_singer (low n) | 5 | 100.0% | 100.0% | 100.0% | 0.685 |  |  |  |  |
| person_university (low n) | 6 | 100.0% | 100.0% | 100.0% | 0.447 |  |  |  |  |
| pokemon_evolutions (low n) | 12 | 100.0% | 100.0% | 100.0% | 0.558 |  |  |  |  |
| presidents_birth_year (low n) | 4 | 100.0% | 100.0% | 100.0% | 0.430 |  |  |  |  |
| presidents_election_year (low n) | 5 | 100.0% | 100.0% | 100.0% | 0.294 |  |  |  |  |
| superhero_archnemesis (low n) | 7 | 100.0% | 100.0% | 100.0% | 0.578 |  |  |  |  |
| superhero_person (low n) | 17 | 100.0% | 100.0% | 100.0% | 0.632 |  |  |  |  |
| company_hq | 112 | 99.1% | 99.1% | 100.0% | 0.659 | 16 | 65.3% | 67.3% | 1.03 |
| person_plays_instrument | 82 | 98.8% | 98.8% | 100.0% | 0.634 | 4 | 80.5% | 82.9% | 1.03 |
| person_plays_pro_sport | 82 | 98.8% | 98.8% | 98.8% | 0.604 | 5 | 92.7% | 87.8% | 0.95 |
| person_father | 74 | 98.6% | 100.0% | 98.6% | 0.574 |  |  |  |  |
| product_by_company | 105 | 98.1% | 98.1% | 100.0% | 0.586 | 12 | 87.5% | 83.3% | 0.95 |
| person_mother | 39 | 97.4% | 97.4% | 97.4% | 0.581 |  |  |  |  |
| person_occupation | 116 | 97.4% | 97.4% | 100.0% | 0.798 | 6 | 92.4% | 97.1% | 1.05 |
| landmark_in_country | 206 | 96.6% | 96.6% | 100.0% | 0.662 | 26 | 68.0% | 69.9% | 1.03 |
| person_plays_position_in_sport | 169 | 93.5% | 93.5% | 98.8% | 0.655 | 5 | 95.2% | 97.0% | 1.02 |
| person_native_language | 254 | 92.1% | 92.1% | 100.0% | 0.704 | 8 | 89.4% | 93.5% | 1.05 |
| landmark_on_continent | 264 | 75.0% | 75.0% | 100.0% | 0.377 | 4 | 93.9% | 93.9% | 1.00 |
| star_constellation | 90 | 55.6% | 55.6% | 100.0% | 0.344 | 15 | 90.9% | 88.6% | 0.97 |

Residual size by relation: eta^2 0.426 vs shuffled 0.015 (max 0.030; p < 0.001).
Residual direction by relation: share of residual energy in per-relation mean vectors 0.032 vs shuffled 0.015 (max 0.016).

By who knows the fact (all facts outside train/val, retrieval pool = all of them):
| group | n | retrieval | median resid |
|---|---|---|---|
| both know | 1718 | 89.6% | 0.620 |
| only llama | 1354 | 82.6% | 0.708 |
| only qwen | 321 | 94.1% | 0.676 |
| neither | 2159 | 89.5% | 0.692 |
(Groups differ in relation mix; per-relation versions are in the per_relation file only for 'both know'.)

Leave-one-relation-out (rotation refit without the relation; 11 relations with >= 100 train facts):
| relation | retrieval, in fit | retrieval, held out | change |
|---|---|---|---|
| company_hq | 99.1% | 95.5% | -3.6% |
| landmark_in_country | 96.6% | 93.2% | -3.4% |
| landmark_on_continent | 75.0% | 68.2% | -6.8% |
| person_father | 98.6% | 94.6% | -4.1% |
| person_native_language | 92.1% | 92.1% | +0.0% |
| person_occupation | 97.4% | 89.7% | -7.8% |
| person_plays_instrument | 98.8% | 98.8% | +0.0% |
| person_plays_position_in_sport | 93.5% | 94.7% | +1.2% |
| person_plays_pro_sport | 98.8% | 98.8% | +0.0% |
| product_by_company | 98.1% | 96.2% | -1.9% |
| star_constellation | 55.6% | 41.1% | -14.4% |
