# Phase 2: qwen -> llama (rotated donor key patched into the recipient)

Depth 0.35 (donor layer 12, recipient layer 11), chosen on validation: 0.15 42.5%, 0.25 51.2%, 0.35 56.9%, 0.45 26.2%, 0.55 0.3%
Identity check (own key put back): 50/50 outputs unchanged; sweep 50/50.

| condition | says X's object | keeps carrier's object | n |
|---|---|---|---|
| base | 0.0% | 99.6% | 1718 |
| self | 64.8% | 23.7% | 1718 |
| transfer | 58.4% | 27.8% | 1718 |
| control | 1.5% | 24.2% | 1718 |

transfer/self = 0.90 (paper, median over 20 pairs: 41% / 55% = 0.75). Control (chance floor) 1.5%.
Control facts' own objects came out 63.6% of the time (the rotated key carried Z's answer instead).

| relation | n | self | transfer | control | transfer/self | (transfer-control)/(self-control) |
|---|---|---|---|---|---|---|
| food_from_country (low n) | 6 | 66.7% | 83.3% | 0.0% | 1.25 | 1.25 |
| person_native_language | 254 | 79.9% | 80.3% | 2.0% | 1.00 | 1.01 |
| country_currency (low n) | 8 | 100.0% | 100.0% | 0.0% | 1.00 | 1.00 |
| country_language (low n) | 6 | 100.0% | 100.0% | 0.0% | 1.00 | 1.00 |
| country_largest_city (low n) | 6 | 100.0% | 100.0% | 0.0% | 1.00 | 1.00 |
| person_plays_pro_sport | 82 | 95.1% | 95.1% | 2.4% | 1.00 | 1.00 |
| presidents_election_year (low n) | 5 | 80.0% | 80.0% | 0.0% | 1.00 | 1.00 |
| person_plays_position_in_sport | 169 | 88.8% | 86.4% | 0.0% | 0.97 | 0.97 |
| landmark_on_continent | 264 | 65.9% | 63.6% | 1.5% | 0.97 | 0.96 |
| product_by_company | 105 | 44.8% | 42.9% | 0.0% | 0.96 | 0.96 |
| person_occupation | 116 | 87.9% | 77.6% | 5.2% | 0.88 | 0.88 |
| person_plays_instrument | 82 | 89.0% | 75.6% | 4.9% | 0.85 | 0.84 |
| country_capital_city (low n) | 6 | 100.0% | 83.3% | 0.0% | 0.83 | 0.83 |
| landmark_in_country | 206 | 61.2% | 48.5% | 0.0% | 0.79 | 0.79 |
| superhero_person (low n) | 17 | 82.4% | 64.7% | 0.0% | 0.79 | 0.79 |
| person_mother | 39 | 10.3% | 7.7% | 0.0% | 0.75 | 0.75 |
| company_hq | 112 | 52.7% | 37.5% | 2.7% | 0.71 | 0.70 |
| city_in_country (low n) | 7 | 100.0% | 57.1% | 0.0% | 0.57 | 0.57 |
| person_band_lead_singer (low n) | 5 | 80.0% | 40.0% | 0.0% | 0.50 | 0.50 |
| person_university (low n) | 6 | 33.3% | 16.7% | 0.0% | 0.50 | 0.50 |
| presidents_birth_year (low n) | 4 | 50.0% | 25.0% | 0.0% | 0.50 | 0.50 |
| company_ceo | 30 | 43.3% | 20.0% | 0.0% | 0.46 | 0.46 |
| superhero_archnemesis (low n) | 7 | 71.4% | 28.6% | 0.0% | 0.40 | 0.40 |
| person_father | 74 | 14.9% | 5.4% | 0.0% | 0.36 | 0.36 |
| pokemon_evolutions (low n) | 12 | 16.7% | 0.0% | 8.3% | 0.00 | -1.00 |
| star_constellation | 90 | 3.3% | 0.0% | 0.0% | 0.00 |  |

Dark facts (qwen knows, llama does not; n=321): llama says the right object with the rotated qwen key 29.6%, control 1.6%.
(Paper: rotated donor keys recovered 18% of a recipient's dark memories, no control above 1.1%.)
| relation | n | dark transfer | dark control |
|---|---|---|---|
| company_ceo | 18 | 11.1% | 0.0% |
| company_hq | 18 | 16.7% | 0.0% |
| landmark_in_country | 13 | 15.4% | 0.0% |
| landmark_on_continent | 20 | 25.0% | 0.0% |
| person_father | 34 | 11.8% | 0.0% |
| person_mother | 49 | 4.1% | 0.0% |
| person_native_language | 11 | 45.5% | 0.0% |
| person_occupation | 42 | 73.8% | 7.1% |
| person_plays_instrument | 28 | 50.0% | 7.1% |
| person_plays_position_in_sport | 46 | 41.3% | 0.0% |
| product_by_company | 16 | 12.5% | 0.0% |
