# Phase 2: llama -> qwen (rotated donor key patched into the recipient)

Depth 0.35 (donor layer 11, recipient layer 12), chosen on validation: 0.15 40.3%, 0.25 56.6%, 0.35 62.5%, 0.45 58.1%, 0.55 48.4%
Identity check (own key put back): 50/50 outputs unchanged; sweep 50/50.

| condition | says X's object | keeps carrier's object | n |
|---|---|---|---|
| base | 0.2% | 99.6% | 1718 |
| self | 66.9% | 22.8% | 1718 |
| transfer | 61.1% | 24.8% | 1718 |
| control | 1.7% | 20.6% | 1718 |

transfer/self = 0.91 (paper, median over 20 pairs: 41% / 55% = 0.75). Control (chance floor) 1.7%.
Control facts' own objects came out 66.2% of the time (the rotated key carried Z's answer instead).

| relation | n | self | transfer | control | transfer/self | (transfer-control)/(self-control) |
|---|---|---|---|---|---|---|
| person_plays_instrument | 82 | 82.9% | 87.8% | 3.7% | 1.06 | 1.06 |
| person_plays_position_in_sport | 169 | 88.2% | 90.5% | 1.2% | 1.03 | 1.03 |
| country_capital_city (low n) | 6 | 100.0% | 100.0% | 0.0% | 1.00 | 1.00 |
| country_language (low n) | 6 | 83.3% | 83.3% | 0.0% | 1.00 | 1.00 |
| country_largest_city (low n) | 6 | 100.0% | 100.0% | 0.0% | 1.00 | 1.00 |
| presidents_birth_year (low n) | 4 | 100.0% | 100.0% | 0.0% | 1.00 | 1.00 |
| landmark_on_continent | 264 | 78.4% | 77.7% | 1.5% | 0.99 | 0.99 |
| person_plays_pro_sport | 82 | 98.8% | 97.6% | 1.2% | 0.99 | 0.99 |
| person_occupation | 116 | 85.3% | 82.8% | 12.9% | 0.97 | 0.96 |
| person_native_language | 254 | 61.4% | 59.4% | 0.4% | 0.97 | 0.97 |
| landmark_in_country | 206 | 66.5% | 59.7% | 0.0% | 0.90 | 0.90 |
| country_currency (low n) | 8 | 100.0% | 87.5% | 0.0% | 0.88 | 0.88 |
| product_by_company | 105 | 57.1% | 48.6% | 1.0% | 0.85 | 0.85 |
| person_band_lead_singer (low n) | 5 | 80.0% | 60.0% | 0.0% | 0.75 | 0.75 |
| company_hq | 112 | 57.1% | 41.1% | 1.8% | 0.72 | 0.71 |
| food_from_country (low n) | 6 | 100.0% | 66.7% | 0.0% | 0.67 | 0.67 |
| star_constellation | 90 | 8.9% | 5.6% | 0.0% | 0.62 | 0.62 |
| presidents_election_year (low n) | 5 | 100.0% | 60.0% | 0.0% | 0.60 | 0.60 |
| city_in_country (low n) | 7 | 100.0% | 57.1% | 0.0% | 0.57 | 0.57 |
| superhero_archnemesis (low n) | 7 | 85.7% | 42.9% | 0.0% | 0.50 | 0.50 |
| superhero_person (low n) | 17 | 88.2% | 41.2% | 0.0% | 0.47 | 0.47 |
| person_father | 74 | 24.3% | 9.5% | 0.0% | 0.39 | 0.39 |
| company_ceo | 30 | 40.0% | 13.3% | 0.0% | 0.33 | 0.33 |
| person_university (low n) | 6 | 66.7% | 16.7% | 0.0% | 0.25 | 0.25 |
| person_mother | 39 | 23.1% | 5.1% | 0.0% | 0.22 | 0.22 |
| pokemon_evolutions (low n) | 12 | 41.7% | 8.3% | 0.0% | 0.20 | 0.20 |

Dark facts (llama knows, qwen does not; n=600): qwen says the right object with the rotated llama key 27.0%, control 0.7%.
(Paper: rotated donor keys recovered 18% of a recipient's dark memories, no control above 1.1%.)
| relation | n | dark transfer | dark control |
|---|---|---|---|
| company_ceo | 24 | 0.0% | 0.0% |
| company_hq | 59 | 35.6% | 0.0% |
| landmark_in_country | 28 | 25.0% | 0.0% |
| person_father | 117 | 1.7% | 0.0% |
| person_mother | 117 | 1.7% | 0.0% |
| person_native_language | 14 | 71.4% | 0.0% |
| person_occupation | 51 | 39.2% | 3.9% |
| person_plays_instrument | 45 | 73.3% | 4.4% |
| person_plays_position_in_sport | 90 | 55.6% | 0.0% |
| person_plays_pro_sport | 14 | 57.1% | 0.0% |
| product_by_company | 10 | 20.0% | 0.0% |
