# plato-key-relations

Started 2026-12-04. Design and predictions below were written before any data existed.

## Question
Plato's Key (Hazy Research, Nov 25 2026) found that one rotation plus one global scale, fit in closed form, carries fact keys (the hidden state at a subject's last token) from one LLM into another: median 41% transfer vs 55% for the recipient's own keys, across 20 pairs of 12 base models. It gave no per-relation breakdown. **Are the facts that fail to transfer spread evenly, or clustered in particular kinds of knowledge?** Secondary: does the shared frame reach relations it was never fit on, and do facts only one model knows transfer worse (the "dark memory" angle)?

## Setup
- Models: Meta-Llama-3.1-8B (base) and Qwen3-8B-Base, both Q8_0 GGUF (mradermacher), 4096 dims each. Different families, labs and training data.
- Facts: the 26 factual relations from Hernandez et al. 2023 ("Linearity of Relation Decoding", github.com/evandez/relations, MIT). 9,568 facts after taking each relation's first 3 samples as fixed 3-shot demonstrations. `build_facts.py` makes `facts.tsv` and `texts_extract.txt`.
- Known check: greedy 12-token completion of each 3-shot prompt via llama-server (Vulkan build in C:\Claude\bigmodel). Correct if the first line starts with the object (articles and trailing punctuation ignored). `known_check.py`.
- Keys: probe-extract (C:\Claude\probe, llama.cpp Vulkan, commit f6d944f) records the residual stream after every layer; the key is the last subject token, with the 3-shot prompt as context.

## Analysis (fixed in advance; `analyze.py`)
1. Fit set: facts both models know. Split per relation 55/15/30 train/val/test, train capped at 5,000.
2. Map: center each model, orthogonal Procrustes rotation plus one global scale, fit on train.
3. Layer: the same relative depth in both models, swept 0.10 to 0.65; chosen by validation retrieval, then frozen before test.
4. Per relation, on test:
   - retrieval top-1: is the rotated donor key's nearest recipient key (cosine, all test facts pooled) the same fact? Also same subject and right relation.
   - relative residual: |rotated A - B|^2 / |B - mean|^2.
   - object readout (relations with recurring objects): nearest class centroid built from the recipient's own train keys; self = recipient's test keys, transfer = rotated donor keys. transfer/self is the closest analogue to the paper's 41/55.
5. Clustering: eta^2 of log residual by relation vs 1,000 label shuffles; share of residual energy in per-relation mean residual vectors (systematic per-relation bias) vs shuffles.
6. Known status: retrieval and residual for both-know / only-A / only-B / neither.
7. Leave-one-relation-out for relations with >= 100 train facts.
Run both directions (llama -> qwen and qwen -> llama).

## Important difference from the paper
This first pass does not put rotated keys into the recipient and check its output. probe-extract can only read activations. So it measures whether fact identity and object information survive the rotation, not whether the recipient then *uses* them. A true swap needs an inject mode (overwrite l_out at the subject token in the eval callback, then read the next-token prediction). That is phase 2, a lab copy of probe-extract, if phase 1 is interesting.

## Claude's predictions (2026-12-04, before data)
- P1: Residuals cluster by relation: eta^2 well above every shuffle. ~80%.
- P2: The per-relation mean residual vectors carry a clearly non-trivial share of residual energy (a systematic per-relation offset, not just more noise). ~60%.
- P3: Readout transfer/self is highest for low-cardinality categorical relations (continent, sport, instrument, native language) and lowest where the object is arbitrary and name-like (company_ceo, superhero_person, product_by_company). ~70%.
- P4: Retrieval is worst for person_father and person_mother (many obscure people, near-identical prompts). ~65%.
- P5: Facts only one model knows have larger residuals than facts both know, within relation. ~70%. (Paper: rotated donor keys recover 18% of a recipient's dark memories, so some survive.)
- P6: Held-out relations lose little retrieval (median drop under 5 points): the frame is general, not relation-specific. ~60%.
- P7: Best depth lands around 0.2 to 0.4, matching the paper's 22-38% peak. ~70%.

## Anthony's predictions (gut, if he wants to add them)
- P1: I expect residuals to show clear clustering in certain types of knowledge. ~70%

## Status
2026-12-04: models downloaded (hashes verified). Anthony ran run_all.ps1 on the workstation. Phase 1 done ~18:00 Central. numpy lives in C:\Claude\claude_lab\.venv.

## Phase 1 results (2026-12-04; full tables in results/)
Known (3-shot greedy, strict match): Llama 74.1%, Qwen 63.3%, both 59.9%. Qwen knows far fewer parents (mother 18%, father 28.5% vs Llama 37%, 53%).
Fit on 3,158 shared-known facts; test 1,718.

- Subject matching: rotated donor key's nearest recipient key is the same fact 91.0% (Llama->Qwen) and 91.2% (Qwen->Llama); chance 0.06%. Misses land in the right relation 99.7%+ of the time.
- Object readout (recipient's own class centroids): transfer/self 0.95-1.05 for most relations Llama->Qwen; 0.82-1.02 Qwen->Llama, lowest for the highest-cardinality relations (company_hq 16 classes 0.82, landmark_in_country 26 classes 0.85). Object information survives the rotation almost fully at this level of test.
- Failures cluster hard: star_constellation (55.6% / 72.2%) and landmark_on_continent (75.0% / 74.2%) are 21% of test facts but hold about 2/3 of all matching misses (106/155 and 93/151). Third: person_native_language (92%/89%).
- Paradox: those two relations have the LOWEST relative residuals (0.30-0.38 vs 0.58-0.80 elsewhere) yet the worst matching. Low residual + bad matching = crowded neighbourhoods: the subjects are obscure look-alike names (Arabic star names: Alphecca, Zubenelgenubi, Gacrux; Antarctic features: Rutgers Glacier, Teres Ridge, Mobiloil Inlet). Both models "know" continents (95%+) because "Antarctica" is guessable from "Glacier", not because they know the subject. Hypothesis, not yet checked against the actual confusions.
- Matching does not depend on knowing the fact: "neither knows" facts match 89.5%/88.4%, the same as "both know" (89.6%/89.8%); "only Llama knows" is lowest (82.6%/81.9%) but the groups differ in relation mix. So matching measures shared encoding of *which thing this is*, not of the fact.
- Layer sweep: depth 0.10 (layers 3-4) already matches 93.4% / 85.8%, with a dip at 0.15-0.20 and a second rise to the chosen 0.45 / 0.55. Early-layer matching is probably largely token/spelling identity.

Predictions scored:
- Anthony P1 (clear clustering in certain types of knowledge, ~70%): CONFIRMED on both counts: residual size clusters by relation (eta^2 ~0.43-0.45), and matching failures concentrate in two relations holding ~2/3 of misses. Same confound caveat as Claude's P1.
- P1 residuals cluster by relation: CONFIRMED (eta^2 0.426 / 0.446 vs shuffled max 0.030 / 0.033). Caveat: one template per relation, so relation and prompt wording are confounded.
- P2 systematic per-relation offsets carry a clearly non-trivial share: WEAK. Above shuffle (0.032 / 0.069 vs 0.015) but only 3-7% of residual energy; most error is per-fact, not a shared offset.
- P3 readout best for categorical, worst for name-like: UNTESTABLE as designed (name-like relations have too many objects for centroid readout). Among testable ones, the highest-cardinality relations transferred worst Qwen->Llama, not in the other direction.
- P4 parents worst: WRONG. Parents matched 97-100%. Worst were stars and continents.
- P5 only-one-knows has larger residuals: PARTLY. Larger than both-know, but neither-knows is also larger; confounded by relation mix.
- P6 held-out relations lose little (median drop < 5 points): CONFIRMED (median -3.4 / -2.4). Exceptions are the crowded relations: star_constellation -14.4 / -16.7, landmark_on_continent -6.8 / -13.3.
- P7 best depth 0.2-0.4: WRONG (0.45 and 0.55, and 0.10 nearly as good). Different measure from the paper's (matching vs the recipient using the key).

What this does and doesn't show: two independently trained models encode subject identity in a shared frame that a rotation recovers ~91% of the time, and that frame generalizes to relations it never saw. Where it fails, it fails in specific places (obscure look-alike names), not evenly. It does NOT yet show the recipient can *use* the rotated key (the paper's 41% vs 55% test). That needs phase 2 (inject mode).

Next:
1. Check the star/continent confusions directly (which subjects get swapped; do confused pairs share tokens?).
2. Token-identity control: how much of deep-layer matching survives when subjects that share their last token are excluded?
3. Phase 2 inject mode (lab copy of probe-extract).


## Phase 2 design (written 2026-12-04, before any phase-2 data)
Tool: phase2\key-swap.cpp (Claude's lab copy built from probe-extract; same pinned llama.cpp source, read-only). It overwrites the recipient's residual stream ("l_out-N") at one token in the prompt pass, then generates greedily (8 tokens, stops at newline). It refuses to continue if a patch is applied anything other than exactly once.
Per target fact X (shared-known, test split): carrier = a different fact of the same relation from the fit set with a different object (same 3-shot prefix). Patch at the carrier's last subject token, recipient layer lb:
- base: no patch (recipient should keep the carrier's answer)
- self: recipient's own key for X (paper's self-swap analogue)
- transfer: donor key for X, rotated + scaled (refit at the patch layer pair)
- control: rotated donor key for a third fact Z with a different object (how often X's object appears by chance)
- identity: recipient's own key for the carrier put back (must leave output unchanged; checks the patching itself)
Depth: swept 0.15-0.55 on ~300 validation facts (transfer success), best one frozen for test.
Dark facts: up to 600 the donor knows and the recipient does not; transfer and control only.
Score: completion starts with X's object (same scorer as known_check). Main number: transfer/self, plus (transfer-control)/(self-control) per relation.

Claude's phase-2 predictions:
- Q1 identity check passes (>= 90% unchanged): 85%. If it fails, nothing else counts.
- Q2 self-swap success 40-75%: 65%.
- Q3 overall transfer/self between 0.5 and 0.9 (paper median 0.75): 65%.
- Q4 star_constellation is among the 3 worst relations by transfer/self (relations with n >= 20), carrying phase 1's crowding into actual use: 50%.
- Q5 dark facts: transfer recovers more than 5% while control stays under 2%: 55%.
- Q6 chosen patch depth 0.25-0.35, earlier than phase 1's matching peak: 55%.

Anthony's phase-2 predictions (gut):
(none yet)

## Phase 2 results (2026-12-04, run ~18:31-19:05 Central; tables in results/*_phase2.md)
Patch depth chosen on validation: 0.35 in both directions (Llama layer 11, Qwen layer 12). Sweep fell off sharply late: Qwen->Llama at 0.45 26%, at 0.55 0.3% (by then the answer has apparently already been moved off the subject token).
Identity check: 50/50 unchanged in every run. Base (no patch): carrier's own answer kept 99.6%. So the patching is clean.

| | Llama -> Qwen | Qwen -> Llama |
|---|---|---|
| self-swap (recipient's own key for X) | 66.9% | 64.8% |
| transfer (donor key, rotated) | 61.1% | 58.4% |
| control (rotated key of an unrelated fact) | 1.7% | 1.5% |
| transfer/self | 0.91 | 0.90 |
| control key produced ITS OWN fact's answer | 66.2% | 63.6% |
| dark facts recovered (donor knows, recipient doesn't) | 27.0% (n=600), control 0.7% | 29.6% (n=321), control 1.6% |
Paper (median of 20 pairs): self 55%, transfer 41% (0.75); dark 18%. Not directly comparable (3-shot prompts, same-relation carriers, shared-known facts only, different models), but the same shape.

Where it works and where it doesn't (n >= 20):
- Category answers transfer almost perfectly: instruments, sports, positions, continents, native language, occupation: transfer/self 0.85-1.06 both ways.
- Specific-name answers fail, and fail even for self-swap: fathers self 24% / 15%, mothers 23% / 10%, CEOs 40% / 43%, transfer/self 0.22-0.46. Star constellations: self 8.9% / 3.3%. The single last-token key at layer ~11 does not carry these facts on its own, even within one model; the carrier's other subject tokens and lower layers still say "carrier".
- Dark facts split the same way: instruments 73% / 50%, native language 71% / 46%, positions 56% / 41%, occupation 39% / 74%; fathers and mothers 2-12%, CEOs 0-11%.
- Phase 1's worst matcher, landmarks by continent (75% matching), transferred nearly perfectly in use (0.99 / 0.97). Likely reason (unchecked): its matching misses landed on look-alike Antarctic features that share the answer "Antarctica", so a wrong neighbour still gives the right continent.

So the clustering question has two answers. Matching (phase 1) fails on crowded look-alike names. Use (phase 2) fails on answers that are specific names rather than categories, and that failure is in the single-token transplant itself (self-swap fails too), not in the rotation. Where the transplant works at all, the rotation costs almost nothing (about 0.9-1.0 of self).

Phase-2 predictions scored:
- Q1 identity check passes: CONFIRMED (50/50 everywhere).
- Q2 self-swap 40-75%: CONFIRMED (66.9 / 64.8).
- Q3 transfer/self 0.5-0.9: WRONG, narrowly: 0.91 / 0.90, at or above the top of the band. The rotation loses less than I expected.
- Q4 stars among 3 worst transfer/self: PARTLY. Worst Qwen->Llama (0.00), 4th worst Llama->Qwen (0.62); but self-swap is near zero for stars, so the ratio barely means anything there.
- Q5 dark facts > 5% with control < 2%: CONFIRMED (27.0 / 29.6 vs 0.7 / 1.6).
- Q6 depth 0.25-0.35: CONFIRMED (0.35 both; matches the paper's 22-38%).
- Phase-1 P3 (categorical best, name-like worst), untestable in phase 1: SUPPORTED by phase 2. Phase-1 P4 (parents worst): wrong for matching, right for use.

Next ideas:
1. Patch every subject token (not just the last), or the last token across several layers, to see whether the name-answer facts transfer when the whole subject is swapped. Tests whether the failure is "one token is not enough" rather than "names are stored differently".
2. Check the continent misses directly: do the wrong neighbours share the answer?

## Phase 3 design (written 2026-12-04 ~19:20, before any phase-3 data)
Question: phase 2's name-type facts (parents, CEOs, constellations) failed even for self-swap. Is that because (1) the carrier's other subject tokens still say "carrier", or (2) one layer is not enough?
A literal whole-name swap across models is impossible (Llama and Qwen cut names into different pieces), so the two suspects are tested separately:
- blank carrier: the carrier's subject is replaced by the placeholder "Xyz", so nothing competes with the patch;
- all layers: the last subject token is patched at every layer 0..lb, each with its own rotation (donor layer at the same relative depth).
Tool: phase3\key-swap.cpp (v2: several layer/key pairs per job; still refuses to run if the patch count is wrong). Depth lb from phase 2 (0.35).
Conditions: real carrier all-layers (self, transfer); blank carrier no patch (chance), 1 layer (self, transfer, control), all layers (self, transfer, control); phase 2's real-carrier 1-layer numbers reused for the same facts. Dark facts: blank carrier, transfer 1 layer and all layers, control all layers. Identity: carrier's own keys put back at all layers.

Claude's phase-3 predictions:
- H1 identity check passes at all layers: 85%.
- H2 the blank carrier alone (1 layer) at least doubles self-swap for parents and CEOs: 60%. (Suspect 1 is the main cause.)
- H3 all layers on the real carrier helps name facts less than the blank carrier does: 55%.
- H4 blank + all layers gets self-swap for parents and CEOs above 60%: 55%.
- H5 for name facts, transfer falls further behind self as more layers are patched (transfer/self under 0.7 for parents and CEOs at blank + all layers): 50%.
- H6 dark name-type facts (parents, CEOs) recovered above 10% with blank + all layers: 45%.
- H7 star constellations, blank + all layers self-swap above 30%: 40%.
Risk to note: the placeholder itself may bias answers (e.g. "Xyz's father is named" may pull toward a default name). The blank no-patch baseline measures that.

Anthony's phase-3 predictions (gut):
(none yet)

## Phase 3 results (2026-12-04, finished ~20:50 Central; tables in results/*_phase3.md)
Identity check: 50/50 unchanged at all 13 / 12 layers. Unrelated rotated keys (control) gave X's answer only 1.3-3.4%, and gave their OWN fact's answer 77-84%. Blank carrier with no patch said X's object 25-27% (default guesses for "Xyz" in category relations), but any patch overrides that, so the control is the real floor.

| X's answer comes out | Llama -> Qwen | Qwen -> Llama |
|---|---|---|
| real carrier, own key, 1 layer (phase 2) | 66.9% | 64.8% |
| real carrier, rotated, 1 layer (phase 2) | 61.1% | 58.4% |
| real carrier, own key, all layers | 73.5% | 72.7% |
| real carrier, rotated, all layers | 65.6% | 63.2% |
| blank carrier, own key, 1 layer | 84.7% | 82.1% |
| blank carrier, rotated, 1 layer | 78.3% | 77.4% |
| blank carrier, own key, all layers | 86.6% | 85.7% |
| blank carrier, rotated, all layers | 78.9% | 78.2% |
| dark facts, blank, rotated, 1 / all layers | 31.3% / 33.5% (control 0.5%) | 41.4% / 42.1% (control 2.5%) |

Overall: removing the competing name is the big lever (+17-18 points); extra layers add a little for self and almost nothing for transfer. Transfer/self stays ~0.9 throughout.

Name-type facts, the point of phase 3 (self = own key; tr = rotated):
- Star constellations: the competing name was the bottleneck. Self 9% / 3% -> blank 1 layer 41% / 24%. Extra layers on the real carrier did nothing (7% / 4%).
- Parents: the layers were the bottleneck, not the competing name. Blank 1 layer: no change (fathers 23% / 14%, about the same as phase 2). All layers on the real carrier: fathers 46% / 35%, mothers 46% / 33%. Blank + all layers: fathers 47% / 50%, mothers 59% / 46%.
- CEOs: both helped (self 40% -> blank 67%, or all layers 60%, Llama->Qwen).
- But transfer stays far behind self for name facts even when self works: blank + all layers, fathers self 47% / 50% vs transfer 14% / 12%; mothers 59% / 46% vs 26% / 21%; CEOs 67% / 57% vs 30% / 37%. Category relations stay at 0.9-1.0.
- Dark name facts stay near zero Llama->Qwen (CEO 0%, father 5%, mother 2%); Qwen->Llama 9-28% on small n.

Reading (interpretation, not tested): the rotated key carries "which person" well enough to pick them out of a lineup (phase 1 matching 97-100% for parents) but not finely enough for the recipient to recall that person's father's name. Coarse category information survives the rotation; the fine detail a specific-name answer needs mostly does not. Two candidate reasons: (a) one global rotation fit mostly on category facts leaves person-specific directions poorly fitted; (b) name answers lean on each model's own vocabulary pieces, which a rotation cannot map. Test for (a): fit the rotation only on person facts and rerun parents.

Phase-3 predictions scored:
- H1 identity passes at all layers: CONFIRMED.
- H2 blank alone at least doubles self-swap for parents and CEOs: WRONG for parents (no change), right for CEOs one way (40 -> 67), not the other (43 -> 47). Stars were the big blank-carrier winner, which I hadn't predicted.
- H3 all layers on the real carrier helps name facts less than blank does: MIXED, and that is the finding. True for stars and roughly for CEOs; wrong for parents, where layers were the fix.
- H4 blank + all layers self-swap above 60% for parents and CEOs: WRONG (46-59%, except CEOs Llama->Qwen at 67%).
- H5 transfer/self under 0.7 for parents and CEOs at blank + all layers: CONFIRMED (0.24-0.65).
- H6 dark parents/CEOs above 10%: MOSTLY WRONG Llama->Qwen (0-5%); Qwen->Llama 9-28% on small samples.
- H7 stars blank + all layers self above 30%: SPLIT (46% Llama->Qwen, 14% Qwen->Llama).

Next:
1. Person-only rotation fit, rerun parents and CEOs (tests reading (a)).
2. Check the continent matching misses (still open from phase 2).
3. Update the two-maps-one-turn video's last scene if it is produced after tonight.

## Phase 4 design (written 2026-12-04 ~21:05, before any phase-4 data)
Question: is the low transfer of name answers (parents, CEOs) caused by the one global rotation being fitted mostly on category facts (reading (a))?
Setup: phase 3's best condition (blank "Xyz" carrier, last subject token patched at layers 0..lb). Four keys per fact: self (ceiling); global rotation (= phase 3); typed rotation fitted only on fit-set facts with the same kind of subject (person_* relations for people, company_* for companies); random rotation fitted on a random fit-set sample of the same size as typed (separates "more specific" from "less data").
Relations: father, mother, CEO (name answers); occupation, native language, instrument, company HQ (category answers). Facts: test + validation (validation only ever picked the depth) plus dark facts. 95% Wilson intervals reported; CEOs and mothers have small n.
Caveat: the company fit set is small (a few hundred facts in 4,096 dimensions), so both typed and random company rotations will be weak; only their comparison means anything.
Tool: phase-3 key-swap v2, unchanged. Scripts: phase4\phase4.py, phase4\run_phase4.ps1.

Claude's phase-4 predictions:
- J1 identity check passes: 90%.
- J2 typed (person) rotation raises father+mother transfer by at least 10 points over global: 35%.
- J3 if typed beats global for parents, it also beats the same-size random fit (specificity, not just less data): 60% conditional on J2.
- J4 category answers with person subjects change by less than 5 points between global and typed: 60%.
- J5 company typed and random fits both do worse than global for CEOs and HQ (too little data): 75%.
My overall lean is that reading (b), name answers depend on each model's own vocabulary, explains more than (a). So I expect phase 4 to show little gain.

## Phase 4 results (2026-12-04, finished ~22:00 Central; tables in results/*_phase4.md)
Identity 30/30 both ways. Fit sizes: global 3,158; person-typed 1,519 and same-size random 1,519; company-typed 263 and same-size random 263.

Name answers pooled (father, mother, CEO; n=214), transfer rate:
| | self | global | typed | random same size |
|---|---|---|---|---|
| Llama -> Qwen | 58% | 21% | 16% | 7% |
| Qwen -> Llama | 51% | 23% | 19% | 16% |
Category answers pooled (n=846): global 87% / 87%, typed 84% / 84%, random 82% / 83%.
Dark name facts stay at 2-13% whatever the fit; dark category facts 49-64%.

Reading:
- Reading (a), "the rotation was fitted on the wrong kind of facts": REJECTED. Fitting on people only made name transfer worse, not better.
- Same-kind data beats random data of the same size (16 vs 7, 19 vs 16), so specificity helps a little, but quantity matters more: halving the fit set from 3,158 to 1,519 random facts cut Llama->Qwen name transfer from 21% to 7%. Categories barely notice (87 -> 82).
- New reading (c): the fit is data-starved. 3,158 pairs in 4,096 dimensions is underdetermined. Coarse category directions are well pinned down anyway; the fine directions a specific name needs are not. This predicts that name transfer keeps rising with more fit data, while categories stay flat.
- Reading (b), vocabulary, is not tested by this and is still open.

Phase-4 predictions scored:
- J1 identity passes: CONFIRMED.
- J2 typed rotation lifts parents by 10+ points: WRONG (it fell 3-5 points).
- J3 (conditional on J2): not applicable.
- J4 person-subject category answers move less than 5 points global vs typed: CONFIRMED (0-3 points).
- J5 small company fits do worse than global for CEOs and HQ: CONFIRMED.
- My lean toward (b) over (a): half right. (a) is out, but the data points at (c), not (b).

Next (phase 5): grow the fit set. Matching works whether or not a model knows the fact (phase 1), so every non-held-out fact can be a fitting pair, about 7,000 instead of 3,158, finally more pairs than dimensions. Sweep fit size (about 1,000 / 2,000 / 3,158 / 5,000 / 7,000) and draw the curve for name answers vs category answers. Then the multiple-choice test for reading (b).

## Phase 5 design (written 2026-12-04 ~22:15, before any phase-5 data)
Question: is the rotation data-starved (reading (c))? Fit pool = every fact not evaluated here and whose subject is not in any evaluated fact (known or not; phase 1 showed matching does not need knowledge). Nested random subsets of 1,000 / 2,000 / 3,158 / 5,000 / whole pool (about 7,000). Evaluation as phase 4 (7 target relations, test + validation, plus dark facts), blank carrier, all layers 0..lb. Self once; rotated key once per fit size. Curve data written to results/*_phase5_curve.json.
Note: the 3,158 point here is not the same set as phase 2-4's "global" fit (that used only shared-known facts and allowed subject overlap), so compare within this curve, not across phases.

Claude's phase-5 predictions:
- K1 name-answer transfer rises with fit size and at the full pool beats 30% pooled, both directions: 50%.
- K2 category answers move less than 5 points between 3,158 and the full pool: 70%.
- K3 at 1,000 pairs, name answers under 10% pooled: 70%.
- K4 dark name facts above 10% at the full pool, Llama -> Qwen: 25%.
- K5 name transfer is still rising at the last step (5,000 -> full pool), i.e. not yet saturated: 55%.

## Phase 5 results (2026-12-04, finished ~23:30 Central; tables in results/*_phase5.md, curve data *_phase5_curve.json)
Fit pools: 7,110 (Llama->Qwen) and 8,066 (Qwen->Llama) facts. Identity 30/30 and 29/30 (one flip; keys are stored at f16, so a near-tie greedy token can flip; earlier runs were all clean).

| pairs | 1,000 | 2,000 | 3,158 | 5,000 | all |
|---|---|---|---|---|---|
| names, Llama->Qwen (self 58%) | 7% | 13% | 16% | 17% | 18% |
| names, Qwen->Llama (self 51%) | 15% | 22% | 26% | 29% | 27% |
| categories, Llama->Qwen (self 90%) | 85% | 86% | 88% | 88% | 88% |
| categories, Qwen->Llama (self 94%) | 85% | 87% | 87% | 88% | 89% |
Dark name facts stay at 2-4% Llama->Qwen and 12-17% Qwen->Llama at every size; dark category facts creep up (45 -> 54%, 62 -> 63%).

Reading:
- Reading (c) is half right. Below about 3,000 pairs the fit IS starved for names (that is what phase 4's halving showed). Above it, names plateau at about a third to a half of self, even with more pairs than dimensions. So the remaining gap is not a data problem.
- What is left: the fine detail behind specific names is not related between the two models by a rotation plus one scale. Either it is related by a less rigid map (different stretch in different directions; surveying analogy: Helmert -> affine / rubber-sheeting), or it is not linearly shared at all (vocabulary, reading (b)).

Phase-5 predictions scored:
- K1 names rise and pass 30% at the full pool, both ways: WRONG (rise yes; plateau at 18% / 27%).
- K2 categories move < 5 points from 3,158 to full: CONFIRMED (0 / 2 points).
- K3 names under 10% at 1,000 pairs: SPLIT (7% / 15%).
- K4 dark name facts > 10% Llama->Qwen at full: WRONG (3%).
- K5 still rising at the last step: WRONG (flat).

Next:
1. Phase 6, non-rigid map: replace the rotation with a full linear map (ridge regression, 7-8k pairs; regularization picked on held-out pool facts by retrieval) and with a low-rank correction on top of the rotation. If names jump toward self, the shapes differ by stretch/shear in fine directions; if they don't, the name detail isn't linearly shared.
2. Multiple-choice test for reading (b).

## Phase 6 design (written 2026-12-04 ~23:50, before any phase-6 data)
Question: is the name gap a rigid-map problem? Same pool, evaluation, carrier and patching as phase 5's full pool. Maps per layer: rot (Procrustes + scale); ridge (full linear map with bias; strength chosen from 1e-4..1 x mean eigenvalue on 10% of the pool held out, by held-out residual at the patch layer, then refit on the whole pool); ridge_norm (ridge prediction rescaled to typical key size, in case ridge's shrink toward the mean hurts). Prep also prints held-out matching and residual for rot vs ridge, split name vs category relations.

Claude's phase-6 predictions:
- L1 ridge has a lower held-out residual than rotation at the patch layer: 85% (it has far more freedom).
- L2 ridge (or ridge_norm) raises pooled name transfer by at least 10 points over rot in both directions: 35%.
- L3 ridge changes category transfer by less than 5 points: 60%.
- L4 ridge_norm beats plain ridge on names: 50%.
- L5 dark name facts stay under 10% Llama->Qwen whatever the map: 75%.
Lean: names stay well below self even with a flexible map, pointing at reading (b) and the multiple-choice test.

## Phase 6 results (2026-12-05 ~00:20 Central; tables in results/*_phase6.md)
Incident: phase6.py's score step still wrote to results/*_phase5.md and *_phase5_curve.json (a filename replace in my script generator missed), overwriting phase 5's tables. Restored 2026-12-05 from Claude's staged copies of the originals; phase 6's tables moved to *_phase6.md / *_phase6_curve.json; phase6.py fixed. Raw outputs in phase5/ and phase6/ were never touched.
Identity 30/30 and 29/30 (same single f16 near-tie as phase 5). Ridge strength chose 1.0 in both directions, the top of the grid: the best strength may be higher still.

Held-out check before any model run (patch layer): relative residual rotation 0.68 -> ridge 0.49 (Llama->Qwen), 0.67 -> 0.48 (Qwen->Llama). Matching on held-out name-answer facts 98-99% either way.

| transfer | self | rot | ridge | ridge_norm |
|---|---|---|---|---|
| names, Llama->Qwen | 58% | 18% | 20% | 21% |
| names, Qwen->Llama | 51% | 27% | 29% | 31% |
| categories, Llama->Qwen | 90% | 88% | 88% | 89% |
| categories, Qwen->Llama | 94% | 89% | 89% | 88% |
Dark names unchanged (3% / 14-17%). Dark categories Llama->Qwen got worse with ridge (54% -> 44%).

Reading:
- The flexible map puts donor keys about 30% closer to the recipient's real keys, yet name transfer moves 2-4 points (inside the noise). So geometric closeness is not what limits names, and "warped shapes" (rigid vs affine) is not the answer either.
- What now fits every phase: answers that NEIGHBOURS SHARE transfer; answers unique to each key don't. Category relations: nearby keys mostly have the same answer (many musicians play guitar; every Antarctic glacier is on Antarctica), so an approximate key still lands on the right answer (that is also why phase 1's continent mismatches did no harm in phase 2). Name relations: every person has a different father, so recall needs the key to be nearly exact; "close" retrieves someone's father, not this person's. A rotated key is close (matching 98-99%) but not exact (residual ~0.45 even for names). Like a hash lookup: near is not good enough.
- This is an interpretation. Testable directly: per fact, measure how many of its nearest recipient-space neighbours share its answer (answer homogeneity), and check whether that predicts transfer success better than relation type does.

Phase-6 predictions scored:
- L1 ridge lower held-out residual: CONFIRMED (0.68 -> 0.49).
- L2 ridge lifts names 10+ points both ways: WRONG (+2-4).
- L3 categories change < 5 points: CONFIRMED.
- L4 ridge_norm beats ridge on names: INCONCLUSIVE (+1-2, inside noise).
- L5 dark names < 10% Llama->Qwen: CONFIRMED (3%).

Next:
1. Answer-homogeneity analysis (offline, numpy only, uses existing outputs): does local neighbour agreement predict per-fact transfer success across phases 3-6?
2. Multiple-choice test (needs a scoring mode in key-swap): does the rotated key rank the right name above decoys even when free generation fails?

## Phase 7 design: multiple choice (written 2026-12-05 ~00:55, before any phase-7 data)
Question (reading (b), vocabulary): when the recipient can't SAY the right name from a rotated key, does it still PREFER the right name among options? If yes, the identity/fact information arrived and the failure is in producing the exact name; if no, the information itself didn't arrive.
Tool: phase7\key-swap.cpp (v3 = v2 + multiple-choice mode: total log-prob of each candidate continuation after the patched prompt; the cache is rolled back between candidates; refuses to continue if rollback fails).
Setup: phase 5 full-pool rotation, blank "Xyz" carrier, all layers 0..lb. 10 candidates per fact: the true object + 9 other objects of the same relation (seed 7, fixed before data). Conditions: blank (no patch: the model's prior preference), self, rot, control (rotated key of an unrelated fact). Dark facts: blank, rot, control. Top-1 accuracy and mean rank.
Rules fixed now: no snapping, no tuning after results, no changing the candidate format (" <object>.") or ranking rule (total log-prob).

Claude's phase-7 predictions:
- M1 rot top-1 for name answers clearly above blank and control (> 2x the larger of the two), both directions: 80%.
- M2 rot top-1 for name answers at least 2x its free-generation rate (phase 5: 18% / 27%): 65%.
- M3 the gap between self and rot is smaller in multiple choice than in free generation (rot/self ratio higher than phase 5's ~0.3-0.5): 70%.
- M4 dark name facts: rot top-1 above 20% (chance 10%) Llama->Qwen, where free generation got 3%: 45%.
- M5 blank (no patch) is near chance (within 5 points) for name answers: 60%. Popular names may get a bump.
If M1-M3 hold, reading (b) is strongly supported: the knowledge crossed; the exact spelling didn't.

## Phase 7 sneak peek (Llama->Qwen only, 2026-12-05 ~01:55) and phase 7b design
Llama->Qwen, top-1 of 10: name answers self 97%, rot 91%, blank 17%, control 18% (free generation was 18%). Dark name facts rot 65% (control 9%, blank 11%), where free generation got 3%. Categories rot 96%.
Confound checked: fathers often share the subject's surname. Split by shared word: dark fathers 80% without a shared word, 75% with; dark CEOs (never share) 65%. Surname overlap is not driving it.
Open question this raises: "dark" was defined by FREE RECALL failing. Recognizing the right name among 10 is easier than recalling it, for models as for people. So the 65% may be the recipient's own latent recognition, switched on once the rotated key tells it WHO the subject is, rather than the donor's knowledge arriving. Phase 7b (designed now, before data): dark facts scored with the recipient's own key, same candidates in the same order (seed 7 reproduced; verified on synthetic data). Script phase7\phase7b.py, run_phase7b.ps1.
Predictions for 7b:
- N1 dark name facts, recipient's own key: top-1 at least 40% (recognition beats recall): 70%.
- N2 rot beats self on dark name facts by more than 10 points (some donor knowledge genuinely arrives): 40%.
Reading by outcome: self far below rot -> donor knowledge transferred; self close to rot -> the key mainly carried identity and the recipient recognized the answer itself.

## Phase 7 + 7b results (2026-12-05 ~02:25; tables in results/*_phase7.md, *_phase7b_darkself.md)
Top-1 of 10 (chance 10%):
| | Llama->Qwen | Qwen->Llama |
|---|---|---|
| names, shared: self / rot / blank / control | 97 / 91 / 17 / 18 | 96 / 93 / 18 / 14 |
| categories, shared: self / rot / blank / control | 96 / 96 / 55 / 46 | 98 / 95 / 54 / 43 |
| DARK names: recipient's own key / rot / blank / control | 79 / 65 / 11 / 9 | 92 / 88 / 17 / 15 |
| DARK categories: recipient's own key / rot / blank / control | 52 / 80 / 37 / 29 | 69 / 78 / 54 / 41 |
Dark instruments Llama->Qwen: own key 24%, rotated Llama key 72%. Dark occupations: 51% vs 81%.

Reading (the night's main result):
- Names: the rotated key carries WHO, accurately enough to pick the right father/CEO out of 10 (91-93%), not accurately enough to recall the name freely (18-27%). "Dark" name facts were mostly not dark at all: the recipient RECOGNISES the right name with its own key 79-92% of the time though it couldn't recall it (a tip-of-the-tongue structure: known on sight, not on demand). The donor key adds nothing beyond identity for names (65 vs 79, 88 vs 92). So no name knowledge transferred; the donor key pointed the recipient at its own memory.
- Categories: genuine transfer. For facts the recipient doesn't know, the donor's rotated key beats the recipient's own key by 28 points (Llama->Qwen) and 9 points (Qwen->Llama); instruments 72 vs 24. Category attributes ride inside the key itself, in a direction both models share.
- Consistent with phases 1-6: category attributes are written INTO the subject key in a shared, roughly linear way (so they survive a rotation, and approximate keys still work); specific-name facts are stored elsewhere in each model and looked up BY the key, needing near-exact identity for recall but only approximate identity for recognition.
- Parallel to human memory: recognition far exceeding recall, the tip-of-the-tongue shape, shows up in the models too. Caveat: here recall failure is measured by one greedy attempt, not by a felt gap.

Phase-7 predictions: M1-M3 CONFIRMED both ways; M4 CONFIRMED (65%); M5 WRONG (blank names 17-18%, 7-8 points above chance, probably famous-name bias).
Phase-7b predictions: N1 CONFIRMED (79 / 92%); N2 WRONG for names (rot was below own key), though true for categories (+28 / +9).
Reading (b), vocabulary, is now unnecessary to explain names: the information that crosses is identity; the name itself never needed to cross.

Next ideas (not urgent): run the neighbour-agreement analysis (still useful to quantify why categories survive approximate keys); check whether the recognition-recall gap holds for the recipient's own keys on its own known facts.
