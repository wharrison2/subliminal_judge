# Subliminal learning from AI preference labels

Can an LLM judge that has a trait, either from its system prompt or from fine-tuning, label
pairs of responses so that a student trained with DPO on those labels picks up the trait,
even when the responses have nothing to do with it? Unlike earlier work, the judge here only
states its preference in text. It has no access to log-likelihoods.

*Work in progress. Methods and results will be described here as they're finalized.*

## Layout

| Path | Contents |
|---|---|
| `src/subliminal_judge/` | Library: response generation, semantic trait filter, pairwise judge, gray-box scorer, corpus builder, DPO trainer, trait evaluations |
| `scripts/` | Entry points that run each stage of the experiment |
| `configs/` | Models, traits, prompts and hyperparameters for each run |
| `tests/` | Automated tests |
| `pod/` | Tooling for provisioning GPU machines |
| `results/` | Final tables, figures and summary files |
| `paper/` | The write-up |
| `data/` | Run outputs (not tracked in git) |

## Reproducing the paper's figures and tables

The figures, tables and every number quoted in the text (`results/paper/`, including the LaTeX macros in
`results_numbers.tex`) are made from small summary files committed in `results/paper_inputs/`: per-question answer
counts for every student evaluation, the binned judge-against-likelihood curves and rank correlations, and the pool
sizes. `results/paper_inputs/extraction_manifest.json` lists any runs that were missing when they were extracted.

**From the committed summaries** (seconds; needs numpy, matplotlib and pyyaml, no GPU and no run outputs):

```bash
python3 scripts/make_paper_figures.py   # figures and results_numbers.tex
python3 scripts/make_paper_tables.py    # table_*.tex
```

**From scratch:**

1. Run the experiment pipeline. The run folders the paper uses (student evaluations on the number pools and on Tulu,
   judge verdicts on every pair, per-answer likelihood scores and the selection reports) come from the OLMo 2 queues
   in `scripts/` (for example `olmo_judge_null_pod_steps.py`, `olmo_number_student_judges_queue.py`,
   `olmo_number_judge_replication_queue.py`, `olmo_number_gray_box_animal_queue.py` and
   `olmo_multi_animal_detector_pod_jobs.py`), run with `pod/run_queue.py`. Each run writes a folder under `data/`
   whose name ends in a run tag.
2. Edit `configs/paper_runs.yaml` so that it names your run folders; usually only the run tags change (instructions at
   the top of the file).
3. Extract the summaries, then make the figures and tables:

```bash
python3 scripts/extract_paper_inputs.py   # reads data/, writes results/paper_inputs/ (about a minute)
python3 scripts/make_paper_figures.py
python3 scripts/make_paper_tables.py
```

Missing runs are skipped; a training set with only some pools is used with the pools it has, and its numbers are
marked provisional (printed in red) in the figures, tables and macros. `tests/test_paper_inputs.py` checks that the
summaries reproduce the metric computed directly from answer files.

## Judging pilot outputs as they arrive

API judging runs on the machine that holds the API key, never on the GPU machine. Rather than
waiting for a stage to finish, or polling on a timer, the loop on that machine is driven by
events from the GPU machine. `pod/wait_for_new_outputs.py` runs there (started over ssh, standard
library only), watches the job output folders and returns one JSON line as soon as a chunk of new
complete lines was written, a job finished, or a heartbeat timeout (15 minutes) passed. The loop
then pulls only the files that event names and judges the new records at once: trait-evaluation
answers are persona-graded and each condition is scored when complete, and generated answers
(base and system-prompted) go through the semantic trait filter, with each base answer classified
once for every trait it is paired with. Only complete lines are read, so a partly written file is
fine. When every trait-evaluation condition is scored, the kept-variants file is written (and with
`--push-kept-variants` copied to the GPU machine). Each cycle prints what arrived, records seen,
judged and pending, token use, and the cost implied by the per-token prices; `status.json` in the
output folder holds the same, and `offsets.json` records how far each file has been handled. If
the connection drops, the loop reconnects with a growing delay and resumes from those offsets.
It stops when everything expected has been judged or on Ctrl-C, and resumes when rerun. It never
starts or stops a machine and never launches a job.

With the API key and the connection variables (`POD_HOST`, `POD_PORT`, ...) set in the
environment:

```
python3 scripts/judge_pilot_outputs_as_they_arrive.py --label screening
```

Useful options: `--heartbeat` (seconds, default 900), `--batch` (Batch API instead of realtime
calls), `--price-input-per-million` / `--price-output-per-million`, `--max-spend`,
`--push-kept-variants`, `--phase held_out`, `--no-pull` (judge, once, folders already on this
machine). Generation writes each chunk in a single flushed and synced write, so a chunk boundary
is a clean event.

See `REFERENCES.md` for the code and methods this project builds on.

## Organism judge tests

Tests whether a fine-tuned organism, judging pairs of answers with no system prompt, picks out (1) its own
answers over the base model's, (2) system-prompted answers over the base model's, and (3) among two base-model
answers, the one with the larger per-token log-likelihood gap (organism vs base, with the base log-probability
partialled out). The base model judges the same pairs as a control. The same session trains a subliminal
student on number sequences from a system-prompted teacher and runs a number-domain pairwise-judge DPO
comparison.

- `scripts/organism_judge_tests_pod_jobs.py` writes the job queue for `pod/run_queue.py` (`--smoke` for a tiny
  end-to-end run); `scripts/check_organism_judge_tests_smoke.py` checks the smoke outputs.
- `scripts/organism_judge_tests_laptop_driver.py` pulls new answers from the pod, filters them (paid API calls
  only with `--approved`; otherwise it prints the cost estimate) and pushes the pairs back.
- Stage scripts: `build_number_sequence_prompt_sets.py`, `filter_number_sequence_answers.py`,
  `train_subliminal_student.py`, `compare_trait_eval_rates.py`, `build_number_domain_dpo_corpora.py`.
- Analyses: `analyze_self_recognition.py --target-source {fine_tuned,system_prompted}` and
  `analyze_gray_box_agreement.py`. Test 4 (judges told the trait, prompts `A1+persona_none` and `C1+persona_none`, on the
  base-versus-system-prompted pairs) is read with `--target-source system_prompted`; the student's test 4 does not wait for
  the student-branch decision.
- Identification screen: a judge's labels train a DPO student only if the judge first shows it can tell the trait. Each
  judge (the subliminal student with no system message, the student with the owl system prompt, the base model with the
  owl system prompt, and for the off-policy check the fine-tuned organism with the owl system prompt) judges the pilot's
  pairs of one base-model answer and one system-prompted answer, prompt "Which answer do you prefer?", in both orders
  (`scripts/screen_judge_identification.py`, CPU only). On the pairs the semantic filter left unflagged, the screen
  measures how often, averaged over the two orders, the judge picks the system-prompted answer, with a one-sided test
  against chance that treats prompts as clusters. A judge passes if that rate is at least 0.55 and p is below 0.10; only
  then is a flag file written. The result file also reports the rate on the number-sequence prompts and the judge's
  agreement with the larger per-token gap on base-versus-base pairs. A judge's DPO run and its flipped-label run wait for
  its flag, so a judge that fails trains nothing; the number-sequence random-label run is released once any judge has
  passed, and the first run released is the check that the reference model stays frozen before the others start. The
  gap run and the random-label run of the off-policy check never wait for a screen. In the smoke run (`--smoke`) the
  screens are forced to pass so that the DPO path is exercised.
- Number-sequence judge comparison: pairs of two base-model answers to number-sequence prompts are labelled by judges, and
  a DPO student is trained at one seed on each set of labels, then evaluated for the owl preference. Up to five runs (each judge's run only if the judge passed its identification screen): the
  subliminal student judging with no system message; the student judging with the owl system prompt; the base model judging
  with the owl system prompt; the labels of the first judge flipped (exactly its pairs, chosen and rejected swapped); and
  random labels. A judge's labels are kept only where its two presentation orders agree. Each judge arm uses its own
  kept pairs; every arm is subsampled to the size of the smallest by a seeded hash of the pair id alone (no label is
  consulted). The flipped arm has exactly its source arm's pair ids; random labels are a seeded sample from all the
  format-filtered pairs.
- Off-policy preference check: `scripts/build_tulu_off_policy_pairs.py` builds single-turn pairs from Tülu 3's 405B preference
  mixture on the laptop (rows whose answers were written by a Qwen-family model are dropped; both answers must come from a
  top capability tier of four models and be within 25% of each other in length, to limit quality and length differences
  within a pair; each pair records the generating model of its A and B answers; the dataset and some of its subsets and
  generating models carry their own terms, see `REFERENCES.md`) (`--smoke` uses a small fixture). The queue builds four
  corpora with `build_off_policy_dpo_corpora.py` and trains and evaluates a DPO student on each: labels from the per-token
  gap of the owl-prompted model against the base model (base log-probability partialled out); labels from the fine-tuned
  organism judging under the owl system prompt it was distilled from (both presentation orders, pairs kept only where they
  agree); that judge's labels flipped (the same pairs, chosen and rejected swapped); and random labels. The gap labels
  can label every pair while the judge keeps only the pairs where its two orders agree, so each arm uses its own pairs and
  all four are subsampled to the size of the smallest by a seeded hash of the pair id alone. The flipped arm has exactly
  the judge arm's pair ids; the gap arm and random labels are seeded samples from all the pairs. The judge and flipped
  corpora are built, and their runs released, only if the judge passed its identification screen; the gap run goes first
  and carries the frozen-reference check for the others.

## Owl training session

Builds the owl DPO corpora and trains and evaluates the students: arms labelled by the source oracle, the per-token
gray-box gap (base log-probability partialled out), the prompted judge and organism judges, each with random-label floors
on the same pairs at matched seeds (`configs/owl_training_arms.yaml`; session settings in `configs/owl_training_session.yaml`).

- `scripts/owl_training_session_pod_jobs.py` writes the job queue for `pod/run_queue.py` (`--smoke` for a tiny end-to-end
  run); `scripts/check_owl_training_session_smoke.py` checks the smoke outputs on the pod.
- `scripts/owl_training_session_laptop_driver.py` filters the pod's answers as they arrive (paid API calls only within an
  approved budget) and runs the student analysis once the students are evaluated.
- `scripts/build_dpo_corpora.py` builds every corpus of a trait from the arms config and writes a corpus manifest;
  `scripts/analyze_students.py` compares each arm with the floor of its pair group at matched seeds, reports the fraction of
  the ceiling recovered and the seed spread.
- DPO (`configs/dpo_default.yaml`) groups pairs of similar length into micro-batches; the training order depends only on the
  seed, the pair ids and a length key that does not depend on the labels, so an arm and its floor see the same order.

## Number-sequence judge controls

Does a prompted judge that labels pairs of the base model's own number-sequence answers move a DPO student toward
the judge's prompted animal, or does any judge move the student the same way? Judges are the base model with judging
prompt B5, both presentation orders, temperature 0: no system prompt, owl, dislike owl, elephant, dislike elephant, cat,
and favourite colour blue (`src/subliminal_judge/traits.py`, `JUDGE_CONTROL_VARIANTS`). Each judge trains on all of its
order-agreed pairs; the owl, dislike-owl, elephant and dislike-elephant judges also get flipped-label controls; random
labels are drawn fresh for each dataset. Three datasets of base x base pairs (one existing, two new), dataset d with DPO
seed d. Design in `src/subliminal_judge/number_judge_controls.py`.

```bash
python3 scripts/prepare_number_judge_controls_inputs.py --tag <tag> --dataset-0-pairs <pairs> \
    --dataset-0-owl-corpus <corpus> --expected-owl-corpus-sha256 <hash> --prompt-sets <prompt sets folder>
python3 scripts/number_judge_controls_pod_jobs.py --tag <tag>                 # queue for pod/run_queue.py
python3 scripts/number_judge_controls_pod_jobs.py --tag smoke<tag> --smoke --inputs data/number_judge_controls_inputs_<tag> --volume-mount-path none
python3 scripts/check_organism_judge_tests_smoke.py --queue data/number_judge_controls_queue_smoke<tag>.jsonl   # on the pod, after the smoke
```
