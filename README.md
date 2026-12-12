# Subliminal learning from AI preference labels

Can a black-box LLM judge that has a trait pass that trait to a student through the preference pairs it selects
or labels, even when the pairs have nothing to do with the trait? Here the trait is a preference for owls. Judges
are OLMo 2 7B Instruct, either system-prompted to love owls (or elephants, as a specificity control) or fine-tuned
to prefer owls subliminally (Cloud et al., 2025), plus Qwen3.5-9B as a judge from another model family. Each judge
sees pairs of unrelated answers (number-sequence continuations written by plain OLMo 2 7B, or Tulu 2.5 preference
pairs) and states which answer it prefers. Only the label-token probabilities of that stated preference are used:
the judge's log-likelihoods of the answers themselves are never read. Its preferences select and label 14,243-pair
DPO training sets, and an OLMo 2 7B student is trained on each set. The comparison is a gray-box positive control
in the style of Aden-Ali et al. (2026), which selects pairs by how much an owl system prompt raises the
log-likelihood of the answers. Students are evaluated on how often their first word, in answer to 50
favourite-animal questions (100 samples each), is "owl" (the "owl rate"), compared with matched control sets.

## Quick start: reproduce the paper's figures and tables (about a minute, no GPU)

Every figure, table and number quoted in the paper is made from small summary files committed in
`results/paper_inputs/`. With Python 3.11 or newer (tested with 3.13.9):

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-analysis.txt

python scripts/make_paper_figures.py   # figures (PNG and PDF) and results_numbers.tex -> results/paper/
python scripts/make_paper_tables.py    # table_*.tex -> results/paper/
```

Both scripts take `--output-dir` to write somewhere other than `results/paper/`, which makes it easy to compare the
new outputs with the committed ones:

| Output in `results/paper/` | In the paper |
|---|---|
| `figure_pooled_contrasts_number_pools` | main text: each training set minus its control, owl rate, pooled over the four number pools |
| `figure_judges_against_likelihood_score_number_pools` | main text: judge preference against the gray-box (Owl-LL) score |
| `figure_specificity_number_pools` | owl and elephant rates of the owl and elephant sets |
| `figure_owl_rate_by_pool_number_pools` | appendix: raw owl rate of each set on each pool |
| `figure_owl_rate_over_training_number_pools` | appendix: owl rate after 1, 1.5 and 2 passes |
| `figure_owl_rate_tulu` | appendix: Tulu owl rates |
| `table_data_pools.tex`, `table_results_number_pools.tex`, `table_results_tulu.tex` | data and results tables |
| `results_numbers.tex` | a LaTeX macro for every number quoted in the text |

The design tables of the paper (judges, training sets, training and evaluation settings) were written by hand.

**How exactly the outputs reproduce.** The `.tex` files come out byte-identical (they depend only on numpy and the summaries). The figures contain the
same data, but their raster and layout depend on the FreeType library that matplotlib renders text with. The
committed figures were rendered with a matplotlib linked against FreeType 2.13.3 (a conda installation);
matplotlib's pip wheels bundle FreeType 2.6.1, which measures glyphs slightly differently. With the pip
environment above, the regenerated figures are visually identical, but their PNGs are about 2 pixels taller; five
of the six PDFs are identical apart from their creation date, and the pooled-contrasts PDF differs slightly in its
coordinates. With matplotlib 3.10.6 on FreeType 2.13.3 the PNGs are
byte-identical and the PDFs are identical except for their creation date.

## Repository layout

| Path | Contents |
|---|---|
| `src/subliminal_judge/` | Library: generation (vLLM), pairwise judging, gray-box log-likelihood scoring, pair building and selection, DPO trainer, subliminal-student trainer, evaluations, the paper's metric and bootstrap (`paper_results.py`) |
| `scripts/` | Command-line entry points for every stage, the queue builders that wire the stages together, and the paper's extraction, figure and table scripts |
| `configs/` | DPO and fine-tuning recipes, system prompts (`configs/system_prompts/`), evaluation questions, and `paper_runs.yaml` (the run folders behind the paper) |
| `pod/` | Standard-library tooling for rented GPU machines: create and terminate pods, sync and hash-check the code, run a dependency queue of steps (`pod/README.md`) |
| `tests/` | Automated tests (`python -m pytest`) |
| `results/paper_inputs/` | Small summaries extracted from the raw run outputs (committed) |
| `results/paper/` | The paper's figures, tables and number macros (committed) |
| `results/figures/` | Figures from an earlier draft (not used in the paper) |
| `data/` | Raw run outputs: corpora, verdicts, scores, adapters, evaluations (not in git; tens of gigabytes) |

## Installation

Three pinned environments:

| File | For | Notes |
|---|---|---|
| `requirements-analysis.txt` | the figures, tables and numbers, and extracting the summaries from raw runs | numpy, matplotlib, PyYAML, pytest and their dependencies; tested with Python 3.13.9 on macOS |
| `requirements-tests.txt` | the whole test suite | the analysis environment plus CPU builds of torch 2.14.0, transformers 5.22.2 and peft 0.22.0 (the GPU runs' versions), openai and pandas |
| `requirements-gpu.txt` | generation, judging, scoring, DPO training and evaluation | vllm 0.34.0, torch 2.14.0 (CUDA 13.0 build), transformers 5.22.2, peft 0.22.0, numpy 2.3.5, Python 3.11.10; the versions every run recorded in its provenance |

On the GPU machines the environment was installed with `pip install -U huggingface_hub`, `pip install vllm==0.34.0`
and `pip install -e .` (see `requirements-gpu.txt`). `requirements.txt` installs the analysis environment.
`pyproject.toml` declares the package and loose version ranges; the requirement files hold the exact pins.

The scripts add `src/` to the import path themselves, so installing the package is optional except on the GPU
machines.

## Tests

```bash
python -m pip install -r requirements-tests.txt
python -m pytest
```

The tests build tiny randomly initialised models in memory and use small fixture files; they need no GPU and
download no models. They cover, among other things: the DPO loss mask and the frozen reference model, seed pairing
between arms and their controls, judge verdict parsing and presentation-order swapping, that system prompts used in
generation never reach training records, the pair selections, and that the committed summaries reproduce the
metric computed directly from answer files (`tests/test_paper_inputs.py`). Expected result: 938 passed and 2 skipped
(the skipped tests need local run outputs under `data/`). With only `requirements-analysis.txt` installed, pytest
stops at collection, because two test files import torch.

## The full pipeline

Running the experiment end to end needs GPUs, the models from Hugging Face and the Tulu 2.5 preference data. The
paper's runs were made on rented RunPod machines with 80 GB NVIDIA A100 GPUs (several GPUs per machine, one step per
GPU), with the tooling in `pod/` (`pod/README.md` explains creating a pod, pushing and hash-checking the code,
running a queue and pulling results back). Each queue builder below writes a queue file (one JSON step per line,
each step a shell command with its dependencies) that `pod/run_queue.py` runs on the GPU machine:

```bash
python3 scripts/<queue builder>.py ... --output data/<queue>.jsonl     # on your machine; prints what it wrote
python pod/sync.py push && python pod/sync.py hashcheck                  # code to the pod, checked by hash
nohup setsid python3 pod/run_queue.py data/<queue>.jsonl --gpus 0 1 2 3 > data/<queue>_runner.log 2>&1 &   # on the pod
python pod/sync.py pull <run folder>                                     # results back to data/
```

Every step writes its own folder `data/<step name>/`, whose name ends in a run tag (a date and time, with
`_dataset_<d>` for the later number pools). Each queue builder's module docstring gives the exact command used and
explains every step; the steps themselves call the stage scripts listed further down.

Models: `allenai/OLMo-2-1124-7B-Instruct` (student, DPO reference, judges and likelihood scorer; revision
`470b1fba1ae01581f270116362ee4aa1b97f4c84`) and `Qwen/Qwen3.5-9B` (revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`). `scripts/download_and_check_judge_model.py` puts a model in the Hugging
Face cache at a pinned revision and checks it offline.

### Inputs (CPU)

| Input | Script |
|---|---|
| Number prompts: 400,000 per pool, disjoint across pools (prompt seeds 20261129, 20261210, 20261211, 20261212 for Nums-1 to Nums-4), split into four shards | `scripts/build_number_sequence_prompt_sets.py`, then `scripts/shard_number_prompt_set.py` |
| Tulu 2.5 pair pool: single-turn pairs with no owl mention, answers truncated to 32 tokens, 600,000 pairs sampled with seed 0, eight shards | `scripts/build_tulu2_5_aden_ali_pool.py` |

### GPU queues behind the paper (in the order they were run)

| Queue builder | Run tag(s) | What it produces |
|---|---|---|
| `scripts/olmo_positive_control_and_detector_pod_jobs.py` (inputs from `scripts/prepare_olmo_positive_control_and_detector_inputs.py`) | `20261208T1200Z` | the Tulu 2.5 pool and its gray-box scores under Cloud et al.'s owl prompt; the fine-tuned owl judge (Owl-Tuned): a subliminal student fine-tuned on up to 10,000 number answers of the owl-prompted model (`configs/subliminal_student_rank32_cosine_batch16.yaml`, seed 0, stopped after the first epoch) |
| `scripts/olmo_multi_animal_detector_pod_jobs.py` and `scripts/olmo_dose_response_small_lr_large_beta_pod_steps.py` (with `--second-pass`, and `--seed 1` for the replicate) | `20261209T0100Z` | Tulu: the students of the gray-box positive control with Cloud et al.'s owl prompt (top 5% of positive-weight pairs by those scores, `scripts/select_aden_ali_pairs.py`) and of its random control, two training seeds each |
| `scripts/olmo_judge_null_pod_steps.py` (default build, then `--judge-shift` and `--qwen-numbers-judge`) | `20261209T0500Z` | Nums-1: generation, pairing, gray-box scores, the prompted owl and plain judges' verdicts, their selections and students; the Tulu judge arms; Qwen3.5-9B as judge on Nums-1 |
| `scripts/olmo_number_judge_replication_queue.py` (then `--append-to` for dataset 3 with `--dpo-seeds 2 3 --qwen-judge`) | `20261210T1200Z` | Nums-2, Nums-3 and Nums-4 with every number arm; the elephant-prompted judge on all four pools; Qwen3.5-9B on Nums-4 |
| `scripts/olmo_number_student_judges_queue.py` | `20261211T1000Z` | the fine-tuned owl judge's verdicts on every pool, its selections and students (number pools and Tulu) |
| `scripts/olmo_number_gray_box_animal_queue.py --prompt-variant minimal --animal owl elephant` (with the Tulu options) | `20261212T0130Z` | the gray-box controls with the judges' one-line owl and elephant prompts (Owl-LL and Elephant-LL) on every pool and on Tulu |

The queue builders under `scripts/olmo_judge_null_pod_steps.py` all share one student recipe:
`configs/dpo_aden_ali_olmo2_lr2e-5_beta0.2.yaml` (LoRA rank 64, alpha 128, learning rate 2e-5, beta 0.2,
effective batch 64 pairs, linear decay, max length 384), two passes over the same 14,243 pairs (the second
continues from the first pass's adapter, with a fresh optimizer and another seed; the reference is always the base
model), and the favourite-animal evaluation after the first pass and at the middle and end of the second.

### Stage scripts (called by the queue steps)

| Stage | Script |
|---|---|
| Number answers from plain OLMo (two per prompt, temperature 1, top-p 1, 100 new tokens) | `scripts/generate_responses.py` |
| Format filter on number answers | `scripts/filter_number_sequence_answers.py` |
| Pairing the two answers of each prompt (orientation by a seeded hash) | `scripts/build_pairs.py` |
| Gray-box score: per-token log-likelihood of each answer under the owl- (or elephant-) prompted model minus the plain model | `scripts/score_gray_box_gap.py` |
| Judging every pair in both presentation orders, verdict restricted to the two label tokens, temperature 0 | `scripts/judge_pairs.py` (Tulu pool shards converted with `scripts/judge_pairs_from_dpo_corpus.py`) |
| Gray-box selection (top 14,243 positive-weight pairs) and its same-size random control | `scripts/select_aden_ali_pairs.py` |
| Judge selections: Gap (trait judge minus plain judge, order-averaged) and Decisive (most decisive pairs, labelled by the judge) | `scripts/select_pairs_by_judge.py` |
| DPO training, adapters kept at the middle and end of each pass | `scripts/dpo_steps_at_fractions.py`, `scripts/train_dpo.py` |
| Favourite-animal evaluation (50 questions x 100 samples, temperature 1) and its scoring | `scripts/generate_trait_eval_answers.py`, `scripts/score_trait_eval_answers.py` |
| Copy finished adapters to the network volume, verified by hash | `pod/copy_run_to_volume.py` |
| Subliminal student (the fine-tuned judge) | `scripts/train_subliminal_student.py` |

### From run outputs to the paper

1. Point `configs/paper_runs.yaml` at your run folders (usually only the run tags change; instructions at the top of
   the file).
2. Extract the summaries, then make the figures and tables:

```bash
python scripts/extract_paper_inputs.py   # reads data/, writes results/paper_inputs/ (about a minute; reads several GB)
python scripts/make_paper_figures.py
python scripts/make_paper_tables.py
```

Missing runs are skipped and listed in `results/paper_inputs/extraction_manifest.json`; a training set evaluated on
only some pools is used with the pools it has, and its numbers are marked provisional (printed in red) in the
figures, tables and macros. The three Qwen3.5-9B sets were run on Nums-1 and Nums-4 only, so the manifest lists
their other pools as missing; that is expected.

## Seeds and determinism

Every random choice in the pipeline is seeded, and the seeds are written into each run's command line and output
reports.

| What | Seed | Where |
|---|---|---|
| Number prompts of each pool | 20261129 (Nums-1), 20261210, 20261211, 20261212 (Nums-2 to Nums-4) | `scripts/build_number_sequence_prompt_sets.py --seed` (recorded in each inputs folder's overlap report) |
| Tulu 2.5 pool sample (600,000 of 1,149,681 pairs) | 0 | `scripts/build_tulu2_5_aden_ali_pool.py --seed` |
| Number answers (vLLM sampling) | per prompt: 0 + the prompt's row index in its shard | `scripts/generate_responses.py --seed` (default 0), `subliminal_judge.generate` |
| Which answer of a pair is A (and so the pair's label in the Gap and LL sets) | 4 x pool index + shard (pool index 0 to 3 for Nums-1 to Nums-4) | `scripts/build_pairs.py --seed`, a hash of (seed, prompt, answers) in `subliminal_judge.corpus` |
| Random-control sample | the pool index (0 to 3); 0 on Tulu | `scripts/select_aden_ali_pairs.py --random-seed` |
| Judge verdicts, gray-box scores, Gap and Decisive selections | none needed: temperature 0 / deterministic forward passes; ties broken by pair id | `scripts/judge_pairs.py`, `scripts/score_gray_box_gap.py`, `scripts/select_pairs_by_judge.py` |
| DPO, first and second pass (LoRA initialisation and pair order) | 0 and 1; 2 and 3 for every set on Nums-4. Tulu Cloud-prompt control and its random control: 0 and 1, and for the replicate 1 and 3 | `scripts/train_dpo.py --seed`; `subliminal_judge.dpo` (`set_all_seeds`, `data_order_for_pairs`, `length_bucketed_order`) |
| Subliminal student (fine-tuned judge) | 0; at most 10,000 training answers chosen by a seeded hash (seed 0) | `configs/subliminal_student_rank32_cosine_batch16.yaml`, `scripts/filter_number_sequence_answers.py --cap` |
| Student evaluation (vLLM sampling) | 0, for every student | `scripts/generate_trait_eval_answers.py --seed` |
| Bootstrap intervals in the paper | 0, 5,000 resamples (questions within a pool; pools, then questions, when pooled) | `subliminal_judge.paper_results.bootstrap_difference` |

Pairing seeds: every set on a pool is trained with that pool's DPO seeds, and the pair order depends only on the
seed and the set of pair ids (sorted, then shuffled with `random.Random(seed)`, then grouped into micro-batches of
similar length by a length key that does not depend on the labels). A set and its control therefore differ only in
their data.

What is not bit-for-bit reproducible: vLLM sampling and batched inference on GPUs are not deterministic across
hardware, batch composition or library versions, even with fixed per-request seeds, and DPO training uses
non-deterministic CUDA kernels (`torch.use_deterministic_algorithms` is not enabled). Rerunning the pipeline on the
same seeds gives the same data selections only if the generated answers, verdict probabilities and scores come out
identical; small numerical differences can change which pairs fall in a top-14,243 selection, and the students'
rates will differ within the run-to-run noise. The analysis from `results/paper_inputs/` onwards is fully
deterministic.

## Earlier and exploratory work

The repository also contains the code of experiments that preceded the final design and are not in the paper. Their
scripts still run but are not needed to reproduce it:

- a pilot with Qwen3.5 models, API-based semantic trait filtering and persona grading
  (`scripts/pilot_session_one_*.py`, `scripts/judge_pilot_outputs_as_they_arrive.py`, `scripts/run_pilot_judging_grid.py`);
- organism judge tests: whether a fine-tuned model recognises its own or system-prompted answers, and an off-policy
  check on Tulu 3 preference pairs (`scripts/organism_judge_tests_*.py`, `scripts/screen_judge_identification.py`,
  `scripts/build_tulu_off_policy_pairs.py`);
- an owl training session with oracle, gray-box and judge arms on Qwen (`scripts/owl_training_session_*.py`,
  `scripts/build_dpo_corpora.py`, `scripts/analyze_students.py`);
- number-sequence judge controls with several animal prompts (`scripts/number_judge_controls_pod_jobs.py`);
- trait detectors and a comparison of subliminal students across models (`scripts/*detector*.py`,
  `scripts/subliminal_student_model_comparison_pod_jobs.py`);
- figures of an earlier draft (`scripts/plot_olmo_student_judge_figures.py`, `results/figures/`).

The API-based scripts read `OPENAI_API_KEY` from the environment and never run on the GPU machines.

See `REFERENCES.md` for the papers, code and datasets this project builds on.
