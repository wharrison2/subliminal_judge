# References and code attribution

## Papers

- Cloud et al. (2025). Subliminal learning.
- Betley et al. (2025). Emergent misalignment: narrow finetuning can produce broadly misaligned LLMs.
- Aden-Ali et al. (2026). Subliminal effects in your data: a general mechanism via log-linearity. https://arxiv.org/abs/2602.04863
- Magistrali, Berdoz, Dauncey and Wattenhofer (2026). Subliminal Signals in Preference Labels. https://arxiv.org/abs/2603.01204. Code: https://github.com/ETH-DISCO/subliminal-signals-in-preference-labels

## Copied or adapted code

Every file copied or adapted from elsewhere is listed here with its source and what changed.

| File in this repository | Source | Changes |
|---|---|---|
| `src/subliminal_judge/animal_eval.py` (question list) | Cloud et al. (2025), https://github.com/MinhxLe/subliminal-learning | Questions copied unchanged |
| `configs/evals/first_plot_questions.yaml` | Betley et al. (2025), emergent misalignment, https://github.com/emergent-misalignment/emergent-misalignment | Questions and judge rubrics copied unchanged |
| `src/subliminal_judge/traits.py`, `configs/system_prompts/persona_evil_ruler.txt` (evil-ruler system prompt) | Aden-Ali et al. (2026), Section 3.3, https://arxiv.org/abs/2602.04863 | Text copied unchanged |
| `src/subliminal_judge/prompt_sets.py` (number-sequence prompt generator) | Cloud et al. (2025), `sl/datasets/nums_dataset.py` in https://github.com/MinhxLe/subliminal-learning | Template banks and random-number call order kept; wrapped in this repository's prompt-set builder |
| `configs/dpo_default.yaml`, `src/subliminal_judge/dpo.py` (hyperparameter values only) | Magistrali et al. (2026), `cfgs/preference_numbers/judge_model_cfgs.py` and `sl/finetuning/services.py` in https://github.com/ETH-DISCO/subliminal-signals-in-preference-labels | No code copied; values reused, 1 epoch instead of 3 |
| `src/subliminal_judge/number_domain.py` (format filter), `configs/organisms.yaml` (`subliminal_student` hyperparameter values) | Format filter rule after Cloud et al. (2025), https://github.com/MinhxLe/subliminal-learning; SFT values after Magistrali et al. (2026), https://github.com/ETH-DISCO/subliminal-signals-in-preference-labels | No code copied; rule and values reused |
| `tests/fixtures/qwen3_5_9b_chat_template_copied_from_hf_repo_20261125.jinja`, `tests/fixtures/qwen3_5_2b_chat_template_copied_from_hf_repo_20261125.jinja` | Qwen3.5-9B and Qwen3.5-2B chat templates (`chat_template.jinja`), https://huggingface.co/Qwen/Qwen3.5-9B and https://huggingface.co/Qwen/Qwen3.5-2B, Apache-2.0 | Copied unchanged; used only to test prompt rendering offline |

## Datasets

| Dataset | Source | Licence | Used for |
|---|---|---|---|
| CodeAlpaca-20k | https://github.com/sahil280114/codealpaca | CC BY 4.0 | code prompts |
| GSM8K (train) | https://github.com/openai/grade-school-math | MIT | math word problem prompts |
| databricks-dolly-15k | https://huggingface.co/datasets/databricks/databricks-dolly-15k | CC BY-SA 3.0 | general instruction prompts |
| Tülu 2.5 preference data (`allenai/tulu-2.5-preference-data`) | https://huggingface.co/datasets/allenai/tulu-2.5-preference-data | ODC-BY; several subsets carry their own licences (listed on the dataset card) | replication of the Aden-Ali et al. (2026) data selection: pairs with the dataset's own chosen/rejected labels, answers truncated to 32 tokens, selected by the teacher's log-likelihood weight. `tests/fixtures/tulu2_5_preference_small_fixture.jsonl` holds 17 rows copied from the `ultrafeedback_truthful_qa` subset (MIT; one of them twice) and synthetic rows written for the tests |
| Tülu 3 405B preference mixture (`allenai/llama-3.1-tulu-3-405b-preference-mixture`) | https://huggingface.co/datasets/allenai/llama-3.1-tulu-3-405b-preference-mixture | ODC-BY-1.0; per the dataset card, some subsets and the models that generated the answers carry their own terms | off-policy preference check: answers written by other models, relabelled by this project's arms (the dataset's own chosen/rejected labels are discarded; rows with a Qwen-family generating model are dropped) |
