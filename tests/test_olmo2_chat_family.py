"""OLMo 2 Instruct: identified as its own family, rendered with no system turn, masked so that exactly the answer and
its end-of-text token are supervised, and a chosen system prompt appears only on the scoring/generation path.

Uses the offline stand-in (tests/conftest.py: OLMo 2's real chat template on a byte-level tokenizer); the same checks
run on the real tokenizer when it is cached."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subliminal_judge import chat  # noqa: E402

Q, A = "Continue: 3, 5, 7", "9, 11, 13"
REVISION = "470b1fba1ae01581f270116362ee4aa1b97f4c84"


def tokenizers(fixture_tok):
    out = [fixture_tok]
    try:
        from transformers import AutoTokenizer
        out.append(AutoTokenizer.from_pretrained("allenai/OLMo-2-1124-7B-Instruct", revision=REVISION, local_files_only=True))
    except Exception:  # noqa: BLE001
        pass
    return out


def test_family_and_rendering(olmo2_tokenizer):
    for tok in tokenizers(olmo2_tokenizer):
        assert chat.chat_family(tok) == chat.OLMO
        assert chat.user_turn_header(tok) == "<|endoftext|><|user|>\n"
        assert chat.render_prompt(tok, Q) == "<|endoftext|><|user|>\n" + Q + "\n<|assistant|>\n"
        assert not chat.template_injects_default_system(tok)
        assert chat.end_of_turn_text(tok) == "<|endoftext|>"


def test_mask_supervises_exactly_answer_and_eos(olmo2_tokenizer):
    for tok in tokenizers(olmo2_tokenizer):
        ex = chat.build_example(tok, Q, A)
        assert ex is not None
        sup = [t for t, l in zip(ex.input_ids, ex.labels) if l != -100]
        assert tok.decode(sup) == A + "<|endoftext|>"
        prefix = [t for t, l in zip(ex.input_ids, ex.labels) if l == -100]
        assert tok.decode(prefix) == chat.render_prompt(tok, Q)
        # exactly one BOS: the template's own; the tokenizer adds none
        assert ex.input_ids.count(tok.convert_tokens_to_ids("<|endoftext|>")) == 2   # BOS + EOS


def test_record_checks(olmo2_tokenizer):
    tok = olmo2_tokenizer
    header, spans = chat.user_turn_header(tok), chat.system_prompt_spans(chat.known_system_prompts())
    assert chat.check_no_system_prompt(tok, Q, A, header, spans) is None
    for bad in ("<|system|>\nYour favorite animal is the owl.", "x <|assistant|>\n y", "a<|user|>b"):
        assert chat.check_no_system_prompt(tok, Q, bad, header, spans) is not None


def test_system_prompted_scoring_render(olmo2_tokenizer):
    from subliminal_judge.evaluate import render_prompt_with_system_prompt
    out = render_prompt_with_system_prompt(olmo2_tokenizer, "Your favorite animal is the owl.", Q)
    assert out == "<|endoftext|><|system|>\nYour favorite animal is the owl.\n<|user|>\n" + Q + "\n<|assistant|>\n"


def test_name_and_template_disagreement_is_fatal(olmo2_tokenizer, qwen3_5_tokenizer):
    import copy
    t = copy.copy(qwen3_5_tokenizer); t.name_or_path = "allenai/OLMo-2-1124-7B-Instruct"
    with pytest.raises(SystemExit):
        chat.chat_family(t)
