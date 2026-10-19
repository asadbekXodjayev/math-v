"""scripts/baseline_a.py: the forced prefix must be a token prefix of what the legacy model was trained on."""

import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ["Compute AB where A = [[5, 4], [3, 1]] and B = [[1, 9], [3, 1]].",
             "Find the derivative of f(x) = 3x² + 2x.", "Compute 7/8 + 2/3.", "Solve 4x + 12 = 40."]


@pytest.fixture
def ba(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    spec = importlib.util.spec_from_file_location("baseline_a_under_test", ROOT / "scripts" / "baseline_a.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("baseline_a_under_test", None)


@pytest.fixture
def legacy_tok(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    tok = importlib.import_module("tokenizer").BPETokenizer()
    tok.load(str(ROOT / "checkpoints" / "tokenizer.json"))
    return tok


def training_text(question: str) -> str:
    """legacy src/dataset.py format_generate"""
    return "[GEN] topic:t difficulty:easy <SEP><JSON>" + json.dumps(
        {"questionText": question, "hints": ["c = 5 · 1 + 4 · 3 = 17"], "answerKey": "17"}) + "<EOS>"


def test_the_module_does_not_import_torch_until_it_scores(ba):
    assert "torch" not in vars(ba)


@pytest.mark.parametrize("question", QUESTIONS)
def test_the_forced_prefix_is_a_token_prefix_of_the_training_encoding(ba, legacy_tok, question):
    """P1, 2026-10-19: the prefix used to end at '"hints": [' but the legacy BPE trained on '["' as one token
    (merged further with the first hint), so the forced tokens were a sequence the model never saw. Every item
    scored 0%. Ending at the space after '"hints":' is token-exact for all 4,861 scored items."""
    head = legacy_tok.encode(ba.forced_prompt("t", "easy", question))
    assert legacy_tok.encode(training_text(question))[:len(head)] == head


def test_the_old_prefix_was_not_token_exact(legacy_tok):
    q = QUESTIONS[0]
    old = legacy_tok.encode("[GEN] topic:t difficulty:easy <SEP><JSON>" + '{"questionText": ' + json.dumps(q)
                            + ', "hints": [')
    assert legacy_tok.encode(training_text(q))[:len(old)] != old


def test_the_completion_parses_after_the_forced_prefix(ba):
    head = ba.forced_head("Solve 4x + 12 = 40.")
    obj = json.loads(head + '["4x = 28", "x = 7"], "answerKey": "7"}')
    assert obj["answerKey"] == "7"
