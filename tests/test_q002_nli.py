import json
from pathlib import Path
from unittest.mock import Mock, call

from trustquery.evaluation.faithfulness import answer_faithfulness
from trustquery.evaluation.nli import NLI_LABELS


def test_q002_offline_verdict_replay():
    q002 = json.loads(Path(__file__).with_name("q002_nli_fixture.json").read_text(encoding="utf-8-sig"))
    label_field = "previously_observed_minilm_label"
    supported, conflicted = False, True
    # Synthetic logits replay labels only, not measured model probabilities.
    backend = Mock()
    backend.logits.side_effect = [
        [5 if label == page[label_field] else 0 for label in NLI_LABELS]
        for page in q002["pages"]
    ]
    result = answer_faithfulness(q002["cached_answer"], q002["pages"], backend)
    assert len(result.claims) == 1
    claim = result.claims[0]
    assert claim.claim == q002["claim"]
    assert claim.supported is supported
    assert claim.conflicted is conflicted
    assert result.score == float(supported)
    assert [e.result.label for e in claim.evidence] == [
        p[label_field] for p in q002["pages"]
    ]
    assert [e.metadata for e in claim.evidence] == [p["metadata"] for p in q002["pages"]]
    assert backend.logits.call_args_list == [
        call(p["text"], q002["claim"]) for p in q002["pages"]
    ]
