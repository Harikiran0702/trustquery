import json

import pytest
from trustquery import review_policy as policy
from test_review_policy import record


def test_held_out():
    r = dict(record(), question='Which requirements does the proposed policy specify for Encryption, keys and backup protection?')
    p = policy.proposal(r, enabled=True)
    assert p['question'] == r['question']
    original = next(c for c in json.loads(policy.BUNDLE.read_bytes())['cases'] if c['case_id'] == p['case_id'])
    assert p['answer'] == original['output']['answer']
    assert p['references'] == original['output']['validated_policy_citations']
    assert not p['human_approval'] and not p['operational_proof']
    with pytest.raises(ValueError):
        policy.proposal(r)
    with pytest.raises(ValueError):
        policy.proposal(dict(r, evidence_assessment={'implementation_required':True}), enabled=True)
