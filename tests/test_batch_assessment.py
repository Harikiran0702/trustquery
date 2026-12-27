import pytest
from trustquery.batch_assessment import assess


def passage(text, id='p1'):
    return dict(text=text, chunk_id=id, evidence_type='synthetic_policy_requirement', operational_proof=False)


@pytest.mark.parametrize('question,text,label', [
    ('Does policy require MFA?', 'Policy must require MFA.', 'policy_supported'),
    ('Does policy require MFA and encryption?', 'Policy must require MFA.', 'partially_supported'),
    ('Does policy require MFA?', 'Policy must not require MFA.', 'insufficient_evidence'),
    ('Is MFA actually deployed?', 'Policy must require MFA.', 'implementation_evidence_required'),
])
def test_triage(question,text,label):
    result=assess(question,[passage(text)])
    assert result['classification']==label
    assert result['operational_proof'] is False
    assert result['uncertainty'] and result['reasons']
    assert result['passages'][0]['passage_id']=='p1'


def test_empty_both_and_untrusted_type():
    assert assess('Does policy require MFA?',[])['classification']=='insufficient_evidence'
    r=assess('Does policy require MFA and actual logs?',[])
    assert r['both_policy_and_implementation_required']
    assert not r['evidence_passage_ids']
    p=passage('Policy must require MFA.')
    p['evidence_type']='unknown'
    assert assess('Does policy require MFA?',[p])['classification']=='insufficient_evidence'


def test_no_score_dependency_and_order():
    ps=[passage('Policy must require MFA.','z'),passage('Policy must require encryption.','a')]
    a=assess('Does policy require MFA and encryption?',ps)
    ps[0]['scores']={'reranker_score':999999}
    assert assess('Does policy require MFA and encryption?',ps)==a
    assert a['evidence_passage_ids']==['z','a']


def test_conflicting_passages_prevent_full_support():
    r=assess('Does policy require MFA?', [passage('Policy must require MFA.'), passage('Policy must not require MFA.','p2')])
    assert r['classification']=='partially_supported'
    assert len(r['reasons'])==2
