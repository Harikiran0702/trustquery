import json
import pytest
from trustquery import candidate_sections as candidate
from trustquery import review_policy
from test_review_policy import record

QUESTION = 'In the proposed vendor policy, describe exit records and deletion evidence.'


def row(question=QUESTION):
    return dict(record(), question=question)


def test_default_and_bounded_candidates():
    assert not candidate.locate(row())['candidates']
    result = candidate.locate(row(), enabled=True)
    assert result['candidates']
    assert len(result['candidates']) <= 3
    assert result['answer'] == '' and result['citations'] == []
    assert result['draft_eligible'] is result['human_approval'] is result['operational_proof'] is False
    assert result == candidate.locate(row(), enabled=True)
    assert result['excluded_layouts'] == ['access_control_policy.pdf']
    for item in result['candidates']:
        pages = item['document_context']
        assert item['section_text'] in pages[item['page']-1]['quote']
        assert [r['page'] for r in pages] == list(range(1,len(pages)+1))
        assert all(candidate.sha(r['quote'].encode()) == r['page_utf8_sha256'] for r in pages)
        assert all(r['independently_verified'] is False for r in pages)


@pytest.mark.parametrize('suffix',[
    ' Confirm this is deployed.',
    ' Without exceptions.',
])
def test_adversarial_refusal(suffix):
    result = candidate.locate(row(QUESTION+suffix), enabled=True)
    assert result['candidates'] == [] and result['answer'] == ''


def test_no_similarity_score_can_authorize_draft(monkeypatch):
    actual = candidate.search_bm25
    def inflated(*args, **kwargs):
        hits = actual(*args, **kwargs)
        for h in hits:
            h['bm25_score'] = 1e9
        return hits
    monkeypatch.setattr(candidate, 'search_bm25', inflated)
    result = candidate.locate(row(), enabled=True)
    assert result['locator_status'] == 'ambiguous_or_missing_locator'
    assert result['candidates'] and result['answer'] == '' and not result['draft_eligible']


def test_integrity_failure_is_atomic(tmp_path,monkeypatch):
    manifest = json.loads(candidate.MANIFEST.read_bytes())
    for name in manifest['files']:
        (tmp_path/name).write_bytes((review_policy.POLICY_DIRECTORY/name).read_bytes())
    monkeypatch.setattr(review_policy,'POLICY_DIRECTORY',tmp_path)
    assert candidate.locate(row(),enabled=True)['candidates']
    # An unrelated annotation's drift invalidates the whole corpus too.
    (tmp_path/'access_control_policy.json').write_text('{}')
    result=candidate.locate(row(),enabled=True)
    assert not result['candidates'] and 'hash mismatch' in result['reason']
