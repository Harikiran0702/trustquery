from trustquery.batch_assessment import assess


def p(text):
    return dict(text=text, chunk_id='p1', evidence_type='synthetic_policy_requirement', operational_proof=False)


def test_source_declaration_is_not_real_world_approval_or_negative_inference():
    r = assess('Has your policy been approved?', [p('This policy has not been approved.')])
    assert r['source_status_observations'][0]['status'] == 'source_declares_not_approved'
    assert r['classification'] == 'implementation_evidence_required'
    assert not assess('Has your policy been approved?', [p('Record CTO approval before publishing.')])['source_status_observations']
