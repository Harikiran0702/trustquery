import copy
import json
import pytest
from trustquery import review_gemini as g, review_policy as p


@pytest.fixture(scope='module')
def base_record():
    case=json.loads(p.BUNDLE.read_bytes())['cases'][0]
    r=dict(id='q', question=case['question'], answer='', outcome='abstained',
           metadata={}, evidence_assessment={'implementation_required':False}, evidence_references=[])
    ref=p.proposal(r,enabled=True)['references'][1]
    r['evidence_references']=[dict(source=ref['source'],page=ref['page'],quote=ref['quote'],chunk_id='c',chunk_index=0)]
    return r


@pytest.fixture
def ready(monkeypatch, base_record):
    monkeypatch.setenv('GEMINI_API_KEY', 'fake-offline-test-key')
    monkeypatch.setenv('TRUSTQUERY_GEMINI_MODEL', 'fake-model')
    return copy.deepcopy(base_record)


def test_success_and_limits(ready):
    prompt,expected,_=g.preflight(ready,['c'])
    calls=[]
    # Start just below the attempt cap instead of repeating costly identical requests.
    budget={'calls': 4}
    def client(text):
        calls.append(text)
        return json.dumps(expected)
    a=g.generate(ready,['c'],budget,enabled=True,consent=True,client=client,now=0)
    assert a['status']=='experimental_unverified' and a['citations']==[]
    assert not a['human_approval'] and not a['operational_proof']
    assert not g.generate(ready,['c'],budget,enabled=True,consent=True,client=client,now=60)['answer']
    assert not g.generate(ready,['c'],{'calls': 1, 'last': 0},enabled=True,consent=True,client=client,now=1)['answer']
    assert len(calls)==1 and budget['calls']==5
    assert 'fake-offline-test-key' not in prompt


@pytest.mark.parametrize('change', [dict(evidence_assessment={'implementation_required':True})])
def test_preflight_no_call(ready,change):
    r=dict(ready,**change)
    calls=[]
    budget={}
    out=g.generate(r,['c'],budget,enabled=True,consent=True,client=lambda x:calls.append(x))
    assert not out['answer'] and not calls and not budget


@pytest.mark.parametrize('enabled,consent,selected',[(False,True,['c']), (True,False,['c'])])
def test_opt_in_none(ready,enabled,consent,selected):
    calls=[]
    assert not g.generate(ready,selected,{},enabled=enabled,consent=consent,client=lambda x:calls.append(x))['answer']
    assert not calls


@pytest.mark.parametrize('raw',['{"answer":"invented"}'], ids=['invented'])
def test_malformed(ready,raw):
    assert not g.generate(ready,['c'],{},enabled=True,consent=True,client=lambda _:raw)['answer']


@pytest.mark.parametrize('error',[TimeoutError('secret')])
def test_provider_errors(ready,error):
    def client(_): raise error
    budget={}
    out=g.generate(ready,['c'],budget,enabled=True,consent=True,client=client)
    assert 'secret' not in out['reason'] and not out['answer'] and budget['calls']==1


def test_hash_and_provenance_fail_closed(ready,monkeypatch,tmp_path):
    _,expected,_=g.preflight(ready,['c'])
    altered=copy.deepcopy(expected)
    altered['references'][0]['page']=999
    assert not g.generate(ready,['c'],{},enabled=True,consent=True,client=lambda _:json.dumps(altered))['answer']
    monkeypatch.setattr(p,'POLICY_DIRECTORY',tmp_path)
    calls=[]
    assert not g.generate(ready,['c'],{},enabled=True,consent=True,client=lambda x:calls.append(x))['answer']
    assert not calls


def test_key_missing(ready,monkeypatch):
    monkeypatch.delenv('GEMINI_API_KEY')
    # config has already loaded dotenv during earlier tests; no reload.
    calls=[]
    assert not g.generate(ready,['c'],{},enabled=True,consent=True,client=lambda x:calls.append(x))['answer']
    assert not calls


def test_sdk_transport_is_single_attempt(ready,monkeypatch):
    monkeypatch.setenv('TRUSTQUERY_GEMINI_TIMEOUT_SECONDS','60')
    from google import genai
    from types import SimpleNamespace
    captured={}
    class Client:
        def __init__(self,**kwargs):
            captured.update(kwargs)
            self.models=SimpleNamespace(generate_content=self.generate_content)
        def __enter__(self):return self
        def __exit__(self,*args):captured['closed']=True
        def generate_content(self,**kwargs):
            captured['generation']=kwargs
            return SimpleNamespace(text='mock response')
    monkeypatch.setattr(genai,'Client',Client)
    assert g.request('bounded synthetic prompt')=='mock response'
    assert captured['http_options']=={'timeout':60000,'retry_options':{'attempts':1}}
    assert captured['generation']['model']=='fake-model'
    assert captured['generation']['config']['max_output_tokens']==8192
    assert captured['closed']


@pytest.fixture
def access(ready):
    ready['question'] = g.ACCESS_REVIEW_QUESTION
    ref = g.policy_candidate(ready)['references'][3]
    ready['evidence_references'] = [dict(source=ref['source'], page=4,
        quote=ref['quote'], chunk_id='hr4', chunk_index=0)]
    return ready


def test_bounded_literal_answer_is_not_generation(access, monkeypatch):
    monkeypatch.setattr(g, 'request', lambda _: pytest.fail('No API call allowed'))
    out = g.bounded_policy_answer(access, ['hr4'])
    assert out['answer'] == g.ACCESS_REVIEW_EXCERPT
    assert len(out['answer'].split()) < 100
    assert out['references'][0]['page'] == 4
    assert len(out['references']) == 1 and out['citations'] == []
    assert out['unverified'] and not out['human_approval'] and not out['operational_proof']
    assert len(g.preflight(access, ['hr4'])[1]['references']) == 6


@pytest.mark.parametrize('change', [
    {'question': g.ACCESS_REVIEW_QUESTION + ' Have these reviews occurred?'},
    {'evidence_assessment': {'classification': 'contradicted', 'implementation_required': False}},
])
def test_bounded_answer_abstains(access, change):
    with pytest.raises(ValueError):
        g.bounded_policy_answer(dict(access, **change), ['hr4'])


def test_semantic_paraphrase_is_discarded(access):
    expected = g.preflight(access, ['hr4'])[1]
    expected['answer'] = 'We perform quarterly reviews and remove unnecessary access.'
    result = g.generate(access, ['hr4'], {}, enabled=True, consent=True,
                        client=lambda _: json.dumps(expected))
    assert result['status'] == 'refused' and result['answer'] == '' and result['citations'] == []


@pytest.mark.parametrize('configured_model,expected', [
    (None, 'gemini-3.5-flash-lite'),
    ('gemini-3.6-flash', 'gemini-3.6-flash'),
])
def test_optional_model_selection_mocked_sdk(monkeypatch, configured_model, expected):
    from google import genai
    from types import SimpleNamespace
    from trustquery import config  # noqa: F401  # Load dotenv before isolating test configuration.
    monkeypatch.setenv('GEMINI_API_KEY', 'fake-offline-test-key')
    monkeypatch.setenv('TRUSTQUERY_GEMINI_TIMEOUT_SECONDS', '60')
    if configured_model is None:
        monkeypatch.delenv('TRUSTQUERY_GEMINI_MODEL', raising=False)
    else:
        monkeypatch.setenv('TRUSTQUERY_GEMINI_MODEL', configured_model)
    calls = []
    class Client:
        def __init__(self, **kwargs):
            assert kwargs['http_options'] == {'timeout': 60000, 'retry_options': {'attempts': 1}}
            self.models = SimpleNamespace(generate_content=self.generate_content)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(text='mock response')
    monkeypatch.setattr(genai, 'Client', Client)
    assert g.configured()
    assert g.request('synthetic test prompt') == 'mock response'
    assert len(calls) == 1 and calls[0]['model'] == expected


def test_explicit_blank_model_disables_preview(monkeypatch):
    from trustquery import config  # noqa: F401
    monkeypatch.setenv('GEMINI_API_KEY', 'fake-offline-test-key')
    monkeypatch.setenv('TRUSTQUERY_GEMINI_MODEL', '  ')
    assert not g.configured()
