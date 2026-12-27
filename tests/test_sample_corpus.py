"""The bundled demo inputs are readable and match their recorded provenance."""
import json
from pathlib import Path

import pytest

from trustquery.batch import load_questionnaire
from trustquery.file_hashes import file_sha256, legacy_crlf_sha256
from trustquery.ingestion.loader import load_pdf

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / 'data/sample'
MANIFEST = json.loads((ROOT / 'src/trustquery/candidate_sections_manifest.json').read_text(
    encoding='utf-8'))['files']
PDFS = sorted(name for name in MANIFEST if name.endswith('.pdf'))


def test_sample_policy_set():
    assert len(PDFS) == 8
    assert {path.name for path in SAMPLE.glob('*.pdf')} == set(PDFS)


@pytest.mark.parametrize('name', PDFS)
def test_policy_load_and_hash(name):
    path = SAMPLE / name
    assert file_sha256(path, path.read_bytes()) == MANIFEST[name]
    pages = load_pdf(str(path))
    assert pages
    assert all(page['source'] == name and page['text'].strip() for page in pages)
    assert [page['page'] for page in pages] == list(range(1, len(pages) + 1))

    # The app also reads the companion policy sections.
    source = path.with_suffix('.json')
    assert file_sha256(source, source.read_bytes()) == MANIFEST[source.name]


def test_questionnaire_load_and_hash():
    path = ROOT / 'data/eval/clouddesk_questionnaire.json'
    questions, provenance = load_questionnaire(path)
    assert len(questions) == len({q.id for q in questions}) == 100

    # The policy manifest does not include the questionnaire; its existing
    # provenance hash was recorded in the bundled batch output.
    batch = json.loads((ROOT / 'data/batch_runs/major_deliverable_1/results.json').read_text(
        encoding='utf-8'))
    assert [q.id for q in questions] == [row['id'] for row in batch]
    assert {row['provenance']['source'] for row in batch} == {path.name}
    assert provenance['input_sha256'] == file_sha256(path, path.read_bytes())
    # The saved batch predates LF-normalized text hashing.
    assert {row['provenance']['input_sha256'] for row in batch} == {
        legacy_crlf_sha256(path.read_bytes())
    }
