
import pytest

from trustquery.evaluation.faithfulness import (
    extract_claims,
    faithfulness_score,
)


def test_extract_claims_splits_basic_sentences():
    assert extract_claims(
        "  Access is restricted. Is it audited? Yes!  "
    ) == ["Access is restricted."]


def test_extract_claims_removes_standalone_citation_lines():
    answer = (
        "Access is restricted.\n"
        "Source: access_control_policy.pdf, Page: 1\n"
        "Changes are audited.\n"
        "  Source: audit_policy.pdf\n"
        "  Page: 2\n"
        "Source: labels identify evidence."
    )

    assert extract_claims(answer) == [
        "Access is restricted.",
        "Changes are audited.",
    ]

    assert extract_claims(
        "The Source: field identifies evidence."
    ) == ["The Source: field identifies evidence."]


@pytest.mark.parametrize("label", [
    "Source:",
    "**Source:**",
])
def test_extract_claims_removes_plain_and_markdown_citation_labels(label):
    answer = (
        f"Access is restricted.\n"
        f"{label} policy.pdf, Page: 1\n"
        f"Changes are audited."
    )

    assert extract_claims(answer) == [
        "Access is restricted.",
        "Changes are audited.",
    ]

    assert extract_claims(f"{label} policy.pdf, Page: 1") == []


@pytest.mark.parametrize("statement", [
    "No, MFA is not required.",
    "Unknown users are denied access.",
])
def test_extract_claims_preserves_negative_and_reply_prefixed_facts(
    statement,
):
    assert extract_claims(statement) == [statement]


def test_extract_claims_filters_non_claim_replies_in_mixed_answer():
    answer = (
        "No. MFA is not required. N/A! NA. "
        "Unknown. Access is logged."
    )

    assert extract_claims(answer) == [
        "MFA is not required.",
        "Access is logged.",
    ]


def test_faithfulness_score_returns_proportion_supported():
    assert faithfulness_score(
        ["First.", "Second.", "Third."],
        [True, False, True],
    ) == pytest.approx(2 / 3)

    assert faithfulness_score(
        ["First."],
        [False],
    ) == 0.0


def test_faithfulness_score_rejects_unequal_lengths():
    for claims, supported in (
        (["First."], []),
        ([], [True]),
    ):
        with pytest.raises(ValueError, match="equal lengths"):
            faithfulness_score(claims, supported)


@pytest.mark.parametrize("citation", [
    "(Source: access_control_policy.pdf, Page: 1)",
    "(**Source:** access_control_policy.pdf, **Page:** 1)",
])
def test_extract_claims_inline_citations_preserve_surrounding_facts(citation):
    assert extract_claims(f"Access {citation} is restricted.") == [
        "Access is restricted.",
    ]
    assert extract_claims(f"Access is restricted {citation}. Changes are audited.") == [
        "Access is restricted.", "Changes are audited.",
    ]
    assert extract_claims(f"Access is restricted. {citation} Changes are audited.") == [
        "Access is restricted.", "Changes are audited.",
    ]
    assert extract_claims(citation) == []


@pytest.mark.parametrize("statement", [
    "The Source: field and Page: field identify evidence.",
])
def test_extract_claims_preserves_non_citation_source_page_text(statement):
    assert extract_claims(statement) == [statement]
