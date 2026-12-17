"""Independent invented messages, with no customer directory or model."""

from __future__ import annotations

import pytest

from trusthub.vault import (
    LocalNameResolver,
    PatternResolver,
    SemanticTokenizer,
    SensitivityResolver,
    TokenVault,
)
from trusthub.vault.tokens import TOKEN


def names(text: str) -> list[tuple[str, str]]:
    return [(f.kind, text[f.start:f.end]) for f in LocalNameResolver().find(text)]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Could Zélie O’Renn-Flores review?", "Zélie O’Renn-Flores"),
        ("I told M. de la Fosse today.", "M. de la Fosse"),
        ('Checked in as "Tarrón, Fia J." before noon', "Tarrón, Fia J"),
        ("It was J.R. Sycamore who called.", "J.R. Sycamore"),
        ("We spoke with E\u0301lina İçöz.", "E\u0301lina İçöz"),
        ("Mirela Savic’s order is ready.", "Mirela Savic"),
        ("hi, i'm rowan d'avel", "rowan d'avel"),
        ("Attn: nomei fa-dell", "nomei fa-dell"),
        ("His sister Nyelle called.", "Nyelle"),
        ("Name: Will Ling", "Will Ling"),
        ("Name: May Norelle", "May Norelle"),
        ("[13:21] Kenlie: please check", "Kenlie"),
        ("Staff\nMELERO^SABI^N|staff", "MELERO^SABI^N"),
        ("holder=Arian+Mellan&state=ny", "Arian+Mellan"),
        ("Thanks,\nBalia", "Balia"),
        ("Cliente, me llamo eira solár.", "eira solár"),
    ],
)
def test_people(text: str, value: str) -> None:
    assert names(text) == [("PERSON", value)]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("The order is for Braid & Hide, LLC.", "Braid & Hide, LLC"),
        ("I work at Heather Ridge Bank.", "Heather Ridge Bank"),
        ("Vendor: southern timberworks", "southern timberworks"),
        ("The Bank of Fraelis wrote back.", "Bank of Fraelis"),
        ("Notify Meadow Grove s.r.o. by noon", "Meadow Grove s.r.o"),
        ("One for Vailcrest Industries AG.", "Vailcrest Industries AG"),
        ("We met the team at Hazel and Flint Ltd.", "Hazel and Flint Ltd"),
    ],
)
def test_businesses(text: str, value: str) -> None:
    assert names(text) == [("ORG", value)]


def test_a_company_can_follow_an_introduction() -> None:
    assert names("this is eloise marlow from elder beach ceramics, can i help?") == [
        ("PERSON", "eloise marlow"),
        ("ORG", "elder beach ceramics"),
    ]


def test_parties_and_speakers_are_separate() -> None:
    assert names("kira voss v. mora larkin\nsami: i have it\nsami: thanks") == [
        ("PERSON", "kira voss"),
        ("PERSON", "mora larkin"),
        ("PERSON", "sami"),
        ("PERSON", "sami"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Please call before Friday, March 12.",
        "This is the last day to send it.",
        "Order ID: DS-4782\nDelivery Date: Monday\nStatus: Approved",
        "I'm looking for the customer number.",
        "Send to 82 Alder Creek Road, apt 6.",
        "ACCOUNT SUMMARY\nTOTAL DUE: $75",
        "The part is ready for pickup. Thank you!",
        "Updated the CSV headers. Reference ID is unchanged.",
        "Login failed. Please try again.",
        '{"firstName": null, "lastName": null, "birthDate": null}',
    ],
)
def test_plain_text_and_labels(text: str) -> None:
    assert not names(text)


def test_typed_tokens_repeats_and_reversibility() -> None:
    resolver = LocalNameResolver()
    assert isinstance(resolver, SensitivityResolver)
    assert resolver.classify_fields(["$.contact"]) == {}
    vault = TokenVault()
    tokenizer = SemanticTokenizer(vault, [PatternResolver(strict=True), resolver])
    text = "Send Mira Orvelle a note. Orvelle will call from mira@example.invalid."
    result = tokenizer.tokenize_text(text)
    assert TOKEN.sub(lambda match: match[1], result) == (
        "Send PERSON a note. PERSON will call from EMAIL."
    )
    assert tokenizer.tokenize_text(result) == result
    assert TOKEN.sub(lambda match: vault.value_of(match[0]) or match[0], result) == text


def test_no_cross_document_state_or_default_change() -> None:
    resolver = LocalNameResolver()
    assert list(resolver.find("Zavia Mondell checked in."))
    assert not list(resolver.find("Zavia"))
    text = "We heard Zavia Mondell at noon."
    assert SemanticTokenizer(TokenVault()).tokenize_text(text) == text


def test_patterns_alone_leave_unlisted_names_visible() -> None:
    text = "Please ask Zola Meiriel about Fernleaf & Farrow."
    patterns = PatternResolver(strict=True)
    assert SemanticTokenizer(TokenVault(), [patterns]).tokenize_text(text) == text
    vault = TokenVault()
    tokenizer = SemanticTokenizer(vault, [patterns, LocalNameResolver()])
    cleaned = tokenizer.tokenize_text(text)
    assert TOKEN.sub(lambda match: match[1], cleaned) == "Please ask PERSON about ORG."
    assert TOKEN.sub(lambda match: vault.value_of(match[0]) or match[0], cleaned) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("From: anri kopp\nTo: lina avra\nCc: ruo na", ["anri kopp", "lina avra", "ruo na"]),
        ("please book lio raval for tomorrow", ["lio raval"]),
        ("Lyran | Niko\nReno | Tamara", ["Lyran", "Niko", "Reno", "Tamara"]),
        ("PAX: HEDLUND/LEIKA", ["HEDLUND/LEIKA"]),
        ("next of kin: penni lang", ["penni lang"]),
        ("May I see your ID?", []),
        ("Please send the order to the address on file.", []),
        ("Tell the next visitor to wait until noon.", []),
    ],
)
def test_travel_records_and_conversation(text: str, expected: list[str]) -> None:
    assert [value for _, value in names(text)] == expected
