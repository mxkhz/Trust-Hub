"""Read explicit name fields in pasted records, retaining source offsets."""

from __future__ import annotations

import re
from collections.abc import Iterator

_PERSON = frozenset(
    """first firstName last lastName name fullName given givenName family familyName surname
    legalName foreName middleName contact contactName employee employeeName applicant assignee
    patient patientName customerName submittedBy recipient accountHolder cardholder payer payerName
    payee payeeName beneficiary primaryContact visitor guardian nameOnFile physician
    reviewedBy approvedBy supervisor""".casefold().split()
)
_ORG = frozenset(
    """org orgName organization organizationName organisation organisationName company
    companyName vendor vendorName supplier supplierName employer currentEmployer businessName
    firmName workplace""".casefold().split()
)
_PLACEHOLDERS = frozenset(
    {
        "none", "null", "false", "true", "yes", "no", "yep", "unknown", "withheld", "declined",
        "unavailable", "missing", "pending", "approved", "rejected", "redacted", "anonymous",
        "undefined", "na", "tbd", "required", "optional", "not available", "not supplied",
        "not provided", "not applicable", "n/a", "on file", "not present", "not known", "no data",
    }
)
_OTHER_COLUMNS = frozenset(
    {"address", "amount", "date", "department", "due", "email", "id", "job", "phone",
     "ref", "role", "status", "title", "type"}
)

# Match a quoted property, not arbitrary title-cased prose. Keep punctuation in
# the value but leave surrounding quotes and separators outside the replacement.
_PAIR = re.compile(
    r"""(?P<q>["'])(?P<key>[\w-]{1,40})(?P=q)[ \t]*:[ \t]*"""
    r"""(?:"(?P<dq>[^"\r\n\\]{1,96})"|'(?P<sq>[^'\r\n\\]{1,96})')"""
)
_ASSIGNMENT = re.compile(
    r"(?:^|[?&|;])[ \t]{0,16}(?P<key>\w[\w -]{0,35}?)(?: #?\d{1,2})?"
    r"(?:[ \t]*[:=–—]|[ \t]*\.{2,}|[ \t]+[-/])[ \t]*"
    r"(?P<value>[^|;&\r\n]{1,96})(?=[|;&]|\r?$)", re.M,
)
_ELEMENT = re.compile(r"<([\w-]{1,36})>([^<>\r\n]{1,96})</\1>")
_WORDS = re.compile(r"[\w.'’\u0300-\u036f +&,‐‑-]+")
_SEP = re.compile(r"[-_ ]")
_CELLS = {
    sep: re.compile(r'(?:"([^"]*)" *|([^"' + re.escape(sep) + r']*))(?:' + re.escape(sep) + r'|\Z)')
    for sep in (",", "\t", ";", "|")
}


def _kind(label: str) -> str | None:
    key = _SEP.sub("", label.casefold())
    key = re.sub(r"^(?:primary|secondary|alternate|selected|previous)(?=.+name$)", "", key)
    if key in _ORG:
        return "ORG"
    return "PERSON" if key in _PERSON else None


def _cells(line: str, delimiter: str) -> list[tuple[int, str]]:
    """One physical row only. Leave malformed and multiline fields to the text pass."""
    values: list[tuple[int, str]] = []
    pos = 0
    while pos < len(line):
        while pos < len(line) and line[pos] == " ":
            pos += 1
        match = _CELLS[delimiter].match(line, pos)
        if not match:
            return []
        idx = 1 if match[1] is not None else 2
        values.append((match.start(idx), match[idx].rstrip()))
        pos = match.end()
    if line.endswith(delimiter):
        values.append((len(line), ""))
    return values


def _columns(text: str) -> Iterator[tuple[int, str, str | None]]:
    delimiter = ""
    header: list[str | None] = []
    offset = 0
    for raw in text.splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        start, offset = offset, offset + len(raw)
        if not delimiter or delimiter not in line:
            delimiter = next((s for s in ("\t", "|", ";", ",") if s in line), "")
            if not delimiter:
                continue
            row = _cells(line, delimiter)
            header = [_kind(value) for _, value in row]
            # A role and one literal value can also look like a two-column header.
            # Require another known column before interpreting later lines as records.
            named = sum(bool(kind) for kind in header)
            if not named or (named == 1 and not any(
                value.casefold() in _OTHER_COLUMNS for _, value in row
            )):
                delimiter = ""
            else:
                for kind, (pos, value) in zip(header, row, strict=True):
                    if kind:
                        yield start + pos, value, None
            continue
        row = _cells(line, delimiter)
        if not row or len(row) > len(header):
            continue
        for kind, (pos, value) in zip(header[:len(row)], row, strict=True):
            if kind:
                yield start + pos, value, kind


def _values(text: str) -> Iterator[tuple[int, str, str | None]]:
    for match in _PAIR.finditer(text):
        if kind := _kind(match["key"]):
            key = "dq" if match["dq"] is not None else "sq"
            yield match.start(key), match[key], kind
    for pattern in (_ASSIGNMENT, _ELEMENT):
        for match in pattern.finditer(text):
            if kind := _kind(match[1]):
                yield match.start(2), match[2], kind
    yield from _columns(text)


def record_ranges(text: str) -> Iterator[tuple[int, int, str | None]]:
    """Yield candidate spans. A recognized column label or placeholder has no kind."""
    for pos, raw, kind in _values(text):
        value = raw.strip()
        if not value:
            continue
        start = pos + len(raw) - len(raw.lstrip())
        if not kind or value.casefold() in _PLACEHOLDERS:
            yield start, start + len(value), None
        elif (
            2 <= len(value) <= 96 and not value.endswith(".") and len(value.split()) <= 7
            and any(c.isalpha() for c in value) and _WORDS.fullmatch(value)
        ):
            yield start, start + len(value), kind
