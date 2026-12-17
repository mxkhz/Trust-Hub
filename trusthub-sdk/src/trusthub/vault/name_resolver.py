"""Opt-in recognition of names in English correspondence and records."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from trusthub.vault.resolvers import Finding

# Slice the original text throughout. Case folding the entire document would
# move offsets after some Unicode letters. Keep hyphens and apostrophes inside words.
_LETTERS = r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])*"
_WORD = re.compile(
    rf"(?<!\w)(?:(?:[^\W\d_]\.){{1,4}}[^\W\d_]|{_LETTERS}(?:[-'’‐‑]{_LETTERS})*)(?!\w)"
)
_POSSESSIVE = re.compile("['’]s$", re.IGNORECASE)
_SPACE = re.compile(r"[ \t]+|[ \t]*[&^+][ \t]*")


def _terms(words: str) -> frozenset[str]:
    return frozenset(words.split())


_PARTICLES = _terms(
    "al ben bin da de del della den der di do dos du el en la le van von"
)
_ENDINGS = _terms(
    """ab ag bv co corp corporation fz-llc gmbh inc incorporated kg lda limited llc llp lp ltd
    nv oy plc pllc pty pvt sa sarl sas srl sro"""
)
_BUSINESS = _ENDINGS | _terms(
    """agency associates bank brewing brothers bros capital care clinic company consulting
    construction cooperative credit dental design engineering enterprises exchange finance
    financial foundation foods group holdings hospital hotels industries insurance international
    labs law limited logistics medical parts partners pharmacy school service services solutions
    systems technologies technology trading transport trust university works"""
)
# These are frequent boundaries of proper names in notes, dates and form fields.
_BOUNDARY = _terms(
    """a about after all am an and any are as at before but by can could do for from he her here
    him his how i if in is it its me my no not of on or our out please re she so that the their
    there they this to up us v versus vs was we what when where which who why will with would
    im i'm i’m i've i’ve we'll we’ll you'll you’ll we're we’re he's she's they’re they're
    yes you your dear hello hi hey regards thanks thank best sincerely good morning evening
    mon monday tue tuesday wed wednesday thu thursday fri friday sat saturday sun sunday
    jan january feb february mar march apr april may jun june jul july aug august sep sept
    september oct october nov november dec december pm today tomorrow yesterday
    account acct action address admin age agent agreement amount applicant application approved
    authorization bank benefit birth born bug build business callback caller card case category
    change child children city claim claimant client code comment company confidential consent
    contact contract counsel county court credit cust customer date debtor defendant delivery
    department description details dob document driver due email employee employer error exhibit
    fax field file first form full given guest hold holder id information insurance invoice issue
    last legal letter line loan location log login mail manager medical member message minor
    mobile mr mrs ms mx name new note notes number office old order other owner passport patient
    payment period personal phone plaintiff plan policy program property public reason recipient
    ref reference release report request requester required respondent service signature signed
    social source ssn staff start state status steps subject summary supplier support team text
    ticket time total tracking transfer trial type update user vendor visitor witness worker zip
    assistant attorney beneficiary clerk complainant doctor family father husband mother nurse
    parent provider sister wife bot check decision district docket estimated
    general household intake meeting part permanent rates sales self standard
    security senior terms victim volume wire
    cliente find forward inform meet notify reach null true false none
    dr prof judge officer mrn ein iban bic tin"""
)
# In uncapitalized speech a verb or number often tells us where to stop.
_SPEECH = _terms(
    """again also asking asked back been being call called calling came checking currently did
    doing eight else every five following four gave get going got guy had has have having help
    hes into just left looking lost made moved need needs nine now off oh ok one only per ready
    really received removed reported reports right said saw say says see send sent seven since
    six sorry spelled states still sure tell ten thats then three told trying two unable under
    above asks be below between day days done even exactly limit long master mismatch more
    moving num online put review shall showing till until very wait
    weekend well window yep yet
    verified want wanted wants went were withheld without work working writing wrote
    year zero"""
)
_STREET = _terms(
    """avenue ave blvd boulevard circle court ct drive dr lane ln pkwy place pl rd road
    st street way"""
)

_ROLE = re.compile(
    r"\b(?:adjuster|agent|applicant|assistant|aunt|attorney|beneficiary|boss|brother|caller|"
    r"caregiver|child|children|claimant|client|colleague|contact|counsel|customer|dad|daughter|"
    r"defendant|dependent|director|doctor|driver|employee|father|friend|guardian|guest|holder|"
    r"husband|guy|kid|lawyer|lead|manager|member|mom|mother|neighbou?r|nephew|niece|nurse|owner|"
    r"parent|partner|passenger|patient|plaintiff|pt|recipient|rep|resident|respondent|sister|"
    r"son|spouse|staff|tenant|uncle|visitor|wife|witness(?:es)?|worker)s?(?:[- ]in[- ]law)?"
    r"(?: is| are| was)?[ ,:=\-]+$", re.I,
)
_INTRO = re.compile(
    r"\b(?:(?:(?:first|last|given|family|full|sur|fore|[fl])?names?|given|family|signed|"
    r"cardholder|attn|pt|pax|payee|holder|mr|mrs|ms|mx|miss|dr|prof|ofc|sgt)"
    r"(?: on (?:the )?(?:card|file|it))?(?: is| as| was)?[ \t.:=|>'\"\[\-]+|"
    r"(?:i['’]?m|i am|this is|its|it['’]s|me llamo|je m'appelle|named|goes by|ask for|"
    r"hi|hey|hello|hi this|hey this|dear this|soy|called|he['’]?s|she['’]?s|my name['’]s|"
    r"(?:message|text|msg) from|(?:your )?name\?\s*>?)[ ,]+)$", re.I,
)
_ORGANIZATION = re.compile(
    r"\b(?:company|corporation|supplier|vendor|employer|firm|organisation|organization|business|"
    r"contractor|merchant|dba|trading as|works? (?:at|for)|employed by|work(?= *[:=-])|"
    r"(?:sold|bill|ship|remit) to|(?:lawyer|attorney|agent|rep) (?:is )?at)"
    r"(?: name)?(?: is)?[ \t:=|\-]+$", re.I,
)
_VERB = re.compile(
    r"\s+(?:agreed|asked|called|came|can|could|couldn't|did|gave|had|has|is|left|lives|"
    r"moved|needs|paid|reports|said|says|sent|signed|told|wants|was|will|wrote)\b", re.I,
)
_REFERENCE = re.compile(
    r"\b(?:called|contact|dear|except|for|from|hello|hey|hi|met|saw|spoke to|tell|told|"
    r"says|said|to|with|w/|and|regards|thanks|thank you|best|sincerely|cheers|gracias|groet|"
    r"are you)[ ,\n]+$", re.I,
)
_INVERTED = re.compile(r"""(?:["“]|[|;:=\t] *|\b(?:name|last|patient|client) +)$""", re.I)
_CHAT = re.compile(r"(?:\n|^)(?:[-*>] |\[\d[^\]\n]{0,20}\] )?$")
_NUMERIC_ROW = re.compile(r"(?:\d|[=:\t;|/]) *$")
_LOWER_ROLE = re.compile(
    r"(?:\b(?:is|as|are|pt|wife|husband|mom|dad|at|employed by|dba)|[:=-])[ \t]+$", re.I,
)
_SIGNATURE = re.compile(r"(?:^|\n)[-—] $")
_OPPONENT = re.compile(r"\b(?:v|vs|versus)\.? +$", re.I)
_VERSUS = re.compile(r" +(?:v|vs|versus)\.? +\w", re.I)
_DEPARTMENT = re.compile(
    r" in (?:accounts?|accounting|finance|marketing|payroll|sales|shipping|receiving|hr|it)\b",
    re.I,
)
_FIELD_KEY = re.compile(r"""["']?\s*[:=]""")
_PRONOUN = re.compile(r"\b(?:it['’]?s|he['’]?s|she['’]?s|i am|i['’]?m) $", re.I)
_PARTY = re.compile(r"\b(?:called|named|dba) $", re.I)


@dataclass(frozen=True)
class _Word:
    text: str
    start: int
    end: int

    @property
    def key(self) -> str:
        return self.text.casefold().replace(".", "")

    @property
    def capital(self) -> bool:
        return any(c.isupper() for c in self.text)


def _words(text: str) -> list[_Word]:
    words = []
    for match in _WORD.finditer(text):
        value = _POSSESSIVE.sub("", match.group())
        words.append(_Word(value, match.start(), match.start() + len(value)))
    return words


def _joined(previous: _Word, word: _Word, gap: str, *, inverted: bool) -> bool:
    if len(gap) > 3:
        return False
    if gap.startswith(".") and (
        len(previous.text) == 1 or "." in previous.text or previous.key in _BUSINESS
    ):
        gap = gap[1:] or " "
    if gap.startswith(",") and (word.key in _ENDINGS or word.key in {"jr", "sr"} or inverted):
        gap = gap[1:] or " "
    if gap.strip() in {'"', "“", "”"} and word.capital and len(previous.text) > 1:
        return True
    return bool(_SPACE.fullmatch(gap))


def _span(text: str, words: list[_Word], index: int, company: bool) -> int:
    """Return the index after a possible name. Particles cannot end a name."""
    first = words[index]
    end = index + 1
    for j in range(end, min(index + 7, len(words))):
        previous, word = words[j - 1], words[j]
        invert = j == index + 1 and word.capital and bool(
            _INVERTED.search(text[max(0, first.start - 32):first.start])
        )
        if text.startswith("=", word.end) and text[previous.end:word.start] == "&":
            break
        if not _joined(previous, word, text[previous.end:word.start], inverted=invert):
            break
        if word.key in _PARTICLES:
            continue
        if word.key in {"of", "and", "the"} and (
            company or first.key in _BUSINESS
            or any(t.key in _BUSINESS for t in words[j + 1:j + 3])
        ):
            continue
        if not word.capital and first.capital and word.key not in _ENDINGS:
            break
        if (
            (word.key in _BOUNDARY or word.key in _SPEECH)
            and word.key not in _BUSINESS
            and not (len(word.text) == 1 and word.capital)
        ):
            break
        if (
            len(word.text) > 1 and word.text.isupper() and not first.text.isupper()
            and word.key not in _ENDINGS and word.key not in {"ii", "iii", "iv"}
        ):
            break  # field code after a name
        end = j + 1
        if word.key in _ENDINGS:
            break
    return end


def _single(word: _Word, before: str, after: str) -> bool:
    """Look for a column, addressee, speaker or signature around a single word."""
    if re.match(r"[ \t]*\|", after) and re.search(r"(^|[\n|]) *$", before):
        return len(word.text) > (3 if word.text.isupper() else 2)
    if word.text.isupper():
        return bool(
            len(word.text) >= 4
            and before.endswith((";", ","))
            and after.startswith((";", ","))
        )
    return bool(
        _REFERENCE.search(before)
        or _VERB.match(after)
        or re.match(r"\s*\(\d|['’]s\b| +\d\d?:\d\d\b", after)
        or re.search(r"\d\d:\d\d[ \]]+$", before)
        or (not after.strip() and before.endswith(("\n", ". ", " - ")))
        or (after.startswith((",", " - ")) and (_CHAT.search(before) or before.endswith(". ")))
        or (before.endswith(("(", "> ", "| ")) and after.startswith((",", "|", " ", ")")))
        or (before.endswith(('"', "“")) and after.startswith(('"', "”")))
    )


def _likely(
    first: _Word, last: _Word, before: str, after: str, speakers: set[str], company: bool
) -> bool:
    if last.key in _STREET or (first is last and len(first.text) < 2):
        return False
    if (
        _PRONOUN.search(before) and not first.capital
        and len(first.text) > 4 and first.text.endswith(("ing", "ed", "ly"))
    ):
        return False
    if _FIELD_KEY.match(after) and before.endswith(('"', "'")):
        return False
    if _DEPARTMENT.match(after):
        return True
    if company or _INTRO.search(before) or _OPPONENT.search(before) or _VERSUS.match(after):
        return True
    if _ROLE.search(before) and (first.capital or _LOWER_ROLE.search(before)):
        return True
    if _CHAT.search(before) and after.startswith(": ") and (
        before.endswith(("] ", "- ")) or first.key in speakers or len(last.text) == 1
    ):
        return True
    if not first.capital:
        if not after.strip() and (_SIGNATURE.search(before) or len(last.text) == 1):
            return True
        return (
            first is not last and last.key in _BUSINESS
            and len(first.text) > 5 and before.endswith((", ", "\n"))
        )
    if first is last:
        return _single(first, before, after)
    # A row of capitals alone can be a heading. Look for an actual record.
    if first.text.isupper() and last.text.isupper() and last.key not in _ENDINGS:
        if not _NUMERIC_ROW.search(before) and len(first.text) < 4 and len(last.text) < 6:
            return False
        if len(first.text) < 3 and len(last.text) < 4:
            return False
        if after.startswith(("\n", ":")) and not _NUMERIC_ROW.search(before):
            if before.endswith(" ") and len(last.text) >= 5:
                return True
            return bool(re.match(r"\n\d", after))
    return True


class LocalNameResolver:
    """Look for people and organizations without a directory, model or network call.

    Intended for English notes, messages and forms. Combine with PatternResolver for
    identifiers. It cannot reliably distinguish places and headings from proper names.
    """

    name = "local-names"

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def find(self, text: str) -> Iterable[Finding]:
        words = _words(text)
        counts = Counter(m[1].casefold() for m in re.finditer(r"(?m)^([^\W\d_]+): ", text))
        speakers = {k for k, n in counts.items() if n > 1}
        last_name_end = -1
        i = 0
        while i < len(words):
            first = words[i]
            i += 1
            before = text[max(0, first.start - 72):first.start]
            if first.key in _BOUNDARY or first.key in _SPEECH:
                initial = len(first.text) == 1 and text.startswith(".", first.end)
                field = before.endswith((",", "|", ";")) and first.text.istitle()
                named = first.key in {"may", "will", "june", "august"} and _INTRO.search(before)
                institution = first.key in _BUSINESS and text.startswith(" of ", first.end)
                if not first.capital or not (initial or field or named or institution):
                    continue
            # A speaker will often introduce their affiliation immediately afterwards.
            company = bool(
                _ORGANIZATION.search(before)
                and (first.capital or _LOWER_ROLE.search(before))
            ) or (
                last_name_end >= 0 and first.start - last_name_end < 10
                and text[last_name_end:first.start].strip().lower() in {"at", "from", "with"}
            )
            partner = i < len(words) and words[i].key == "and" and bool(_PARTY.search(before))
            j = _span(text, words, i - 1, company or partner)
            last = words[j - 1]
            after = text[last.end:last.end + 55]
            if not _likely(first, last, before, after, speakers, company):
                continue
            business = (
                company or partner or first.key in _BUSINESS or last.key in _BUSINESS
                or "&" in text[first.start:last.end]
            )
            yield Finding(first.start, last.end, "ORG" if business else "PERSON", self.name)
            last_name_end = last.end
            i = j
