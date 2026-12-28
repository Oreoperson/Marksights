"""Tests for marksights.reports. Claude is replaced by a fake, so nothing is sent or paid for."""

import ast
import datetime as dt
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from reportlab.pdfgen import canvas

from marksights.reports import extract, read
from marksights.reports.extract import Report, ReportError, Source

COVER = [
    "Example Securities - Equity Research",
    "14 December 2026",
    "Acme Corp (ACME US)",
    "Rating: Overweight (from Neutral)",
    "We raise our price target to $250 from $230.",
    "Closing price on 11 December: $200.00",
    "Our 12-month target uses 25x forward earnings.",
    "The board also approved a buyback of 40 million shares.",
]
TABLE = [
    "Forecasts, year to December",
    "Revenue (USD m) 10,400 11,250 12,300",
    "Free cash flow (USD m) (120) 85 310",
    "We expect the new factory to lift margins from the second",
    "half of next year. A slower housing market is the main risk.",
]


def make_pdf(*pages, password=None):
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, encrypt=password)
    for lines in pages:
        for i, line in enumerate(lines):
            pdf.drawString(50, 780 - 20 * i, line)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


PDF = make_pdf(COVER, TABLE)


def source(quote, page=1):
    return {"quote": quote, "page": page}


def answer(**changes):
    """What Claude would return for the PDF above, if it read it correctly."""
    report = {
        "company": "Acme Corp",
        "ticker": "ACME US",
        "broker": "Example Securities",
        "published": {"date": "2026-12-14", "source": source("14 December 2026")},
        "rating": {
            "as_written": "Overweight",
            "call": "Buy",
            "source": source("Rating: Overweight (from Neutral)"),
        },
        "price_target": {
            "value": 250,
            "currency": "USD",
            "source": source("We raise our price target to $250 from $230."),
        },
        "price_then": {
            "value": 200,
            "currency": "USD",
            "source": source("Closing price on 11 December: $200.00"),
        },
        "horizon_months": 12,
        "projections": [
            {
                "metric": "Revenue",
                "period": "FY2027E",
                "value": 11250,
                "unit": "USD millions",
                "source": source("Revenue (USD m) 10,400 11,250 12,300", 2),
            }
        ],
        "reasons": [
            {
                "summary": "A new factory should lift margins.",
                "source": source("new factory to lift margins from the second half of next year", 2),
            }
        ],
        "risks": [],
    }
    return Report.model_validate(report | changes)


@pytest.fixture(scope="module")
def pages():
    return extract.read_pages(PDF)


def test_a_correct_reading_is_kept_whole(pages):
    report, dropped = extract.confirm(answer(), pages)
    assert dropped == []
    assert report == answer()


def test_an_invented_quote_is_thrown_away(pages):
    invented = {"value": 300, "currency": "USD", "source": source("Our price target is $300.")}
    report, dropped = extract.confirm(answer(price_target=invented), pages)
    assert report.price_target is None
    assert dropped == ["price target 300"]
    assert report.rating  # the rest is still good


def test_a_real_quote_with_the_wrong_number_is_thrown_away(pages):
    wrong = {
        "value": 350,
        "currency": "USD",
        "source": source("We raise our price target to $250 from $230."),
    }
    report, _ = extract.confirm(answer(price_target=wrong), pages)
    assert report.price_target is None


def test_a_rating_word_must_be_in_its_quote(pages):
    wrong = {"as_written": "Underweight", "call": "Sell", "source": source("Rating: Overweight")}
    report, _ = extract.confirm(answer(rating=wrong), pages)
    assert report.rating is None


def test_a_date_must_match_its_quote(pages):
    wrong = {"date": "2025-12-14", "source": source("14 December 2026")}
    report, _ = extract.confirm(answer(published=wrong), pages)
    assert report.published is None


def test_a_wrong_page_number_is_corrected(pages):
    quote = Source(quote="Revenue (USD m) 10,400 11,250 12,300", page=1)
    assert extract.find_quote(quote, pages) == 2


def test_quotes_survive_line_breaks_and_joined_letters():
    pages = ["The company\u2019s \ufb01rst-\nquarter pro\ufb01t\nrose  sharply"]
    quote = Source(quote="The company's first-quarter profit rose sharply", page=1)
    assert extract.find_quote(quote, pages) == 1


def test_a_short_quote_must_be_a_whole_word():
    pages = ["a buyback of shares", "Rating Buy"]
    assert extract.find_quote(Source(quote="Buy", page=1), pages) is None
    assert extract.find_quote(Source(quote="Buy", page=2), pages) == 2
    assert extract.find_quote(Source(quote="", page=1), pages) is None


@pytest.mark.parametrize(
    ("value", "quote", "expected"),
    [
        (11250, "Revenue 10,400 11,250", True),
        (-120, "Free cash flow (120) 85", True),
        (-85, "Free cash flow (120) 85", False),
        (0.5, "growth of .5%", True),
        (2027, "in 2026-2027", True),
        (25, "a target of $250", False),
        (-3.5, "margin change \u22123.5%", True),
    ],
)
def test_numbers_are_matched_whole_and_with_their_sign(value, quote, expected):
    assert extract.has_number(value, quote) == expected


def test_unreadable_files_say_why():
    with pytest.raises(ReportError, match="not a readable PDF"):
        extract.read_pages(b"this is a web page, not a PDF")
    with pytest.raises(ReportError, match="only pictures"):
        extract.read_pages(make_pdf([]))
    with pytest.raises(ReportError, match="protected"):
        extract.read_pages(make_pdf(COVER, password="secret"))


class FakeClaude:
    """Stands in for anthropic.Anthropic and remembers what it was sent."""

    def __init__(self, report, stop_reason="end_turn"):
        self.beta = SimpleNamespace(messages=self)
        self.requests = []
        self.message = SimpleNamespace(
            parsed_output=report,
            stop_reason=stop_reason,
            model=extract.MODEL,
            usage=SimpleNamespace(input_tokens=50_000, output_tokens=5_000),
        )

    def stream(self, **request):
        self.requests.append(request)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def get_final_message(self):
        return self.message


def test_a_refused_or_cut_off_answer_is_never_used():
    for reason in ("refusal", "max_tokens", "schema_enforcement_failed"):
        with pytest.raises(ReportError, match=reason):
            extract.ask_claude(PDF, FakeClaude(answer(), reason))


@pytest.mark.parametrize(
    ("written", "ours"),
    [("AAPL US", "AAPL"), ("$aapl", "AAPL"), ("BRK.B", "BRK-B"), ("BRK/B", "BRK-B"), (None, None)],
)
def test_tickers_are_written_our_way(written, ours):
    assert read.clean_ticker(written) == ours


def test_findings_keep_their_quote_and_page():
    rows = read.findings(answer())
    assert [row[0] for row in rows] == ["rating", "date", "target", "price", "projection", "reason"]
    assert rows[2] == (
        "target",
        "Price target",
        None,
        250,
        "USD",
        "We raise our price target to $250 from $230.",
        1,
    )


def test_model_code_never_imports_the_report_reader():
    """Hard rule 1. Analyst views must have no way into the features."""
    root = Path(extract.__file__).parents[1]
    files = [*(root / "model").glob("*.py"), *(root / "ingest").glob("*.py")]
    assert len(files) > 5
    for file in files:
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [f"{node.module}.{a.name}" for a in node.names]
            banned = ("marksights.reports", "marksights.compare")
            assert not any(name.startswith(banned) for name in names), file.name


def test_report_dates_are_dates():
    assert answer().published.date == dt.date(2026, 12, 14)
