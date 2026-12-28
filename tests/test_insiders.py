"""Tests for insider trades. Shapes follow the SEC's documents; people and numbers are made up."""

import datetime as dt
import io
import zipfile

import pandas as pd
import pytest

from marksights.ingest import insiders
from marksights.model import features

D = dt.date


def table(header, *rows):
    return "\n".join("\t".join(row) for row in (header.split(), *rows)) + "\n"


def quarter_zip(forms, owners, trades):
    """A quarterly file. The real one has more tables and columns, which are not read."""
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        archive.writestr("SUBMISSION.tsv", table(
            "ACCESSION_NUMBER FILING_DATE DOCUMENT_TYPE ISSUERCIK REMARKS", *forms))
        archive.writestr("REPORTINGOWNER.tsv", table(
            "ACCESSION_NUMBER RPTOWNERCIK RPTOWNERNAME RPTOWNER_RELATIONSHIP", *owners))
        archive.writestr("NONDERIV_TRANS.tsv", table(
            "ACCESSION_NUMBER NONDERIV_TRANS_SK TRANS_DATE TRANS_CODE TRANS_SHARES"
            " TRANS_PRICEPERSHARE", *trades))
        archive.writestr("NONDERIV_HOLDING.tsv", "ACCESSION_NUMBER\n")
    return content.getvalue()


QUARTER = quarter_zip(
    forms=[
        ("A-1", "31-MAR-2024", "4", "0000000007", 'He said "sold'),
        ("A-2", "02-FEB-2024", "4", "0000000007", ""),
        ("A-3", "02-FEB-2024", "3", "0000000007", ""),  # Form 3 only lists what someone owns
        ("A-4", "02-FEB-2024", "4", "0000000099", ""),  # a company we don't follow
    ],
    owners=[
        ("A-1", "0000000050", "A Trust", "TenPercentOwner"),
        ("A-1", "0000000060", 'Jo "J" Doe', "Director,Officer"),
        ("A-2", "0000000061", "Sam Roe", "OFFICER"),
        ("A-3", "0000000061", "Sam Roe", "OFFICER"),
        ("A-4", "0000000062", "Al Poe", "DIRECTOR"),
    ],
    trades=[
        ("A-1", "902", "28-MAR-2024", "S", "50.00", "101.25"),
        ("A-1", "901", "27-MAR-2024", "P", "100.00", ""),
        ("A-1", "903", "28-MAR-2024", "F", "10.00", "101.25"),  # shares withheld for tax
        ("A-2", "904", "01-FEB-2024", "A", "10.00", "0"),  # a share award
        ("A-4", "905", "01-FEB-2024", "P", "10.00", "5"),
    ],
)


def form_xml(cik=7, owner=60, code="P", day="2024-04-02", officer="true"):
    return f"""<?xml version="1.0"?>
<ownershipDocument>
  <documentType>4</documentType>
  <issuer><issuerCik>{cik:010d}</issuerCik></issuer>
  <reportingOwner>
    <reportingOwnerId><rptOwnerCik>0000000050</rptOwnerCik></reportingOwnerId>
    <reportingOwnerRelationship><isTenPercentOwner>1</isTenPercentOwner></reportingOwnerRelationship>
  </reportingOwner>
  <reportingOwner>
    <reportingOwnerId><rptOwnerCik>{owner:010d}</rptOwnerCik></reportingOwnerId>
    <reportingOwnerRelationship>
      <isDirector>0</isDirector><isOfficer>{officer}</isOfficer>
    </reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionDate><value>{day}</value></transactionDate>
      <transactionCoding><transactionCode>M</transactionCode></transactionCoding>
    </nonDerivativeTransaction>
    <nonDerivativeTransaction>
      <transactionDate><value>{day}</value></transactionDate>
      <transactionCoding><transactionCode>{code}</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>100</value></transactionShares>
        <transactionPricePerShare><footnoteId id="F1"/></transactionPricePerShare>
      </transactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>""".encode()


def test_quarterly_file_keeps_our_companies_and_open_market_trades():
    filings, trades = insiders.parse_quarter(QUARTER, {7})
    assert list(filings["accession_no"]) == ["A-1", "A-2"]
    assert list(zip(trades["line"], trades["code"], trades["trade_date"], strict=True)) == [
        (1, "P", D(2024, 3, 27)), (2, "S", D(2024, 3, 28)),
    ]
    assert trades["shares"].tolist() == [100, 50]
    assert pd.isna(trades.loc[0, "price"])


def test_a_form_counts_from_the_day_after_it_was_filed():
    filings, trades = insiders.parse_quarter(QUARTER, {7})
    assert filings.loc[0, "available_at"] == D(2024, 4, 1)
    assert set(trades["available_at"]) == {D(2024, 4, 1)}
    filings, trades = insiders.parse_form(form_xml(), "A-9", D(2024, 4, 3), "4")
    assert filings.loc[1, "available_at"] == trades.loc[0, "available_at"] == D(2024, 4, 4)


def test_a_joint_form_counts_once_for_the_person_in_office():
    filings, _ = insiders.parse_quarter(QUARTER, {7})
    first = filings.iloc[0]
    assert (first["owner_cik"], first["is_director"], first["is_officer"]) == (60, True, True)
    filings, _ = insiders.parse_form(form_xml(), "A-9", D(2024, 4, 3), "4")
    first = filings.iloc[0]
    assert len(filings) == 1
    assert (first["owner_cik"], first["is_director"], first["is_officer"]) == (60, False, True)


def test_single_form_has_the_same_shape_as_the_quarterly_file():
    filings, trades = insiders.parse_form(form_xml(), "A-9", D(2024, 4, 3), "4")
    assert list(filings.columns) == insiders.FILING_COLUMNS
    assert list(trades.columns) == insiders.TRADE_COLUMNS
    assert trades.loc[0, ["line", "code", "trade_date", "shares"]].tolist() == [
        1, "P", D(2024, 4, 2), 100,
    ]
    assert pd.isna(trades.loc[0, "price"])  # only a footnote


def test_quarterly_links_are_read_from_the_page():
    page = """<a href="/files/new/2026q3_form345.zip">x</a> <a href='/files/old/2012q1_form345.zip'>
              <a href="https://www.sec.gov/files/insider_transactions_readme.pdf">"""
    assert insiders.find_quarters(page) == {
        "2012q1": "https://www.sec.gov/files/old/2012q1_form345.zip",
        "2026q3": "https://www.sec.gov/files/new/2026q3_form345.zip",
    }
    assert insiders.quarter_end("2026q3") == D(2026, 9, 30)


def test_form_address_is_the_data_and_not_the_page_for_people():
    url = insiders.form_url(7, "0000000007-24-000001", "xslF345X05/form4.xml")
    assert url == "https://www.sec.gov/Archives/edgar/data/7/000000000724000001/form4.xml"
    with pytest.raises(ValueError):
        insiders.form_url(7, "0000000007-24-000001", "scan.pdf")


WHEN = pd.Timestamp("2024-06-28")


def look(*rows):
    """rows: owner, code, trade date. Every form is public two days later."""
    known = pd.DataFrame(rows, columns=["owner_cik", "code", "trade_date"])
    known["trade_date"] = pd.to_datetime(known["trade_date"])
    known["available_at"] = known["trade_date"].fillna(WHEN) + pd.Timedelta(days=2)
    return features.insider_features(known.assign(cik=7), WHEN).loc[7]


def test_people_are_counted_and_not_their_trades():
    found = look((1, "P", "2024-05-01"), (1, "P", "2024-05-02"), (2, "P", "2024-03-01"),
                 (3, "S", "2024-04-01"), (4, "P", "2023-11-01"))
    assert found["insider_buyers"] == 2  # person 4 bought more than 6 months ago
    assert found["insider_balance"] == pytest.approx(1 / 3)


def test_selling_is_compared_with_what_is_usual_for_the_company():
    before = [(p, "S", day) for p in (1, 2)
              for day in ("2023-10-02", "2023-04-03", "2022-10-04", "2022-04-05")]
    assert look(*before, (1, "S", "2024-05-01"), (2, "S", "2024-05-01"))["insider_selling"] == 0
    more = [(p, "S", "2024-05-01") for p in (1, 2, 3, 4)]
    assert look(*before, *more)["insider_selling"] == 2


def test_habits_are_ignored():
    habit = [(1, "S", f"{year}-05-10") for year in (2021, 2022, 2023, 2024)]
    found = look(*habit, (2, "P", "2024-05-10"))
    assert found["insider_balance"] == 1
    assert found["insider_selling"] == 0
    assert look(*habit[1:], (2, "P", "2024-05-10"))["insider_balance"] == 0  # two years is no habit


def test_no_trades_is_neutral_but_no_forms_is_unknown():
    assert look((1, None, None)).tolist() == [0, 0, 0]
    old = pd.DataFrame({"cik": [7], "owner_cik": [1], "code": ["S"],
                        "trade_date": [pd.Timestamp("2022-01-03")],
                        "available_at": [pd.Timestamp("2022-01-05")]})
    assert features.insider_features(old, WHEN).empty
