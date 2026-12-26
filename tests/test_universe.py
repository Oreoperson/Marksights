"""Tests for marksights.ingest.universe."""

import datetime as dt

import httpx
import pandas as pd
import pytest

from marksights.ingest import universe

D = dt.date

# A tiny made-up index. Today's members:
CURRENT = ["AAPL", "MSFT", "NEWCO", "BRK.B"]

# Change log, newest first, like Wikipedia's.
#   2024-06-01  NEWCO replaced OLDCO
#   2020-03-01  MSFT replaced GONE
#   2019-05-01  DEAD was removed, nobody added that day
CHANGES = pd.DataFrame(
    {
        "effective_date": [D(2024, 6, 1), D(2020, 3, 1), D(2019, 5, 1)],
        "added": ["NEWCO", "MSFT", None],
        "removed": ["OLDCO", "GONE", "DEAD"],
    }
)


def test_normalize_dot_to_dash():
    assert universe.normalize_ticker("BRK.B") == "BRK-B"


def test_normalize_leaves_plain_tickers_alone():
    assert universe.normalize_ticker("AAPL") == "AAPL"


def test_members_today_are_current_list():
    assert universe.members_as_of(CURRENT, CHANGES, D(2025, 1, 1)) == set(CURRENT)


def test_change_on_the_day_has_already_happened():
    members = universe.members_as_of(CURRENT, CHANGES, D(2024, 6, 1))
    assert "NEWCO" in members
    assert "OLDCO" not in members


def test_day_before_a_change_sees_the_old_member():
    members = universe.members_as_of(CURRENT, CHANGES, D(2024, 5, 31))
    assert "OLDCO" in members
    assert "NEWCO" not in members


def test_going_further_back_undoes_more_changes():
    members = universe.members_as_of(CURRENT, CHANGES, D(2020, 1, 1))
    assert members == {"AAPL", "BRK.B", "OLDCO", "GONE"}


def test_blank_added_is_skipped():
    members = universe.members_as_of(CURRENT, CHANGES, D(2019, 1, 1))
    assert members == {"AAPL", "BRK.B", "OLDCO", "GONE", "DEAD"}
    assert None not in members


def test_all_tickers_since_includes_companies_that_left():
    tickers = universe.all_tickers_since(CURRENT, CHANGES, D(2019, 6, 1))
    assert tickers == {"AAPL", "MSFT", "NEWCO", "BRK.B", "OLDCO", "GONE"}


def test_all_tickers_since_excludes_companies_gone_before_start():
    tickers = universe.all_tickers_since(CURRENT, CHANGES, D(2019, 6, 1))
    assert "DEAD" not in tickers


def test_ticker_that_left_and_came_back():
    # BACK left in 2018 and rejoined in 2022, so it was out in 2020 and in before 2018.
    changes = pd.DataFrame(
        {
            "effective_date": [D(2018, 1, 1), D(2022, 1, 1)],  # oldest first on purpose
            "added": [None, "BACK"],
            "removed": ["BACK", None],
        }
    )
    assert universe.members_as_of(["BACK"], changes, D(2020, 1, 1)) == set()
    assert universe.members_as_of(["BACK"], changes, D(2017, 1, 1)) == {"BACK"}


MEMBERS_PAGE = """
<table><tr><th>Something</th><th>Else</th></tr><tr><td>1</td><td>2</td></tr></table>
<table><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>Date added</th>
<th>CIK</th></tr>
<tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>Financials</td>
<td>2010-02-16</td><td>0001067983</td></tr></table>"""

# Same headings as the live page on 2026-12-21, including the trailing Refs column.
CHANGES_PAGE = """
<table><thead>
<tr><th rowspan="2">Effective Date</th><th colspan="2">Added</th>
<th colspan="2">Removed</th><th rowspan="2">Reason</th><th rowspan="2">Refs</th></tr>
<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr></thead><tbody>
<tr><td>June 1, 2024</td><td>NEWCO[3]</td><td>New Co</td><td>OLDCO</td><td>Old Co</td>
<td>x</td><td></td></tr>
<tr><td>May 1, 2019</td><td></td><td></td><td>DEAD</td><td>Dead Inc</td><td>x</td><td></td></tr>
<tr><td>no date</td><td>AAA</td><td>A</td><td>BBB</td><td>B</td><td>x</td><td></td></tr>
</tbody></table>"""


def fetch(members_page, changes_page):
    def handler(request):
        page = changes_page if "Historical" in request.url.path else members_page
        return httpx.Response(200, text=page)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        return universe.fetch_wikipedia_tables(client)


def test_fetch_reads_both_pages(capsys):
    current, changes = fetch(MEMBERS_PAGE, CHANGES_PAGE)
    assert list(current["ticker"]) == ["BRK.B"]
    assert int(current.loc[0, "cik"]) == 1067983
    assert current.loc[0, "added_on"].date() == D(2010, 2, 16)
    assert list(changes["effective_date"]) == [D(2024, 6, 1), D(2019, 5, 1)]
    assert list(changes["added"]) == ["NEWCO", None]
    assert list(changes["removed_name"]) == ["Old Co", "Dead Inc"]
    assert "Skipped 1 index changes" in capsys.readouterr().out


def test_changed_page_gives_a_clear_error():
    with pytest.raises(ValueError, match="Effective Date.*Found.*Symbol"):
        fetch(MEMBERS_PAGE, MEMBERS_PAGE)
