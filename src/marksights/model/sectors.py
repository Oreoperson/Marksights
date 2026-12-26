"""Which sector ETF to compare a company with."""

from __future__ import annotations

MARKET = "SPY"

ETF = {
    "Materials": "XLB",
    "Communication Services": "XLC",
    "Energy": "XLE",
    "Financials": "XLF",
    "Industrials": "XLI",
    "Information Technology": "XLK",
    "Consumer Staples": "XLP",
    "Real Estate": "XLRE",
    "Utilities": "XLU",
    "Health Care": "XLV",
    "Consumer Discretionary": "XLY",
}

# Wikipedia only gives sectors for today's members. For companies that left, use
# the industry code (SIC) from their SEC filings. The longest match wins.
SIC_ETF = {
    "10": "XLB", "12": "XLE", "13": "XLE", "14": "XLB", "15": "XLY", "16": "XLI", "17": "XLI",
    "20": "XLP", "21": "XLP", "22": "XLY", "23": "XLY", "24": "XLB", "25": "XLY", "26": "XLB",
    "27": "XLC", "28": "XLB", "283": "XLV", "284": "XLP", "29": "XLE", "30": "XLB", "31": "XLY",
    "32": "XLB", "33": "XLB", "34": "XLI", "35": "XLI", "357": "XLK", "36": "XLI", "366": "XLK",
    "367": "XLK", "37": "XLI", "371": "XLY", "38": "XLI", "384": "XLV", "385": "XLV", "39": "XLY",
    "40": "XLI", "42": "XLI", "44": "XLI", "45": "XLI", "46": "XLE", "47": "XLI", "48": "XLC",
    "49": "XLU", "495": "XLI", "50": "XLI", "5047": "XLV", "51": "XLI", "5122": "XLV", "514": "XLP",
    "52": "XLY", "53": "XLY", "54": "XLP", "55": "XLY", "56": "XLY", "57": "XLY", "58": "XLY",
    "59": "XLY", "5912": "XLP", "60": "XLF", "61": "XLF", "62": "XLF", "63": "XLF", "64": "XLF",
    "65": "XLRE", "67": "XLF", "6798": "XLRE", "70": "XLY", "72": "XLY", "73": "XLI", "737": "XLK",
    "75": "XLY", "78": "XLC", "79": "XLY", "80": "XLV", "82": "XLY", "87": "XLI",
}  # fmt: skip


def etf_for(sector: str | None, sic: str | None) -> str:
    if sector in ETF:
        return ETF[sector]
    for length in (4, 3, 2):
        if isinstance(sic, str) and sic[:length] in SIC_ETF:
            return SIC_ETF[sic[:length]]
    return MARKET
