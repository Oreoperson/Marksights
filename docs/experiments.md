# Model experiments

Every version we test, including the failures. The more versions you try, the more
likely one looks good by luck, so this list keeps us honest. All scores are for
2019 to 2024. The hold-out year, 2025, stays unscored until the end.

- **Log loss:** lower is better. "Past averages" is the score to beat.
- **Rank IC:** did higher scores go with higher returns? 0 is luck.

| # | Date | Version | Log loss | Past averages | Rank IC | Years above 0 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-12-26 | LightGBM, company and economy features | 1.1141 | 1.1010 | 0.045 | 5 of 6 |
| 1b | 2026-12-26 | Logistic regression, same features | 1.1526 | 1.1010 | -0.052 | 1 of 6 |
| 2 | | LightGBM, company features only, mixed with past averages ("lightgbm") | to run | | | |
| 2b | | The same without mixing ("unmixed") | to run | | | |
| 2c | | The same as 2, plus economy features ("with economy") | to run | | | |

**Why mixing:** version 1 ranked companies slightly better than luck, but its
probabilities were worse than past averages. That means it was too sure of itself.
Version 2 practises on its own training years to learn how far to trust itself. In 8
made-up markets, mixing improved the log loss every time and left the ranking alone.

**Why no economy features:** the economy is the same for every company in a month, so
on its own it can't say which one beats its sector. This is a guess to be tested: in
the made-up markets it made almost no difference either way. 2c checks it on real data.

**Decided before running:** version 2 stays the main model unless 2c beats it clearly
on both log loss and rank IC.
