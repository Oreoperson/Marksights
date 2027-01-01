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
| 2 | 2026-12-26 | LightGBM, company features only, mixed with past averages | 1.0944 | 1.1010 | -0.017 | 2 of 6 |
| 2b | 2026-12-26 | The same without mixing | 1.1192 | 1.1010 | -0.017 | 2 of 6 |
| **2c** | 2026-12-26 | The same as 2, plus economy features (**in use**) | 1.0922 | 1.1010 | 0.039 | 5 of 6 |
| 2d | 2026-12-26 | Logistic regression, company features only | 1.1072 | 1.1010 | -0.045 | 2 of 6 |

**Why mixing:** version 1 ranked companies slightly better than luck, but its
probabilities were worse than past averages. That means it was too sure of itself.
Version 2 practises on its own training years to learn how far to trust itself. In 8
made-up markets, mixing improved the log loss every time and left the ranking alone.

**Why no economy features:** the economy is the same for every company in a month, so
on its own it can't say which one beats its sector. This is a guess to be tested: in
the made-up markets it made almost no difference either way. 2c checks it on real data.

**Decided before running:** version 2 stays the main model unless 2c beats it clearly
on both log loss and rank IC.

**Outcome:** 2c beat it on both, so the economy features are back and the guess was
wrong. Its rank IC beat version 2's in 5 of 6 years. A likely reason is that the economy
changes which companies do well, and trees can learn such combinations.

**What the model can and can't do:** its probabilities beat past averages, but its rank
IC of 0.039 is give or take 0.060, so it has not shown that it can tell winners from
losers. Its edge seems to come from knowing which companies are likely to move a lot
either way. Companies that left the index and have no prices may also flatter it.

**Decision:** stop changing the model for now. Trying more versions on the same six
years would mostly find luck.

**New rule for the verdict, 2026-12-28:** the top 30% of the index are Buys and the bottom
30% are Sells. Before, one outcome had to lead by 10 points, and with real data that almost
never happened, so nearly every company got "No clear view". The model itself is unchanged.
The cut-offs were chosen before seeing any result, and they are not to be tuned. Training now
prints what the Buys and Sells returned in each test year. A call for every company doesn't
mean a better model: if the gap between Buys and Sells could be luck, the page says so.

## Version 3: learn the order, and compare within sectors

Written on 2026-12-28, before it saw any real score.

**What changes**
- Company features are ranked within the sector, because the question is who beats the
  sector. Version 2c ranks them in the whole index.
- It learns each company's place that month, so beating the sector by 60 points counts for
  more than beating it by 11. Version 2c only sees three groups.
- The score is the average of five boosted trees and a straight-line model.
- The settings of the trees are the same as before. Nothing was tuned.

**The rule for switching:** version 3 replaces 2c only if, over 2019 to 2024, its rank IC and
its gap between Buys and Sells are both higher, and its log loss beats past averages. If not,
2c stays and version 3 goes in the table as a failure.

**In made-up markets** (4 with a weak pattern, 4 without) it found nothing where there was
nothing. Where there was a pattern it scored about the same as 2c: 0.109 against 0.096,
which is well within luck. So only real data can say whether it is better.
These markets also showed that its first probabilities were far too sure in years with
little training data. That was fixed before any real run.

## Version 4: insider trades

Written on 2026-12-28, before it saw any real score.

**New inputs:** what a company's own directors and officers did with its shares in the last
6 months, from SEC forms 4 and 5. Only trades on the open market count.
- How many of them bought.
- Whether more of them bought or sold.
- Whether more of them sold than is usual for that company, compared with the 2 years before.

**Why these three:** [Cohen, Malloy and Pomorski](https://www.nber.org/papers/w16454.pdf) found
that insider trades predicted returns, in large companies too, but not the trades of people who
trade in the same month every year. So those people are left out. The inputs count people and
not dollars, because these forms contain typing mistakes in prices and amounts. That study used
older data, so the effect may be weaker today.

**The test:** 2c and version 3 are each run again with the three inputs added ("lightgbm+ins" and
"ranker+ins"). Nothing else changes.

**The rule for switching:** first decide between 2c and version 3 with the rule above. Then
compare only the winner with its own version that has insider trades. Insider trades stay if
rank IC and the gap between Buys and Sells are both higher over 2019 to 2024, and log loss
beats past averages. The other pair is printed for information and decides nothing: with four
models to choose from, the best one is partly the luckiest one.
