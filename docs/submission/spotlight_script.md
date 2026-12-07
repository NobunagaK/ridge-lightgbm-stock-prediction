# Weekly Stock Return Prediction and Ranking

## Recording checklist

- **Presenter and group.** Zefeng CHEN, CS5487_Individual. Use the video display title **Group Individual: Weekly Stock Return Prediction and Ranking**. The opening names the presenter and group aloud.
- **Recording files.** For Keynote on Mac, download the [native Keynote package](spotlight_keynote_mac.zip), unzip it in Finder, and open **Weekly Stock Ranking.key**. Each slide is a full-page image with editable presenter notes. The optional **Keynote-Local-Build** folder contains slide images, notes and local creation instructions. The [editable PowerPoint deck](spotlight.pptx) supports changes to chart data. The [image-based PowerPoint deck](spotlight_keynote.pptx) preserves the slide layout and includes the same presenter notes. On GitHub, choose **Download raw file**. The [slide PDF preview](spotlight.pdf), [one-page reading script](spotlight_script_one_page.pdf) and [presentation handout](spotlight_handout.pdf) are available separately.
- **Camera and sound.** Record with the camera on and microphone enabled. Preview every slide with the camera overlay and place it where it covers no title, figure or conclusion.
- **Timing.** This script has **450 spoken words**, counted by spaces. The current estimate is **about 4:15**, including the Cisco and General Motors examples. An earlier, shorter version was actually recorded at **3:48**. The current estimate is not a measured recording time. Rehearse this version and confirm that the exported video is at most **5:00**.
- **Delivery.** Read only the six passages under *Spoken*. Titles, cues, the checklist and evidence references are not spoken. Say “rank eye-see” for Rank IC and say the letters in SPSA. Emphasise the conclusions rather than reading every decimal on screen.
- **Submission.** Save the recording locally as `CS5487_Individual_Weekly_Stock_Return_Prediction_and_Ranking.mp4`. Upload the camera-on video to **CS5487 Project Presentations [assignments]** as instructed on the [Canvas presentation page](https://cityu-dg.instructure.com/courses/806/assignments/3169).

## Six-slide script

### Slide 1 · The question

*Cue, not spoken.* Open on camera and name yourself and the group. Indicate the question about choosing ten of fifty stocks.

**Spoken**

Hello, I’m Zefeng Chen from Group Individual. If you could buy ten of fifty stocks next week, which ten would you choose?

I tested whether Ridge and LightGBM could make that choice using past prices and trading volume.

### Slide 2 · Experiment design

*Cue, not spoken.* Trace the development and test periods. Identify the retrospective candidate list, then the matching feature sets and four forward validation folds.

**Spoken**

I selected fifty stocks using 2015 liquidity and a later S&P 500 list. That introduces survivorship bias. Each week’s features used only information available at the time.

Ridge fits a linear model, while LightGBM uses decision trees. I compared them on three feature sets across four forward validation folds, for 192 fits. I froze the model choices before final training, then tested them on 104 weeks in 2024 and 2025.

### Slide 3 · Ranking accuracy

*Cue, not spoken.* Indicate the near-zero averages, the 52–52 split and the confidence interval crossing zero. Use the Cisco and General Motors examples to explain individual ranking errors, then distinguish all-stock Rank IC from top-ten portfolio returns.

**Spoken**

Both models used fifteen features in the main comparison. Rank IC measures how closely predicted and actual return rankings agree.

Both models averaged near zero. Each led in exactly 52 weeks. LightGBM’s average advantage was just 0.004, and the confidence interval crossed zero.

In the first test week, LightGBM had a positive Rank IC, yet it predicted a gain for Cisco, which fell. In April, it put General Motors eighth from the bottom, yet the stock finished near the middle, at twenty-fifth. These examples show what a ranking error looks like for an individual stock.

How, then, could the portfolios make money? Rank IC covers all fifty stocks. Portfolio returns depend on the ten we buy and how much they move.

### Slide 4 · Trading costs

*Cue, not spoken.* Point to the equal-weight benchmark, then the middle and right bar groups. The exact Ridge-minus-benchmark gaps are +2.84 and −20.42 percentage points. The spoken figures are rounded. The one-week LightGBM example is the 29 April–6 May 2024 holding.

**Spoken**

Holding all fifty stocks equally returned about 52 percent before fees.

Look at the middle and right bars. At ten basis points per trade, Ridge led the equal-weight benchmark by nearly three percentage points. At twenty-five basis points, the benchmark led by about twenty points. It traded much less.

In one LightGBM week, a small gain became a loss after fees.

### Slide 5 · Powell-inspired post-training

*Cue, not spoken.* Introduce policy-function approximation before naming the two update methods. Point to their negative mean differences and the intervals crossing zero. The five seeds share the same 104 market weeks and are not five independent holdouts.

**Spoken**

Ridge learns to predict returns. Our goal was to rank stocks. Could training directly for ranking help?

I used Powell’s policy-function approximation framework. The policy scores each stock with a linear rule. Starting from Ridge, I tested two ways to adjust its fifteen weights using a ranking reward: policy gradient and SPSA.

Both trailed a supervised Ridge refit by about 0.02 in average Rank IC. All five seeds trailed, and both intervals crossed zero. We found no reliable improvement.

### Slide 6 · What could we test next?

*Cue, not spoken.* Point to 0.84 as a correlation between inputs. Describe the earnings-surprise example as a hypothesis, and the proposed experiment as a future test of predictive value. Finish facing the camera.

**Spoken**

The twenty-day return and the gap from the moving average had a training correlation of 0.84. They captured overlapping information. Why the rankings were weak remains open.

Consider two stocks that rose equally: one after an earnings surprise, the other under temporary buying pressure. Their next-week returns could differ.

On fresh weeks, I would test whether adding earnings surprises already public at the signal date improves ranking. That would test predictive value. Establishing causality would require a separate study.

Thank you.

## Sources and figures for rehearsal

| Slide | What the evidence supports |
| --- | --- |
| 1–2 | The [panel audit](../../results/stock-ranking-02/tables/T1.csv), [validation grid](../../results/stock-ranking-02/tables/T2.csv) and [frozen protocol](../../results/stock-ranking-02/evidence/frozen_protocol.yaml) document the market data, 192 fits and timing. The 50 issuers were selected using 2015 liquidity from a November 2026 S&P 500 list, introducing survivorship bias. Jansen, *Machine Learning for Trading*, 3rd ed., §§6.5, 11.2 and 12.2, describes the validation and model families. The retained pre-test access status is a self-declaration, not independent proof of prior exposure history. |
| 3 | [Per-model IC](../../results/stock-ranking-02/tables/T3.csv), the [paired comparison](../../results/stock-ranking-02/tables/T4.csv) and [weekly differences](../../results/stock-ranking-02/trace/T4_weekly.csv) support the near-zero means and 52–52 split. The 95% interval for LightGBM minus Ridge is [−0.03965, +0.03930]. The [selected weeks](../../results/stock-ranking-02/cases/selections.json) are closest to their positive or negative within-sign median IC. [Stock illustrations](../../results/stock-ranking-02/cases/stock_examples.csv) are chosen within those weeks by proximity to the median LightGBM absolute rank error. Cisco's 29 December 2023 signal entered on 2 January 2024 and exited on 8 January. LightGBM forecast +0.1001%, while Cisco returned −0.6989%. General Motors' 5 April 2024 signal entered on 8 April and exited on 15 April. Its predicted ascending rank was 8 and realised rank was 25. These are illustrations, not independent evidence of overall superiority. |
| 4 | [Cumulative return by fee](../../results/stock-ranking-02/tables/T5.csv) and the [registered weekly cases](../../results/stock-ranking-02/cases/selections.json) supply the portfolio results. All-stock equal weight returned 52.1941% before fees. Ridge minus that benchmark was +2.84 percentage points at 10 bp and −20.42 at 25 bp. One basis point is 0.01% of traded value, charged on each purchase and sale. The LightGBM holding from 29 April to 6 May 2024 returned +0.1392% at 0 bp and −0.0409% at 10 bp. These are independent fee-scenario accounts. The [holding-return definition](../../results/stock-ranking-02/cases/weekly_cost_definition.json) includes entry fees and excludes the next holding's entry fee for this nonterminal week. |
| 5 | Powell, *Reinforcement Learning and Stochastic Optimization*, §§2.2.1, 12.2.3, 12.5 and 12.9, supplies the modelling and policy-search framework. Gaussian scores, the Rank IC reward, KL penalty and PG leave-one-out baseline are project choices. The [primary outcomes](../../results/stock-ranking-02/extension/outcomes.json) and [paired intervals](../../results/stock-ranking-02/extension/bootstrap_results.json) give PG −0.02006 [−0.04952, +0.01317] and SPSA −0.02072 [−0.04969, +0.01220], against supervised Ridge refitting on the available history. Both intervals use 97.5% coverage after adjustment for two comparisons. Both methods had 0/5 seeds above the supervised refit. The five seeds share the same 104 market weeks. Negative point estimates do not establish inferiority when the paired intervals include zero. C-SUP independently reselects its penalty and refits its intercept, so the comparison does not isolate a single causal mechanism. |
| 6 | The [training feature heatmap](../../results/stock-ranking-02/eda/02_feature_spearman.png) and the training-data discussion in the [detailed report](report_full.pdf) document the 0.8371 Spearman correlation between the 20-day return and 20-day moving-average gap on the 2016–2019 training window. This is input-versus-input correlation, not predictive IC. López de Prado, [*Causal Factor Investing* (2023)](https://doi.org/10.1017/9781009397315), §§3.2–3.3 and 7.4, distinguishes predictive value from evidence for a causal mechanism. Earnings news versus temporary buying pressure is an untested illustration. No earnings-surprise data were used in this run. A follow-up would use only announcements public by the signal, with expectations recorded before release, freeze the feature definition and compare the same baseline with and without it on fresh weeks. A gain would support incremental predictive value. Establishing causality would require a separate identification design. |
