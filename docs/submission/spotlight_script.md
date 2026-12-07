# Weekly Stock Return Prediction and Ranking

## Recording checklist

- **Presenter and group.** Zefeng CHEN, CS5487_Individual. Use the video display title **Group Individual: Weekly Stock Return Prediction and Ranking**. The opening names the group aloud.
- **Recording.** Download the [editable PowerPoint](spotlight.pptx) using **Download raw file** on GitHub. The [six-slide PDF](spotlight.pdf) provides a browser preview. Record with the camera on and microphone enabled. Keep the camera overlay in the empty upper-right corner, within roughly the rightmost one-sixth and top fifth of the slide. Preview the first slide and both interval charts in recording mode.
- **Timing.** 447 spoken words counted by spaces. At 100 words per minute plus two seconds per slide for pauses and advances, the estimated duration is **4:40**. At 95 words per minute it is **4:54**. Rehearse with the timer and check that the exported video runs at most 5:00.
- **Delivery.** The six passages under *Spoken* also appear in PowerPoint presenter notes. Time ranges, cues and evidence below are for preparation. Say “rank eye-see” for Rank IC and say the letters in SPSA.
- **Submission.** Save an MP4 with “Group Individual” in the file name. Upload the camera-on video to **CS5487 Project Presentations [assignments]** as instructed on the [Canvas presentation page](https://cityu-dg.instructure.com/courses/806/assignments/3169).

## Timed script

### Slide 1 · 0:00–0:42 · The choice at the next open

*Cue.* Open on camera and say your name and group.

**Spoken**

Which ten of fifty stocks would you buy next Monday? I’m Zefeng Chen, presenting for Group Individual in C S five four eight seven. I used past prices and trading volume to compare Ridge regression with LightGBM. Choosing ten stocks makes the distinction between two tasks clear. Predicting tiny returns can give a low error, even when the model puts the wrong stocks at the top.

### Slide 2 · 0:42–1:35 · Chronology and the two models

*Cue.* Point from the last weekly close to the exit open on the bottom line.

**Spoken**

I formed each signal at the week’s final close. The return starts at the next open and ends at the following weekly rebalance open. Only completed returns could enter training, and preprocessing was fitted on past data. Ridge shrinks the weights in a linear forecast. LightGBM adds trees that correct earlier errors. I tested both on three feature sets across four forward validation years. After one hundred and ninety-two fits, I froze the choices, refitted the models, and tested on one hundred and four later weeks.

### Slide 3 · 1:35–2:16 · Reading the paired ranking result

*Cue.* Indicate the zero line, then the number of weeks each model led.

**Spoken**

Each week, Rank I C compares forecast and actual return rankings. Typical LightGBM weeks scored plus point ten and minus point fourteen. Across all weeks, both models averaged near zero. LightGBM led by four thousandths, but the interval allows either model to lead. Each won fifty-two weeks. Jansen found small positive correlations for U S stocks using one-day forecasts. Our forecast spans a week.

### Slide 4 · 2:16–2:58 · What happens after costs

*Cue.* Indicate the one-week example first, then compare the blue and gold bars at ten and twenty-five basis points.

**Spoken**

I then bought the ten highest-ranked stocks in a simulation. In one LightGBM week, a gain of about fourteen basis points before fees became a loss of four after fees. Over the full two years, charging ten basis points on each purchase or sale left Ridge ahead of equal weight, fifty-four percent to fifty-one. At twenty-five basis points, equal weight won. The all-stock benchmark needed much less trading.

### Slide 5 · 2:58–3:51 · Powell’s ranking objective

*Cue.* Trace the decision sequence above the plot. Point to the zero line shared by both intervals.

**Spoken**

Could rewarding the ranking directly improve it? I used Powell’s policy function approximation. The state is what we know at the close, the decision is a set of scores, and the reward arrives after the holding period. I started from Ridge. Gaussian noise explores nearby orderings, and a penalty limits drift from the initial scores. Policy gradient learns from sampled rankings. S P S A compares opposite coefficient changes. Across five seeds, neither method beat Ridge retrained on the same history. Both intervals include zero.

### Slide 6 · 3:51–4:40 · New information to test

*Cue.* Start with the empirical takeaway along the bottom. Point to the proposed earnings feature on the right, then look back at the camera. The input correlation on the left is an observation, not an established explanation for weak ranking.

**Spoken**

Our price-and-volume models did not reliably rank next week’s returns for these fifty stocks. A similar price rise might reflect lasting earnings news or temporary buying pressure. Mixing these paths could weaken ranking. Following López de Prado, I’d test a possible causal mechanism, slow earnings repricing, using surprise against expectations recorded before release. Only announcements known by the signal would count. On fresh weeks, compare the same baseline with and without surprise. Predictive success would not prove causation.

## Sources and figures for rehearsal

| Slide | What the evidence supports |
| --- | --- |
| 1–2 | The [panel audit](../../results/stock-ranking-02/tables/T1.csv), [validation grid](../../results/stock-ranking-02/tables/T2.csv) and [frozen protocol](../../results/stock-ranking-02/evidence/frozen_protocol.yaml) document the market data, 192 fits and timing. Jansen, *Machine Learning for Trading*, 3rd ed., §§6.5, 11.2 and 12.2, describes the validation and model families. |
| 3 | [Per-model IC](../../results/stock-ranking-02/tables/T3.csv) and [weekly paired differences](../../results/stock-ranking-02/trace/T4_weekly.csv). The 95% interval for LightGBM minus Ridge is [−0.03965, +0.03930]. The difference changed sign across years. The [representative weeks](../../results/stock-ranking-02/cases/selections.json) nearest the positive and negative within-sign medians had LightGBM IC +0.096 (29 December 2023 signal for entry in 2024) and −0.144 (5 April 2024 signal). The [textbook comparison](../../results/stock-ranking-02/mlft_comparison.md) gives the one-day U.S. equity results in Tables 11.5 and 12.3. These are individual model means for a different horizon. |
| 4 | [Cumulative return by fee](../../results/stock-ranking-02/tables/T5.csv) and the [registered weekly examples](../../results/stock-ranking-02/cases/selections.json). The LightGBM holding from 29 April to 6 May 2024 returned +0.1392% at 0 bp and −0.0409% at 10 bp. The fee is charged on purchases and sales. |
| 5 | Powell, *Reinforcement Learning and Stochastic Optimization*, §§2.2.1, 12.2.3, 12.5 and 12.9, supplies the framework. The Gaussian scores, Rank IC reward and KL penalty are project choices. The [primary outcomes](../../results/stock-ranking-02/extension/outcomes.json) and [paired intervals](../../results/stock-ranking-02/extension/bootstrap_results.json) give PG −0.02006 [−0.04952, +0.01317] and SPSA −0.02072 [−0.04969, +0.01220], both against supervised Ridge retraining. Intervals use 97.5% coverage after adjustment for two comparisons. |
| 6 | The [training feature heatmap](../../results/stock-ranking-02/eda/02_feature_spearman.png) and [detailed report, p. 3](report_full.pdf#page=3) document the 0.8371 Spearman correlation between the 20-day return and 20-day moving-average gap on the 2016–2019 training window. This is a correlation between inputs. López de Prado, [*Causal Factor Investing* (2023)](https://doi.org/10.1017/9781009397315), §§3.2–3.3, pp. 7–9, motivates falsifiable economic mechanisms. Section 7.4, p. 62, explicitly distinguishes prediction from causal factor claims and allows that a model with biased factor coefficients might still predict profitably. A similar past price rise could reflect lasting earnings news or temporary buying pressure, with different subsequent paths. Pooling such paths is a plausible explanation for weak ranking, not an established cause in this run. Slow earnings repricing is an untested project hypothesis that motivates a new information source. The candidate feature is reported earnings minus the expectation recorded before the release, using only announcements available by the signal. Freeze its definition and compare the same price-and-volume baseline with and without it, under the same training and evaluation rules on a fresh period. This tests incremental predictive value, not whether every useful predictor must cause returns. |
