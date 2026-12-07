# Weekly Stock Return Prediction and Ranking

## Recording checklist

- **Presenter and group.** Zefeng CHEN, CS5487_Individual. Use the video display title **Group Individual: Weekly Stock Return Prediction and Ranking**. The opening names the group aloud.
- **Recording.** For Keynote on Mac, download the [native Keynote package](spotlight_keynote_mac.zip), unzip it in Finder, and open **Weekly Stock Ranking.key**. Each slide is a full-page image with editable presenter notes. The optional **Keynote-Local-Build** folder contains the six slide images, notes and instructions for creating the presentation on your Mac. The [PowerPoint version](spotlight.pptx) also supports editing chart data. Choose **Download raw file** on GitHub or use the [PDF preview](spotlight.pdf). Record with the camera on and microphone enabled. Preview every slide with the camera overlay and place it where it covers no title, figure or conclusion.
- **Timing.** 445 spoken words counted by spaces. At 100 words per minute plus two seconds per slide for pauses and advances, the estimated duration is **4:39**. At 95 words per minute it is **4:53**. Rehearse with the timer and check that the exported video runs at most 5:00. The estimates are a planning aid, not a recorded duration.
- **Delivery.** Read only the six passages under *Spoken*. Time ranges, cues and evidence are for preparation. Say “rank eye-see” for Rank IC and say the letters in SPSA. Keep the emphasis on what the observations support, rather than reading every decimal on screen.
- **Submission.** Save an MP4 with “Group Individual” in the file name. Upload the camera-on video to **CS5487 Project Presentations [assignments]** as instructed on the [Canvas presentation page](https://cityu-dg.instructure.com/courses/806/assignments/3169).

## Timed script

### Slide 1 · 0:00–0:34 · The choice at the next open

*Cue.* Open on camera, name yourself and the group, then indicate the stock-selection question.

**Spoken**

Which ten of fifty stocks would you buy at the next open? I’m Zefeng Chen, presenting for Group Individual in C S five four eight seven. I compared Ridge regression with LightGBM using past prices and trading volume. Predicting tiny returns can produce low errors while putting the wrong stocks at the top.

### Slide 2 · 0:34–1:29 · Same information, forward validation

*Cue.* Move along the three date blocks, then the close-to-open line. Point to the matching 4/11/15 feature sets and the four forward folds. The held-out period is separate from all four validation years.

**Spoken**

Each week’s final close sets the signal. The return runs from the next open to the following rebalance open. Only completed returns enter training. Preprocessing also uses only past training data. Ridge shrinks linear weights. LightGBM adds trees that correct earlier errors. Both used matching sets of four, eleven and fifteen features. Each forward fold predicts a year using earlier data. After one hundred and ninety-two fits across four folds, I froze the choices, refitted on all eligible development data, and tested on one hundred and four later weeks.

### Slide 3 · 1:29–2:20 · Neither model had a clear ranking edge

*Cue.* Point to the diamond, zero line and two sides of the interval. Left favours Ridge and right favours LightGBM. Indicate the 52–52 split on the left. Mention the two representative weeks aloud. The book examples are context from a different horizon, not a matched benchmark.

**Spoken**

Rank I C measures agreement between forecast and actual rankings. Both models averaged near zero. The diamond is their mean difference, about four thousandths in LightGBM’s favour. Zero means no difference. The bar spans a Ridge lead on the left and a LightGBM lead on the right. We cannot identify a reliable winner. Each led in fifty-two weeks. Representative LightGBM weeks scored about point ten and minus point fourteen. Jansen’s one-day equity examples reported small positive correlations. Our horizon is weekly.

### Slide 4 · 2:20–2:58 · Fees changed which portfolio led

*Cue.* Start with the one-week gross-to-net reversal. Then trace the Ridge and all-stock equal-weight bars at 10 and 25 bp. Keep LightGBM visible as the third series. The exact Ridge-minus-benchmark differences are +2.84 and −20.42 percentage points; the spoken values are rounded.

**Spoken**

Costs also changed the winner. In one LightGBM week, a fourteen-basis-point gain became a four-basis-point loss after fees. Ten basis points means one tenth of one percent on each purchase or sale. Over two years, Ridge led equal weight by about three percentage points at that fee, but trailed by twenty at twenty-five basis points. The benchmark traded much less.

### Slide 5 · 2:58–3:50 · Neither update beat the supervised refit in this sample

*Cue.* Describe how later returns supply the ranking reward. Name both update methods, then indicate the negative diamonds, zero line and both interval bars. Explain that 0/5 counts random seeds evaluated on the same 104 test weeks, not five independent market samples. The observed averages favour the supervised refit; the intervals still span both signs.

**Spoken**

Powell’s framework connects past features to stock scores and a delayed ranking reward. Starting from Ridge, Gaussian noise explores rankings. A penalty limits drift. Policy gradient learns from samples. S P S A compares opposite coefficient changes. Both updates averaged about two hundredths below Ridge refitted on the same history. Neither won in any of five random seeds on the same test weeks. The intervals adjust for testing two extensions. Both still allow an improvement or a loss. We did not demonstrate a benefit.

### Slide 6 · 3:50–4:39 · New information to test

*Cue.* Point to 0.84 and explicitly identify it as an input-versus-input training correlation. Move to the untested earnings-surprise hypothesis. Finish facing the camera with the experiment’s empirical conclusion; do not describe the future experiment as already executed.

**Spoken**

The twenty-day return and moving-average gap correlated at point eight four in training. This compares inputs, not predictions with future returns. Some information overlaps. Following López de Prado, I’d test slow adjustment to earnings news. Compare the same baseline with and without publicly known earnings surprises, against expectations recorded before release. Freeze that definition before fresh test weeks. This tests predictive value, not causation. More complex models and ranking updates did not establish an advantage in our experiment.

## Sources and figures for rehearsal

| Slide | What the evidence supports |
| --- | --- |
| 1–2 | The [panel audit](../../results/stock-ranking-02/tables/T1.csv), [validation grid](../../results/stock-ranking-02/tables/T2.csv) and [frozen protocol](../../results/stock-ranking-02/evidence/frozen_protocol.yaml) document the market data, 192 fits and timing. Jansen, *Machine Learning for Trading*, 3rd ed., §§6.5, 11.2 and 12.2, describes the validation and model families. |
| 3 | [Per-model IC](../../results/stock-ranking-02/tables/T3.csv) and [weekly paired differences](../../results/stock-ranking-02/trace/T4_weekly.csv). The 95% interval for LightGBM minus Ridge is [−0.03965, +0.03930]. The difference changed sign across years. The [representative weeks](../../results/stock-ranking-02/cases/selections.json) nearest the positive and negative within-sign medians had LightGBM IC +0.096 (29 December 2023 signal for entry in 2024) and −0.144 (5 April 2024 signal). The [textbook comparison](../../results/stock-ranking-02/mlft_comparison.md) gives the one-day U.S. equity results in Tables 11.5 and 12.3. These are individual model means for a different horizon. |
| 4 | [Cumulative return by fee](../../results/stock-ranking-02/tables/T5.csv) and the [registered weekly examples](../../results/stock-ranking-02/cases/selections.json). The LightGBM holding from 29 April to 6 May 2024 returned +0.1392% at 0 bp and −0.0409% at 10 bp. The fee is charged on purchases and sales. Over the full test, Ridge minus all-stock equal weight is +2.84 percentage points at 10 bp and −20.42 at 25 bp. These are differences between cumulative returns, not the transaction-fee rates. |
| 5 | Powell, *Reinforcement Learning and Stochastic Optimization*, §§2.2.1, 12.2.3, 12.5 and 12.9, supplies the framework. The Gaussian scores, Rank IC reward and KL penalty are project choices. The [primary outcomes](../../results/stock-ranking-02/extension/outcomes.json) and [paired intervals](../../results/stock-ranking-02/extension/bootstrap_results.json) give PG −0.02006 [−0.04952, +0.01317] and SPSA −0.02072 [−0.04969, +0.01220], both against supervised Ridge retraining. Intervals use 97.5% coverage after adjustment for two comparisons. Both methods had 0/5 seeds above the supervised refit in this sample. The five seeds share the same 104 market weeks and are not five independent holdouts. Negative point estimates do not establish inferiority when the paired intervals include zero. |
| 6 | The [training feature heatmap](../../results/stock-ranking-02/eda/02_feature_spearman.png) and [detailed report, p. 3](report_full.pdf#page=3) document the 0.8371 Spearman correlation between the 20-day return and 20-day moving-average gap on the 2016–2019 training window. This is a correlation between inputs. López de Prado, [*Causal Factor Investing* (2023)](https://doi.org/10.1017/9781009397315), §§3.2–3.3, pp. 7–9, motivates falsifiable economic mechanisms. Section 7.4, p. 62, explicitly distinguishes prediction from causal factor claims and allows that a model with biased factor coefficients might still predict profitably. A similar past price rise could reflect lasting earnings news or temporary buying pressure, with different subsequent paths. Pooling such paths is a plausible explanation for weak ranking, not an established cause in this run. Slow earnings repricing is an untested project hypothesis that motivates a new information source. The candidate feature is reported earnings minus the expectation recorded before the release, using only announcements available by the signal. Freeze its definition and compare the same price-and-volume baseline with and without it, under the same training and evaluation rules on a fresh period. This tests incremental predictive value, not whether every useful predictor must cause returns. |
