# Spotlight presentation script

## Recording checklist — not spoken

- Presenter: **Zefeng CHEN**. Canvas group: **CS5487_Individual**.
- Recommended video display title: **Group Individual: Weekly Stock Return Prediction and Ranking**. This follows the course’s “Group X: Y” naming example.
- Say your name and **“CS5487 Individual”** aloud at the beginning, as written below.
- Record with your **camera on**, alongside the slide presentation. Check microphone level, slide readability, camera placement, and that notifications/private files are hidden.
- Editable slides: `docs/submission/spotlight.pptx`. Keep this script at `docs/submission/spotlight_script.md`.
- Save the recording locally as `CS5487_Individual_Weekly_Stock_Return_Prediction_and_Ranking.mp4`, then upload it to **CS5487 Project Presentations [assignments]**.
- PowerPoint charts contain editable embedded data. The timeline, labels, and cards are native objects; no result chart is a screenshot.
- Timing: **484 spoken words**, target **105 words/minute**, plus a two-second pause/advance per slide: **approximately 4:49**. Keep the final video below five minutes; rehearse numbers at this pace.
- Read only the “Spoken” paragraphs. Headings, timing, stage cues, evidence references, and this checklist are not spoken.

## Timed script

### Slide 1 — 0:00–0:43 · Question and scope

**Stage cue, not spoken:** Face the camera for your name, then indicate the question. Allow about two seconds to pause and advance. (71 spoken words.)

**Spoken:**

Hello, I am Zefeng Chen, from CS5487 Individual. My project compares Ridge and LightGBM for weekly stock return prediction and ranking. The research question is simple: does LightGBM improve ranking over Ridge when both use the same information and evaluation rules? I study fifty US stocks with fifteen predefined price and volume features. The main finding is that extra model flexibility did not produce a confirmed ranking improvement in this test.

### Slide 2 — 0:43–1:33 · Chronology and fair comparison

**Stage cue, not spoken:** Trace the timeline left to right; point to the freeze before test. Allow about two seconds to pause and advance. (84 spoken words.)

**Spoken:**

Chronology is central to the design. Data from twenty fifteen support universe selection and feature warmup. Four expanding windows validate on twenty twenty through twenty twenty three. Preprocessing uses training data only, and every split respects label maturity. I evaluate one hundred ninety two mainline fits, select hyperparameters, freeze both research protocols, and refit final models before testing. The test contains one hundred four weekly periods in twenty twenty four and twenty twenty five. Test exposure is a researcher declaration, not independently proven history.

### Slide 3 — 1:33–2:28 · Primary paired IC result

**Stage cue, not spoken:** Point to the zero line, then the two annual bars. Allow about two seconds to pause and advance. (93 spoken words.)

**Spoken:**

The primary metric is weekly Rank IC: the correlation between predicted and realized stock rankings. It is neither a return nor an accuracy percentage. Both models have near zero mean IC. Comparing the same weeks, LightGBM minus Ridge averages positive zero point zero zero three eight two. However, the ninety five percent block bootstrap interval spans approximately negative zero point zero four to positive zero point zero four. The annual difference is positive in twenty twenty four and negative in twenty twenty five. These results do not establish stable superiority or prove equivalence.

### Slide 4 — 2:28–3:18 · Costs and a specific week

**Stage cue, not spoken:** Point to the cost crossover, then the weekly example. Allow about two seconds to pause and advance. (84 spoken words.)

**Spoken:**

Portfolio results answer a different question. At ten basis points per buy or sell, cumulative returns are fifty four percent for Ridge, thirty six percent for LightGBM, and fifty one percent for equal weight. At twenty five basis points, equal weight overtakes Ridge. LightGBM has higher turnover. One predefined example runs from April twenty ninth to May sixth, twenty twenty four: its gross gain of zero point one three nine percent becomes a net loss of zero point zero four one percent after costs.

### Slide 5 — 3:18–4:06 · Powell-inspired extension

**Stage cue, not spoken:** Point to the two interval plots and the 0/5 panel. Allow about two seconds to pause and advance. (81 spoken words.)

**Spoken:**

I also tested a Powell inspired extension: a linear policy initialized by Ridge, then updated using policy gradients or SPSA. The fair comparator is supervised retraining on the allowed history. Both methods have negative average IC differences, around minus zero point zero two. Their multiplicity adjusted intervals cross zero, and none of five fixed seeds improves on the comparator. This does not show that post training can never work. It shows that this registered design did not meet its improvement criteria.

### Slide 6 — 4:06–4:49 · Takeaways and limits

**Stage cue, not spoken:** Look toward the camera for the final sentence. Allow about two seconds to pause and advance. (71 spoken words.)

**Spoken:**

Three lessons follow. First, model complexity needs evidence from later data. Second, ranking, calibration, and net portfolio returns measure different outcomes; transaction costs can reverse the comparison. Third, negative results belong in the final report. The evidence is limited by fifty retrospectively selected stocks and two test years. I preserve the fixed rules, uncertainty intervals, and source records. Any new hypothesis should be registered before evaluation on new data. Thank you.

## Numerical checks and evidence — not spoken

- Slide 2: `results/stock-ranking-02/tables/T1.csv`, `tables/T2.csv`, and `evidence/frozen_protocol.yaml`.
- Slide 3: `tables/T4.csv` / `trace/T4_summary.json`: mean L3−R3 IC difference +0.0038209857; 95% interval [−0.0396533607, +0.0392977193]. Annual differences: +0.0221606825 (2024), −0.0152379149 (2025).
- Slide 4: `tables/T5.csv` supplies the 0/10/25 bp cumulative-return chart. `cases/selections.json` supplies the predefined L3 example: signal 2024-04-26, entry 2024-04-29, exit 2024-05-06; gross +0.1391656%, net −0.0409409%.
- Slide 5: `extension/outcomes.json` and `extension/bootstrap_results.json`: PG−C-SUP mean −0.0200591006, 97.5% interval [−0.0495228668, +0.0131731162]; SPSA−C-SUP mean −0.0207165943, interval [−0.0496908810, +0.0121981877]. Each method has 0/5 positive seed differences. Intervals crossing zero do not establish a significantly negative effect.
- Treat the report’s untouched status as a self-declaration. Do not claim independent proof of prior exposure, live trading profitability, causal superiority, or cross-machine retraining.
- Tables and charts use the retained market-result bundle. This presentation does not alter a model, a registered threshold, or the test set.
