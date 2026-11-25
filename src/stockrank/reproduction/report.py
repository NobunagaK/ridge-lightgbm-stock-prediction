"""Deterministic report assets traced to a jointly frozen, verified experiment.

Case selection is registered before test access. Figures describe the supplied
experiment, not investment advice or an unregistered significance assessment.
"""

from pathlib import Path

# Freeze stores this exact JSON-compatible object before any test outcomes exist.
# Keep it free of fitted quantities and import-time plotting dependencies.
REPORT_POLICY = {
    "schema_version": 1,
    "tables": ["T1", "T2", "T3", "T4", "T5"],
    "figures": ["F1", "F2", "F3", "F4"],
    "primary_models": ["R3", "L3"],
    "portfolio_models": ["R3", "L3", "B1", "B2"],
    "figure_3_cost_bps": 10,
    "sensitivity_cost_bps": [0, 25],
    "rolling_ic_weeks": 13,
    "cases": {
        "typical_positive": "L3 positive weekly IC nearest the within-positive median; earliest signal breaks ties",
        "typical_negative": "L3 negative weekly IC nearest the within-negative median; earliest signal breaks ties",
        "largest_model_difference": "maximum absolute paired weekly L3 minus R3 IC; earliest signal breaks ties",
        "largest_cost_drag": "maximum completed-account cumulative return at 0bp minus 10bp, among R3,L3,B1,B2 in that order",
        "high_turnover_week": "completed 0bp/10bp account pairs among R3,L3,B1,B2: greatest actual 10bp entry cost/pre_nav at a legal calendar entry; earliest entry then fixed specification order",
        "gross_positive_net_negative_week": "among the same weekly candidates, 0bp holding return > 0 and 10bp holding return < 0; greatest entry cost/pre_nav, earliest entry then fixed specification order; unavailable if absent",
        "holding_return": "exit pre_nav / entry pre_nav minus 1; includes entry fees, excludes the next holding's entry fee; at terminal liquidation use exit post_nav to include the final exit fee; 0bp and 10bp are independent accounts",
        "weekly_cost_stock": "greatest actual 10bp entry fee in the selected holding, ticker then side breaks ties; retain all entry trades plus terminal exit trades when applicable",
        "ranking_calibration_disagreement": "complete-seed weekly method IC exceeds C-SUP while return MSE is worse; greatest IC gain, earliest signal, then C-RANK,E-PG,E-SPSA",
        "typical_stock": "within selected week common eligible finite outcomes and R3/L3 scores, nearest median L3 absolute average-rank error; ticker breaks ties",
        "comparison_stock": "within selected week common rows, greatest absolute difference between L3 and R3 absolute average-rank errors; ticker breaks ties",
        "cost_stock": "greatest total actual 10bp trading fee for selected account; ticker breaks ties",
        "extension_stock": "each registered seed separately, greatest absolute difference in absolute rank error between the selected method and C-SUP; ticker breaks ties",
        "unavailable": "preserve a named unavailable case and reason; never substitute another selection rule",
        "interpretation": "descriptive examples only; no significance, causal or investment claim",
    },
}

import hashlib
from importlib.metadata import version
import json
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from stockrank.data import sha256_file
from stockrank.posttraining.artifacts import clean, read_json, write_csv, write_json
from .bundle import copy_tree, manifest_hash, publish, verify_bundle

KIND = "research_report_assets"
_INPUTS = ("freeze", "binding", "holdout", "test")


def _csv(path):
    # Python's correctly rounded float parser preserves the saved 17-digit data.
    frame = pd.read_csv(path)
    for name in ("rank_ic", "mse", "mae", "difference", "score_norm", "y_pred_return", "label"):
        if name in frame:
            frame[name] = pd.read_csv(path, usecols=[name], converters={name: lambda s: float(s or "nan")})[name]
    return frame


def _flat(records):
    """Keep nested evidence visible as deterministic JSON cells, never discard it."""
    return pd.DataFrame([{key: json.dumps(clean(value), sort_keys=True, ensure_ascii=False, allow_nan=False)
                          if isinstance(value, (dict, list)) else value
                          for key, value in row.items()} for row in records])


def _verify_chain(freeze, binding, holdout, test):
    # Test verification already verifies all three linked parents transitively.
    # Repeating their inference, statistics and accounting replay is unnecessary.
    from .evaluate import verify_test

    test_header = verify_test(freeze, binding, holdout, test)
    return {"freeze": read_json(freeze / "manifest.json"),
            "binding": read_json(binding / "manifest.json"),
            "holdout": read_json(holdout / "manifest.json"), "test": test_header}


def _policy(freeze):
    policy = yaml.safe_load((freeze / "frozen_protocol.yaml").read_text(encoding="utf-8"))
    if not isinstance(policy, dict) or policy.get("rules", {}).get("report_policy") != REPORT_POLICY:
        raise ValueError("Report selection/figure policy differs from the jointly frozen protocol")
    return policy


def _sample_rows(panel, dataset):
    dates = (pd.to_datetime(panel.entry_session) if "entry_session" in panel else
             pd.to_datetime(panel.entry_time, utc=True).dt.tz_convert("America/New_York"))
    labels = np.isfinite(panel.label.to_numpy(dtype=float))
    rows = []
    for year in [None, *sorted(dates.dt.year.unique())]:
        mask = np.ones(len(panel), dtype=bool) if year is None else dates.dt.year.eq(year).to_numpy()
        part = panel.loc[mask]
        rows.append({"dataset": dataset, "entry_year": year, "rows": len(part),
                     "stocks": part.ticker.nunique(), "weeks": part.signal_session.nunique(),
                     "signal_eligible_rows": int(part.eligible.sum()),
                     "signal_ineligible_rows": int((~part.eligible).sum()),
                     "finite_label_rows": int(labels[mask].sum()),
                     "missing_label_rows": int((~labels[mask]).sum()),
                     "label_reason_counts": part.label_reason.value_counts().sort_index().to_dict()
                     if "label_reason" in part else {}})
    return rows


def _prediction_rows(panel, predictions):
    columns = [name for name in ("row_id", "ticker", "signal_session", "entry_session", "exit_session",
                                "entry_time", "exit_time", "label", "label_available", "label_reason") if name in panel]
    return predictions.merge(panel[columns], on="row_id", how="left", validate="many_to_one")


def _ranked_stocks(panel, predictions, signal, specification, seed=None):
    part = _prediction_rows(panel, predictions)
    same_seed = part.seed.isna() if seed is None else part.seed.eq(seed)
    part = part.loc[part.signal_session.eq(signal) & part.specification.eq(specification) & same_seed
                    & part.eligible & np.isfinite(part.label) & np.isfinite(part.score_norm)].copy()
    part["target_rank"] = part.label.rank(method="average")
    part["score_rank"] = part.score_norm.rank(method="average")
    part["absolute_rank_error"] = (part.score_rank - part.target_rank).abs()
    return part.sort_values(["ticker", "row_id"], kind="stable")


def _stock_pair(panel, predictions, signal, method, reference, seed=None):
    selected = _ranked_stocks(panel, predictions, signal, method, seed)
    other = _ranked_stocks(panel, predictions, signal, reference)
    selected_ids, reference_ids = set(selected.row_id), set(other.row_id)
    common = selected_ids & reference_ids
    diagnostics = None
    if selected_ids != reference_ids or not common:
        # A typical L3 week is selected using L3 alone. A failed R3 prediction
        # must neither change that registered choice nor abort unrelated assets.
        # Stock illustrations use the policy's common finite subset, with both
        # sets of ranks recomputed on that subset (never ranks from unequal sets).
        diagnostics = {
            "method": method, "reference": reference, "seed": seed,
            "status": "available_on_common_subset" if common else "unavailable",
            "reason": "incomplete_paired_scores" if common else "no_common_finite_prediction_rows",
            "method_finite_rows": len(selected_ids), "reference_finite_rows": len(reference_ids),
            "common_rows": len(common),
            "missing_reference_row_ids": sorted(selected_ids - reference_ids),
            "missing_method_row_ids": sorted(reference_ids - selected_ids),
        }
        selected = selected.loc[selected.row_id.isin(common)].copy()
        other = other.loc[other.row_id.isin(common)].copy()
        for part in (selected, other):
            part["target_rank"] = part.label.rank(method="average")
            part["score_rank"] = part.score_norm.rank(method="average")
            part["absolute_rank_error"] = (part.score_rank - part.target_rank).abs()
    names = ["row_id", "score_norm", "y_pred_return", "score_rank", "absolute_rank_error"]
    merged = selected.merge(other[names], on="row_id", validate="one_to_one", suffixes=("", "_reference"))
    merged["rank_error_difference"] = merged.absolute_rank_error - merged.absolute_rank_error_reference
    if diagnostics is not None:
        merged.attrs["sample_diagnostics"] = diagnostics
    return merged


def _record_stock_sample(case, stocks):
    # Add availability evidence only for the previously unsupported boundary.
    # Completed historical reports with complete pairs retain identical bytes.
    if "sample_diagnostics" in stocks.attrs:
        case.setdefault("stock_samples", []).append(stocks.attrs["sample_diagnostics"])


def _objective_cases(panel, main_pred, ext_pred, weekly, ext_weekly, accounts, trades):
    """Apply the frozen rubric once, retaining absence instead of finding substitutes."""
    cases, stock_rows, candidates = [], [], []
    l3 = weekly.loc[weekly.specification.eq("L3")].sort_values("signal_session", kind="stable")
    r3 = weekly.loc[weekly.specification.eq("R3"), ["signal_session", "rank_ic"]].rename(columns={"rank_ic": "reference_ic"})
    paired = l3.merge(r3, on="signal_session", validate="one_to_one")
    paired["difference"] = paired.rank_ic - paired.reference_ic
    for case, positive in (("typical_positive", True), ("typical_negative", False)):
        valid = l3.loc[np.isfinite(l3.rank_ic) & (l3.rank_ic.gt(0) if positive else l3.rank_ic.lt(0))].copy()
        if valid.empty:
            cases.append({"case": case, "status": "unavailable", "reason": "no_week_in_registered_sign"})
            continue
        median = float(valid.rank_ic.median())
        valid["distance"] = (valid.rank_ic - median).abs()
        # For even n, the two central observed values are equally close to
        # their mathematical median. Choose by date without round-off creating
        # an artificial winner between those two values.
        ordered = np.sort(valid.rank_ic.to_numpy())
        central = {ordered[(len(ordered) - 1) // 2], ordered[len(ordered) // 2]}
        chosen = valid.loc[valid.rank_ic.isin(central)].sort_values("signal_session", kind="stable").iloc[0]
        candidates.extend({"case": case, "signal_session": row.signal_session, "selection_value": row.distance,
                           "selected": row.signal_session == chosen.signal_session} for row in valid.itertuples())
        cases.append({"case": case, "status": "available", "signal_session": chosen.signal_session,
                      "method": "L3", "rank_ic": chosen.rank_ic, "within_sign_median": median})
        stocks = _stock_pair(panel, main_pred, chosen.signal_session, "L3", "R3")
        _record_stock_sample(cases[-1], stocks)
        if len(stocks):
            stocks["distance"] = (stocks.absolute_rank_error - stocks.absolute_rank_error.median()).abs()
            row = stocks.sort_values(["distance", "ticker"], kind="stable").iloc[0].to_dict()
            stock_rows.append({"case": case, **row})
    valid = paired.loc[np.isfinite(paired.difference)].copy()
    if valid.empty:
        cases.append({"case": "largest_model_difference", "status": "unavailable", "reason": "no_paired_week"})
    else:
        valid["absolute_difference"] = valid.difference.abs()
        chosen = valid.sort_values(["absolute_difference", "signal_session"], ascending=[False, True], kind="stable").iloc[0]
        candidates.extend({"case": "largest_model_difference", "signal_session": row.signal_session,
                           "selection_value": row.absolute_difference, "selected": row.signal_session == chosen.signal_session}
                          for row in valid.itertuples())
        cases.append({"case": "largest_model_difference", "status": "available", "signal_session": chosen.signal_session,
                      "method": "L3", "reference": "R3", "difference": chosen.difference})
        stocks = _stock_pair(panel, main_pred, chosen.signal_session, "L3", "R3")
        _record_stock_sample(cases[-1], stocks)
        if len(stocks):
            stocks["absolute_difference"] = stocks.rank_error_difference.abs()
            row = stocks.sort_values(["absolute_difference", "ticker"], ascending=[False, True], kind="stable").iloc[0].to_dict()
            stock_rows.append({"case": "largest_model_difference", **row})
    drags = []
    for order, spec in enumerate(REPORT_POLICY["portfolio_models"]):
        zero = [r for r in accounts if r["specification"] == spec and r["cost_bps"] == 0 and r["status"] == "completed"]
        ten = [r for r in accounts if r["specification"] == spec and r["cost_bps"] == 10 and r["status"] == "completed"]
        if len(zero) == len(ten) == 1:
            drags.append({"specification": spec, "drag": zero[0]["cumulative_return"] - ten[0]["cumulative_return"],
                          "order": order, "segment": ten[0]["segment"]})
    if not drags:
        cases.append({"case": "largest_cost_drag", "status": "unavailable", "reason": "no_completed_zero_and_ten_bp_pair"})
    else:
        chosen = sorted(drags, key=lambda x: (-x["drag"], x["order"]))[0]
        cases.append({"case": "largest_cost_drag", "status": "available", **chosen})
        candidates.extend({"case": "largest_cost_drag", "specification": row["specification"],
                           "selection_value": row["drag"], "selected": row["specification"] == chosen["specification"]} for row in drags)
        fees = trades.loc[trades.specification.eq(chosen["specification"]) & trades.cost_bps.eq(10)
                          & trades.segment.eq(chosen["segment"])]
        by_stock = fees.groupby("ticker", as_index=False).cost.sum().sort_values(["cost", "ticker"], ascending=[False, True], kind="stable")
        if len(by_stock):
            row = by_stock.iloc[0].to_dict()
            stock_rows.append({"case": "largest_cost_drag", "specification": chosen["specification"],
                               "ticker": row["ticker"], "actual_total_fee": row["cost"]})
    reference = ext_weekly.loc[ext_weekly.specification.eq("C-SUP"), ["signal_session", "rank_ic", "mse"]]
    disagree = []
    for order, method in enumerate(("C-RANK", "E-PG", "E-SPSA")):
        rows = ext_weekly.loc[ext_weekly.specification.eq(method)].merge(reference, on="signal_session", suffixes=("", "_reference"), validate="one_to_one")
        rows = rows.loc[np.isfinite(rows.rank_ic) & np.isfinite(rows.rank_ic_reference)
                        & np.isfinite(rows.mse) & np.isfinite(rows.mse_reference)
                        & rows.rank_ic.gt(rows.rank_ic_reference) & rows.mse.gt(rows.mse_reference)].copy()
        for row in rows.itertuples():
            disagree.append({"method": method, "signal_session": row.signal_session, "order": order,
                             "ic_gain": row.rank_ic - row.rank_ic_reference, "method_mse": row.mse,
                             "reference_mse": row.mse_reference})
    if not disagree:
        cases.append({"case": "ranking_calibration_disagreement", "status": "unavailable", "reason": "no_week_satisfies_both_registered_directions"})
    else:
        chosen = sorted(disagree, key=lambda r: (-r["ic_gain"], r["signal_session"], r["order"]))[0]
        cases.append({"case": "ranking_calibration_disagreement", "status": "available", **chosen})
        candidates.extend({"case": "ranking_calibration_disagreement", **row, "selected": row == chosen} for row in disagree)
        for seed in sorted(ext_pred.loc[ext_pred.specification.eq(chosen["method"]), "seed"].dropna().unique()):
            rows = _stock_pair(panel, ext_pred, chosen["signal_session"], chosen["method"], "C-SUP", seed)
            _record_stock_sample(cases[-1], rows)
            if len(rows):
                rows["absolute_difference"] = rows.rank_error_difference.abs()
                row = rows.sort_values(["absolute_difference", "ticker"], ascending=[False, True], kind="stable").iloc[0].to_dict()
                stock_rows.append({"case": "ranking_calibration_disagreement", **row})
    return clean({"cases": cases, "stock_examples": stock_rows, "candidate_evidence": candidates,
                  "interpretation": REPORT_POLICY["cases"]["interpretation"]})


def _weekly_cost_cases(calendar, accounts, rebalances, trades):
    """Select legal holdings from real ledgers; never manufacture a losing example."""
    candidates, selected, examples, trade_rows = [], [], [], []
    for order, spec in enumerate(REPORT_POLICY["portfolio_models"]):
        completed = {(row["segment"], row["cost_bps"]) for row in accounts
                     if row["specification"] == spec and row["status"] == "completed"}
        for segment in sorted({s for s, c in completed if c == 10 and (s, 0) in completed}):
            ledgers = {}
            for cost in (0, 10):
                rows = rebalances.loc[rebalances.specification.eq(spec) & rebalances.segment.eq(segment)
                                      & rebalances.cost_bps.eq(cost)].copy()
                rows["session"] = rows.session.astype(str).str[:10]
                ledgers[cost] = rows.set_index("session")
                if not ledgers[cost].index.is_unique:
                    raise ValueError("Weekly cost case requires one rebalance per account and session")
            for window in calendar.itertuples():
                entry, exit_session = str(window.entry_session)[:10], str(window.exit_session)[:10]
                if any(entry not in rows.index or exit_session not in rows.index for rows in ledgers.values()):
                    continue
                returns = {}
                for cost, rows in ledgers.items():
                    first, last = rows.loc[entry], rows.loc[exit_session]
                    if first.event != "rebalance" or str(first.signal_session)[:10] != str(window.signal_session)[:10]:
                        raise ValueError("Weekly cost case ledger does not match its legal signal/entry window")
                    terminal = last.event == "final_liquidation"
                    end_nav = last.post_nav if terminal else last.pre_nav
                    returns[cost] = float(end_nav / first.pre_nav - 1)
                ten = ledgers[10].loc[entry]
                candidates.append({"specification": spec, "segment": segment, "order": order,
                                   "signal_session": str(window.signal_session)[:10], "entry_session": entry,
                                   "exit_session": exit_session, "entry_pre_nav": ten.pre_nav,
                                   "entry_post_nav": ten.post_nav, "entry_fee": ten.cost,
                                   "entry_cost_fraction": ten.cost / ten.pre_nav,
                                   "traded_fraction": ten.traded_fraction, "gross_traded": ten.gross_traded,
                                   "gross_0bp_return": returns[0], "net_10bp_return": returns[10],
                                   "terminal_exit_fee_included": terminal})
    for name, require_flip in (("high_turnover_week", False), ("gross_positive_net_negative_week", True)):
        pool = [row for row in candidates if not require_flip
                or row["gross_0bp_return"] > 0 and row["net_10bp_return"] < 0]
        if not pool:
            selected.append({"case": name, "status": "unavailable", "reason":
                             "no_gross_positive_net_negative_holding" if require_flip else "no_completed_legal_holding_pair"})
            continue
        row = sorted(pool, key=lambda r: (-r["entry_cost_fraction"], r["entry_session"], r["order"]))[0]
        selected.append({"case": name, "status": "available", **row})
        same_account = trades.specification.eq(row["specification"]) & trades.segment.eq(row["segment"]) & trades.cost_bps.eq(10)
        entry_rows = trades.loc[same_account & trades.session.astype(str).str[:10].eq(row["entry_session"])].copy()
        if not entry_rows.empty:
            stock = entry_rows.sort_values(["cost", "ticker", "side"], ascending=[False, True, True], kind="stable").iloc[0].to_dict()
            examples.append({"case": name, "entry_session": row["entry_session"], "exit_session": row["exit_session"], **stock})
        retained = entry_rows
        if row["terminal_exit_fee_included"]:
            retained = pd.concat([retained, trades.loc[same_account & trades.session.astype(str).str[:10].eq(row["exit_session"])]])
        trade_rows.extend({"case": name, **trade} for trade in retained.to_dict(orient="records"))
    return clean({"cases": selected, "stock_examples": examples, "weekly_candidates": candidates,
                  "selected_trades": trade_rows, "return_definition": REPORT_POLICY["cases"]["holding_return"]})


def _completed_cost_paths(paths, accounts, cost):
    keys = {(row["segment"], row["specification"]) for row in accounts
            if row["status"] == "completed" and row["cost_bps"] == cost
            and row["specification"] in REPORT_POLICY["portfolio_models"]}
    mask = paths.cost_bps.eq(cost) & pd.Series(
        [(s, p) in keys for s, p in zip(paths.segment, paths.specification)], index=paths.index)
    return paths.loc[mask].copy()


def _write_figures(output, weekly, accounts, sample_table, *, origin, contact, sensitivity=None):
    import os
    # Colab can export an inline backend that is absent from the locked project
    # environment. Matplotlib validates it during its *first import*, before a
    # later use("Agg") could help. Restore the caller's environment immediately.
    inherited_backend = os.environ.get("MPLBACKEND")
    try:
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib
    finally:
        if inherited_backend is None:
            os.environ.pop("MPLBACKEND", None)
        else:
            os.environ["MPLBACKEND"] = inherited_backend
    # A notebook or importing client may have changed the global plotting style.
    # rc_context deliberately does not restore the backend, so exclude it. The
    # explicit canvases below never select or close the caller's pyplot backend.
    defaults = {key: value for key, value in matplotlib.rcParamsDefault.items() if key != "backend"}
    with matplotlib.rc_context(rc=defaults):
        return _draw_figures(output, weekly, accounts, sample_table, origin=origin, contact=contact, sensitivity=sensitivity)


def _date_positions(values):
    return np.array([pd.Timestamp(value).date().toordinal() for value in values], dtype=float)


def _date_ticks(axis, values):
    dates = list(dict.fromkeys(values))
    if dates:
        indexes = np.unique(np.linspace(0, len(dates) - 1, min(6, len(dates))).astype(int))
        ticks = [dates[i] for i in indexes]
        axis.set_xticks(_date_positions(ticks), [str(value)[:10] for value in ticks], rotation=20)


def _draw_figures(output, weekly, accounts, sample_table, *, origin, contact, sensitivity=None):
    from matplotlib import rcParams
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    label = "SYNTHETIC — NOT MARKET EVIDENCE" if origin == "synthetic" else (
        "MARKET — " + contact.upper() if origin == "market" else "UNKNOWN ORIGIN — DESCRIPTIVE ONLY")
    rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
                     "figure.dpi": 100, "savefig.dpi": 120, "pdf.compression": 6})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    figure_records = []

    def subplots(nrows=1, ncols=1, *, figsize, **kwargs):
        fig = Figure(figsize=figsize)
        FigureCanvasAgg(fig)
        return fig, fig.subplots(nrows=nrows, ncols=ncols, **kwargs)

    def save(fig, name, source):
        fig.text(.5, .015, label, ha="center", fontsize=9, color="#a04020")
        fig.tight_layout(rect=(0, .055, 1, 1))
        for ext in ("png", "pdf"):
            kwargs = {"metadata": {"Software": "stockrank report schema 1"}} if ext == "png" else {
                "metadata": {"Title": name + " | " + label, "Creator": "stockrank report schema 1",
                             "Producer": "Matplotlib", "CreationDate": None, "ModDate": None}}
            fig.savefig(figures / f"{name}.{ext}", **kwargs)
        fig.clear()
        figure_records.append({"figure": name, "data": source, "formats": ["png", "pdf"], "label": label})

    schedule = pd.DataFrame([
        {"phase": f"V{i + 1} training", "start": "2016-01-01", "end_exclusive": f"{year}-01-01", "kind": "training"}
        for i, year in enumerate(range(2020, 2024))] + [
        {"phase": f"V{i + 1} validation", "start": f"{year}-01-01", "end_exclusive": f"{year + 1}-01-01", "kind": "validation"}
        for i, year in enumerate(range(2020, 2024))] + [
        {"phase": "Final fit", "start": "2016-01-01", "end_exclusive": "2024-01-01", "kind": "training"},
        {"phase": "Controlled test", "start": "2024-01-01", "end_exclusive": "2026-01-01", "kind": "test"}])
    write_csv(output / "trace/F1_schedule.csv", schedule)
    fig, ax = subplots(figsize=(10, 4.4))
    ys = {**{f"V{i + 1} training": i for i in range(4)}, **{f"V{i + 1} validation": i for i in range(4)},
          "Final fit": 4, "Controlled test": 4}
    colors = {"training": "#5378a5", "validation": "#d7a44c", "test": "#7b5f91"}
    for row in schedule.itertuples():
        start, end = _date_positions([row.start, row.end_exclusive])
        ax.barh(ys[row.phase], end - start, left=start, height=.55, color=colors[row.kind])
    ax.set_yticks(range(5), ["V1", "V2", "V3", "V4", "Final fit / test"])
    years = list(range(2016, 2027, 2))
    ax.set_xticks(_date_positions([f"{year}-01-01" for year in years]), [str(year) for year in years])
    ax.set_title("F1 | Registered information windows (not a record of model effectiveness)")
    ax.set_xlabel("New York boundary; only fully mature labels enter training; test includes legal cross-year holdings")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=colors[kind], label=kind.capitalize())
                       for kind in ("training", "validation", "test")], loc="lower right")
    save(fig, "F1", "trace/F1_schedule.csv")

    fig, axes = subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, spec, color in zip(axes, ("R3", "L3"), ("#5378a5", "#b65d4a")):
        part = weekly.loc[weekly.specification.eq(spec)].sort_values("signal_session")
        dates = _date_positions(part.signal_session)
        _date_ticks(ax, part.signal_session)
        ax.plot(dates, part.rank_ic, color=color, alpha=.4, linewidth=.8, label="Weekly Rank IC")
        ax.plot(dates, part.rolling_ic_13, color=color, linewidth=1.8, label="Fixed 13-week mean")
        ax.axhline(0, color="#555555", linewidth=.6)
        ax.set(ylabel="Rank IC", title=f"F2 | {spec}", ylim=(-1.05, 1.05)); ax.legend(loc="best")
    save(fig, "F2", "trace/F2_weekly.csv")

    colors = dict(zip(REPORT_POLICY["portfolio_models"], ("#5378a5", "#b65d4a", "#67956d", "#9973a7")))
    for cost, paths in [(10, accounts), *((cost, rows) for cost, rows in (sensitivity or {}).items())]:
        fig, axes = subplots(2, 1, figsize=(10, 6), sharex=True)
        for spec in REPORT_POLICY["portfolio_models"]:
            part = paths.loc[paths.specification.eq(spec)].sort_values(["session"], kind="stable")
            if part.empty:
                continue
            dates = _date_positions(part.session)
            _date_ticks(axes[1], part.session)
            axes[0].plot(dates, part.nav, label=spec, color=colors[spec])
            axes[1].plot(dates, part.drawdown * 100, label=spec, color=colors[spec])
        title = "F3 | Fixed 10 bp" if cost == 10 else f"F3 sensitivity | Fixed {cost} bp"
        axes[0].set(title=title + ", independent strategy accounts", ylabel="NAV (initial capital = 1)")
        axes[1].set(ylabel="Drawdown (%)", xlabel="Daily closes plus initial / terminal open events")
        for ax in axes:
            handles, _ = ax.get_legend_handles_labels()
            if handles: ax.legend(loc="best")
            else: ax.text(.5, .5, "No completed registered account", transform=ax.transAxes, ha="center")
        name = "F3" if cost == 10 else f"F3_cost_{cost}bp"
        save(fig, name, "trace/F3_paths.csv" if cost == 10 else f"trace/{name}_paths.csv")

    fig, ax = subplots(figsize=(8, 4.4))
    xpos = np.arange(3)
    for offset, letter, name, color in ((-.18, "R", "Ridge", "#5378a5"), (.18, "L", "LightGBM", "#b65d4a")):
        values = []
        for group in (1, 2, 3):
            selected = sample_table.loc[sample_table.specification.eq(letter + str(group)) & sample_table.period.eq("all")]
            values.append(float(selected.mean_rank_ic.iloc[0]) if len(selected) and pd.notna(selected.mean_rank_ic.iloc[0]) else np.nan)
        ax.bar(xpos + offset, values, width=.34, color=color, label=name)
        for x, value in zip(xpos + offset, values):
            if not np.isfinite(value): ax.text(x, 0, "N/A", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xpos, ["F1: 4 features", "F2: 11 features", "F3: 15 features"])
    ax.set(title="F4 | Prespecified feature ablation (descriptive means)", ylabel="Mean weekly Rank IC")
    ax.axhline(0, color="#555555", linewidth=.6); ax.legend()
    save(fig, "F4", "tables/T3.csv")
    return figure_records


def _render(freeze, binding, holdout, test, output, headers):
    """Render only after source-chain verification; no training or new model choice."""
    protocol = _policy(freeze)
    origin = headers["test"]["origin"]
    contact = headers["test"]["holdout_access_status"]
    if origin not in {"market", "synthetic", "unknown"} or contact not in {"untouched", "unknown", "accessed_exploratory"}:
        raise ValueError("Unknown report provenance or test-contact classification")
    for folder in ("tables", "trace", "extension", "cases"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    panel = _csv(holdout / "panel.csv")
    development = freeze / "inputs/mainline_validation"
    extension = freeze / "inputs/extension_validation"
    dev_panel = _csv(development / "inputs/folds/panel.csv")
    main_eval, ext_eval = test / "mainline/evaluation", test / "extension/evaluation"
    main = read_json(main_eval / "summary.json")
    ext = read_json(ext_eval / "summary.json")
    weekly, ext_weekly = _csv(main_eval / "weekly_metrics.csv"), _csv(ext_eval / "method_weekly_metrics.csv")
    main_pred, ext_pred = _csv(test / "mainline/predictions.csv"), _csv(test / "extension/predictions.csv")
    pairs = _csv(main_eval / "paired_differences.csv")
    bootstrap = read_json(main_eval / "bootstrap_results.json")
    portfolio = read_json(test / "mainline/backtest/summary.json")

    write_csv(output / "tables/T1.csv", _flat(_sample_rows(dev_panel, "development") + _sample_rows(panel, "test")))
    write_json(output / "tables/T1_scope.json", clean({"origin": origin, "holdout_access_status": contact,
               "calendar": _csv(holdout / "calendar.csv").to_dict(orient="records"),
               "excluded_windows": _csv(holdout / "excluded_windows.csv").to_dict(orient="records"),
               "overlap_audit": read_json(holdout / "overlap_audit.json"),
               "bias": "Synthetic mechanism evidence, no market population claim" if origin == "synthetic" else
               "Fixed retrospective stock universe; survivorship and missing delisting information limit generalization",
               "source": "inputs/holdout and inputs/freeze/inputs/mainline_validation/inputs/folds"}))
    trials = read_json(development / "trials.json")
    candidates = read_json(development / "candidate_summary.json")
    selection = read_json(development / "selection.json")
    lookup = {(r["model"], r["feature_group"], r["candidate_id"]): r for r in candidates}
    t2 = []
    for trial in trials:
        group = (trial["model"], trial["feature_group"], trial["candidate_id"])
        spec = ("R" if trial["model"] == "ridge" else "L") + trial["feature_group"][1:]
        t2.append({**trial, "specification": spec, "candidate_global_summary": lookup[group],
                   "selected_globally": selection["selected"][spec]["candidate_id"] == trial["candidate_id"]})
    write_csv(output / "tables/T2.csv", _flat(t2))
    write_json(output / "trace/T2_selection.json", selection)
    t3 = []
    for spec in main["specifications"]:
        t3.append({"period": "all", **{k: v for k, v in spec.items() if k != "by_entry_year"}})
        for year in spec["by_entry_year"]:
            t3.append({"period": str(year["entry_year"]), "specification": spec["specification"],
                       "allowed_metrics": spec["allowed_metrics"], **year})
    t3 = _flat(t3)
    write_csv(output / "tables/T3.csv", t3)
    primary = main["primary_comparisons"]
    if len(primary) != 1 or primary[0]["comparison"] != "L3-R3":
        raise ValueError("Main report requires the registered L3-R3 primary comparison")
    primary = primary[0]
    interval = bootstrap["comparisons"]["L3-R3"]["4"]
    t4 = [{"period": "all", **{k: v for k, v in primary.items() if k != "by_entry_year"},
           "interval": interval, "trace": "trace/T4_weekly.csv"}]
    for year in primary["by_entry_year"]:
        t4.append({"period": str(year["entry_year"]), "comparison": "L3-R3", **year,
                   "interval_status": "not_a_registered_separate_annual_interval", "trace": "trace/T4_weekly.csv"})
    write_csv(output / "tables/T4.csv", _flat(t4))
    trace = pairs.loc[pairs.comparison.eq("L3-R3")].copy()
    for spec in ("R3", "L3"):
        part = weekly.loc[weekly.specification.eq(spec), ["signal_session", "rank_ic", "rank_status"]]
        trace = trace.merge(part.rename(columns={"rank_ic": spec + "_rank_ic", "rank_status": spec + "_rank_status"}),
                            on="signal_session", how="left", validate="one_to_one")
    write_csv(output / "trace/T4_weekly.csv", trace)
    stock_trace = _prediction_rows(panel, main_pred.loc[main_pred.specification.isin(["R3", "L3"])])
    support = trace.set_index("signal_session").paired_eligible
    stock_trace["paired_week_eligible"] = stock_trace.signal_session.map(support).fillna(False).astype(bool)
    stock_trace["used_in_paired_rank"] = (stock_trace.paired_week_eligible & stock_trace.eligible
                                          & np.isfinite(stock_trace.label) & np.isfinite(stock_trace.score_norm))
    stock_trace["target_average_rank"] = np.nan
    stock_trace["prediction_average_rank"] = np.nan
    chosen = stock_trace.loc[stock_trace.used_in_paired_rank]
    for _, group in chosen.groupby(["specification", "signal_session"], sort=False):
        stock_trace.loc[group.index, "target_average_rank"] = group.label.rank(method="average")
        stock_trace.loc[group.index, "prediction_average_rank"] = group.score_norm.rank(method="average")
    write_csv(output / "trace/T4_stock_predictions.csv", stock_trace)
    write_json(output / "trace/T4_bootstrap.json", bootstrap)
    write_json(output / "trace/T4_summary.json", primary)
    shutil.copyfile(test / "mainline/backtest/t5.csv", output / "tables/T5.csv")
    shutil.copyfile(test / "mainline/backtest/f3.csv", output / "trace/F3_paths.csv")
    write_csv(output / "trace/F2_weekly.csv", weekly.loc[weekly.specification.isin(["R3", "L3"])])

    write_json(output / "extension/outcomes.json", ext)
    write_json(output / "extension/bootstrap_results.json", read_json(ext_eval / "bootstrap_results.json"))
    write_json(output / "extension/seed_breakdown.json", read_json(ext_eval / "seed_breakdown.json"))
    write_json(output / "extension/portfolio_summary.json", read_json(test / "extension/backtest/summary.json"))
    write_csv(output / "extension/method_weekly_metrics.csv", ext_weekly)
    write_csv(output / "extension/paired_differences.csv", _csv(ext_eval / "paired_differences.csv"))
    resource_inputs = {
        "mainline_development": development, "extension_development": extension,
        "mainline_final": binding / "models/mainline", "extension_final": binding / "models/extension", "test": test,
    }
    resources = {}
    for name, path in resource_inputs.items():
        record = read_json(path / "manifest.json")
        resources[name] = {"manifest_sha256": sha256_file(path / "manifest.json"),
                           "recorded": {k: record[k] for k in ("resources", "runtime", "elapsed_seconds", "planned_fits", "models_fitted") if k in record},
                           "missing_fields_are_unknown_not_zero": True}
    write_json(output / "resources.json", {"upstream": resources, "report_models_fitted": False,
               "interpretation": "Retained costs, not a rerun or sum that hides unknown interrupted work"})
    trades = _csv(test / "mainline/backtest/trades.csv")
    cases = _objective_cases(panel, main_pred, ext_pred, weekly, ext_weekly, portfolio["accounts"], trades)
    cost_cases = _weekly_cost_cases(_csv(holdout / "calendar.csv"), portfolio["accounts"],
                                   _csv(test / "mainline/backtest/rebalances.csv"), trades)
    cases["cases"].extend(cost_cases["cases"])
    cases["stock_examples"].extend(cost_cases["stock_examples"])
    write_json(output / "cases/selections.json", {"cases": cases["cases"], "interpretation": cases["interpretation"]})
    write_json(output / "cases/weekly_cost_definition.json", {"return_definition": cost_cases["return_definition"],
               "selection_rule": REPORT_POLICY["cases"]["high_turnover_week"],
               "two_accounts_not_a_causal_decomposition": True})
    write_csv(output / "cases/weekly_cost_candidates.csv", _flat(cost_cases["weekly_candidates"]).reindex(
        columns=["specification", "segment", "order", "signal_session", "entry_session", "exit_session",
                 "entry_pre_nav", "entry_post_nav", "entry_fee", "entry_cost_fraction", "traded_fraction",
                 "gross_traded", "gross_0bp_return", "net_10bp_return", "terminal_exit_fee_included"]))
    cost_trades = _flat(cost_cases["selected_trades"])
    if cost_trades.empty:
        cost_trades = pd.DataFrame(columns=["case", "segment", "specification", "session", "ticker", "side", "cost"])
    write_csv(output / "cases/weekly_cost_trades.csv", cost_trades)
    stocks = _flat(cases["stock_examples"])
    if stocks.empty:
        stocks = pd.DataFrame(columns=["case", "row_id", "ticker", "specification", "seed", "label"])
    evidence = _flat(cases["candidate_evidence"])
    if evidence.empty:
        evidence = pd.DataFrame(columns=["case", "signal_session", "selection_value", "selected"])
    write_csv(output / "cases/stock_examples.csv", stocks)
    write_csv(output / "cases/candidate_evidence.csv", evidence)
    write_json(output / "report_policy.json", REPORT_POLICY)
    daily = _csv(test / "mainline/backtest/daily_nav.csv")
    sensitivity = {cost: _completed_cost_paths(daily, portfolio["accounts"], cost)
                   for cost in REPORT_POLICY["sensitivity_cost_bps"]}
    for cost, rows in sensitivity.items():
        write_csv(output / f"trace/F3_cost_{cost}bp_paths.csv", rows)
    figure_records = _write_figures(output, weekly, _csv(test / "mainline/backtest/f3.csv"), t3,
                                    origin=origin, contact=contact, sensitivity=sensitivity)
    sources = {name: {"manifest_sha256": manifest_hash(path), "retained_path": "inputs/" + name}
               for name, path in zip(_INPUTS, (freeze, binding, holdout, test))}
    trace_inputs = {
        "panel": holdout / "panel.csv", "predictions": test / "mainline/predictions.csv",
        "weekly_metrics": main_eval / "weekly_metrics.csv", "paired_differences": main_eval / "paired_differences.csv",
        "bootstrap_results": main_eval / "bootstrap_results.json", "summary": main_eval / "summary.json",
    }
    write_json(output / "provenance.json", {"sources": sources, "origin": origin, "holdout_access_status": contact,
               "figure_sources": figure_records, "T4_trace": {name: {"sha256": sha256_file(path),
                   "retained_path": "inputs/holdout/" + path.relative_to(holdout).as_posix() if path.is_relative_to(holdout)
                   else "inputs/test/" + path.relative_to(test).as_posix()} for name, path in trace_inputs.items()},
               "T4_recipe": "row_id predictions + outcomes -> average ranks within common weekly stock mask -> paired L3-R3 weeks -> registered segmented block bootstrap",
               "verification_scope": "verified input chain and deterministic reports; SHA is not producer authentication"})
    write_json(output / "index.json", {"tables": REPORT_POLICY["tables"], "figures": figure_records,
               "origin": origin, "holdout_access_status": contact,
               "mainline_confirmation": main.get("inference_scope"), "extension_confirmation": ext.get("inference_scope"),
               "cases_are_descriptive": True, "course_submission_status": "not_submitted",
               "course_materials_remaining": ["authored report", "PPT and 5-minute camera-on presentation video",
                                             "actual member contributions", "Canvas submission"],
               "evidence_is_synthetic": origin == "synthetic"})
    return {"status": "completed", "origin": origin, "holdout_access_status": contact,
            "source_manifest_sha256": {name: record["manifest_sha256"] for name, record in sources.items()},
            "report_policy_sha256": hashlib.sha256(json.dumps(REPORT_POLICY, sort_keys=True).encode()).hexdigest(),
            "models_fitted": False, "new_model_selection": False,
            "figure_formats": ["png", "pdf"], "figures": REPORT_POLICY["figures"], "tables": REPORT_POLICY["tables"],
            "supplementary_figures": [f"F3_cost_{cost}bp" for cost in REPORT_POLICY["sensitivity_cost_bps"]],
            "renderer": {"matplotlib": version("matplotlib"), "numpy": version("numpy"), "pandas": version("pandas")}}


def build_report_assets(freeze_dir, binding_dir, holdout_dir, test_dir, output_dir):
    """Publish portable T1–T5, F1–F4 and objective examples from verified evidence."""
    inputs = tuple(Path(p).resolve() for p in (freeze_dir, binding_dir, holdout_dir, test_dir))
    parent = Path(output_dir).resolve()
    if any(parent.is_relative_to(path) for path in inputs):
        raise ValueError("Report output must be outside all retained inputs")
    hashes = [manifest_hash(path) for path in inputs]

    def build(stage):
        retained = []
        for name, source in zip(_INPUTS, inputs):
            path = stage / "inputs" / name
            path.parent.mkdir(exist_ok=True)
            copy_tree(source, path)
            retained.append(path)
        if ([manifest_hash(path) for path in retained] != hashes
                or [manifest_hash(path) for path in inputs] != hashes):
            raise ValueError("Report input manifest changed during retention")
        retained_headers = _verify_chain(*retained)
        return _render(*retained, stage, retained_headers)

    return publish(parent, KIND, build)


def verify_report_assets(freeze_dir=None, binding_dir=None, holdout_dir=None, test_dir=None, report_dir=None):
    """Replay a moved report from its retained sources; optional external parents bind identity.

    Passing a single positional path verifies a self-contained report. When
    external parents are supplied, all four must match its retained manifests.
    """
    if report_dir is None and freeze_dir is not None and all(p is None for p in (binding_dir, holdout_dir, test_dir)):
        report_dir, freeze_dir = freeze_dir, None
    if report_dir is None:
        raise ValueError("A report directory is required")
    root = Path(report_dir).resolve()
    manifest = verify_bundle(root, KIND)
    retained = tuple(root / "inputs" / name for name in _INPUTS)
    external = (freeze_dir, binding_dir, holdout_dir, test_dir)
    if any(p is not None for p in external):
        if any(p is None for p in external):
            raise ValueError("Supply all four parent packages or use the self-contained report")
        for source, inside in zip(external, retained):
            if manifest_hash(source) != manifest_hash(inside):
                raise ValueError("Report parent identity differs from its retained evidence")
    headers = _verify_chain(*retained)
    with TemporaryDirectory(prefix="stockrank-report-replay-") as temp:
        replay = Path(temp)
        header = _render(*retained, replay, headers)
        expected = {"inputs/" + name + "/" + str(path.relative_to(source).as_posix())
                    for name, source in zip(_INPUTS, retained) for path in source.rglob("*") if path.is_file()}
        for path in replay.rglob("*"):
            if path.is_file():
                name = path.relative_to(replay).as_posix()
                expected.add(name)
                if sha256_file(path) != manifest["files"].get(name):
                    raise ValueError(f"Report replay disagrees with {name}")
        if set(manifest["files"]) != expected:
            raise ValueError("Report contains unexpected or missing report files")
        actual = {key: value for key, value in manifest.items() if key not in {"schema_version", "artifact_type", "files"}}
        if actual != header:
            raise ValueError("Report metadata differs from verified evidence")
    return manifest
