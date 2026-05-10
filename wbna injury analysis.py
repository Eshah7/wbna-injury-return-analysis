# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "arviz>=0.23.4",
#     "marimo>=0.23.3",
#     "numpy>=2.4.4",
#     "pandas>=3.0.2",
#     "plotly>=6.7.0",
#     "pymc>=5.28.5",
# ]
# ///

import marimo

__generated_with = "0.23.3"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # 🏀 WNBA Injury Return Analysis
    ### *Using Bayesian Statistics to Understand the Cost of Coming Back Too Soon*

    ---

    **The Big Question:** When WNBA players return from injury earlier than expected, does their performance suffer more?

    This notebook walks through a full Bayesian analysis pipeline:
    1. **Stage 1 — Data**: Load injury records + per-game player stats from nba_api
    2. **Stage 2 — Models**: Three Bayesian models (survival, regression, hierarchical)
    3. **Stage 3 — Analysis**: Return date forecasts, early-return flags, performance impact

    *Written for [The Brain Dump](https://eshashah.substack.com/) — explained in plain English throughout.*
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Stage 1 — Data
    """)
    return


@app.cell
def _():
    import warnings
    warnings.filterwarnings("ignore")
    import pandas as pd
    import numpy as np
    from pathlib import Path
    import json
    import time

    return Path, np, pd, time


@app.cell
def _(pd):
    xl = pd.ExcelFile("data/WNBA Injury Tracker.xlsx")
    _yearly_sheets = [s for s in xl.sheet_names if "Injuries" in s and s != "Data Visualizations"]

    _dfs = []
    for _sheet in _yearly_sheets:
        _df = xl.parse(_sheet)
        _df["source_sheet"] = _sheet
        _dfs.append(_df)

    _injuries_raw = pd.concat(_dfs, ignore_index=True)
    _injuries_raw.columns = _injuries_raw.columns.str.strip().str.replace(" ", "_")

    _core_cols = ["Athlete", "Team", "Body_Part", "Date_Injured", "Date_Returned",
                  "Total_Games_Missed", "Position", "BMI", "source_sheet"]
    _injuries = (
        _injuries_raw[_core_cols]
        .dropna(subset=["Athlete", "Date_Injured"])
        .copy()
    )
    _injuries["Date_Injured"] = pd.to_datetime(_injuries["Date_Injured"], errors="coerce")
    _injuries["Date_Returned"] = pd.to_datetime(_injuries["Date_Returned"], errors="coerce")
    _injuries["days_missed"] = _injuries["Total_Games_Missed"] * 2.5
    _injuries["season"] = _injuries["Date_Injured"].dt.year

    # Position: 1=Guard, 2=Forward/Center — fill missing with median
    _injuries["position"] = _injuries["Position"].fillna(_injuries["Position"].median())

    # Prior injury count per player: how many times has this athlete been injured before this record
    _injuries = _injuries.sort_values(["Athlete", "Date_Injured"]).reset_index(drop=True)
    _injuries["prior_injuries"] = _injuries.groupby("Athlete").cumcount()  # 0 for first injury

    # Career experience proxy: seasons since first injury in dataset (0-indexed)
    _first_season = _injuries.groupby("Athlete")["season"].min().rename("first_season")
    _injuries = _injuries.join(_first_season, on="Athlete")
    _injuries["career_year"] = _injuries["season"] - _injuries["first_season"]

    injuries_clean = _injuries.dropna(subset=["days_missed"]).copy()
    injuries_clean = injuries_clean[injuries_clean["days_missed"] > 0].reset_index(drop=True)

    print(f"Total injury records with days_missed: {len(injuries_clean)}")
    print(f"Seasons: {sorted(injuries_clean['season'].unique())}")
    print(f"Position distribution: {injuries_clean['position'].value_counts().to_dict()}")
    print(f"Prior injuries range: {injuries_clean['prior_injuries'].min()}–{injuries_clean['prior_injuries'].max()}")
    print(f"Top body parts:\n{injuries_clean['Body_Part'].value_counts().head(10)}")
    return (injuries_clean,)


@app.cell
def _(injuries_clean, pd):
    def categorize_injury(body_part):
        if pd.isna(body_part):
            return None
        bp = str(body_part).lower()
        # Exclude non-musculoskeletal — different recovery dynamics entirely
        if any(x in bp for x in ["illness", "covid", "rest", "pneumothorax", "mental health", "return to play"]):
            return None
        if any(x in bp for x in ["knee", "acl", "mcl", "pcl", "meniscus", "meniscectomy", "patella"]):
            return "Knee"
        elif any(x in bp for x in ["ankle", "achilles"]):
            return "Ankle/Achilles"
        elif any(x in bp for x in ["foot", "plantar", "toe", "heel", "lisfranc"]):
            return "Foot"
        elif any(x in bp for x in ["hamstring", "quad", "calf", "thigh", "hip", "groin", "glute",
                                    "leg", "lower leg", "tibial"]):
            return "Lower Body Muscle"
        elif any(x in bp for x in ["back", "spine", "lumbar", "neck", "rib", "abdomen"]):
            return "Back/Spine"
        elif any(x in bp for x in ["shoulder", "rotator"]):
            return "Shoulder"
        elif any(x in bp for x in ["hand", "finger", "wrist", "elbow", "arm", "thumb"]):
            return "Upper Extremity"
        elif any(x in bp for x in ["concussion", "head"]):
            return "Head/Concussion"
        else:
            return None  # face, eye, jaw, nose — too few, not meaningful for modeling

    _injuries_typed = injuries_clean.copy()
    _injuries_typed["injury_type"] = _injuries_typed["Body_Part"].apply(categorize_injury)
    _injuries_typed = _injuries_typed[_injuries_typed["injury_type"].notna()].copy()

    _type_counts = _injuries_typed["injury_type"].value_counts()
    print("Injury type distribution:")
    print(_type_counts)

    valid_types = _type_counts[_type_counts >= 10].index.tolist()
    injuries_model = _injuries_typed[_injuries_typed["injury_type"].isin(valid_types)].copy()
    injuries_model["injury_type_idx"] = pd.Categorical(injuries_model["injury_type"]).codes

    print(f"\nInjury types used in models: {valid_types}")
    print(f"Records for modeling: {len(injuries_model)}")
    return (injuries_model,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Fetching WNBA Game Logs from nba_api

    We pull per-game statistics for players in our dataset. Results are cached locally
    in `data/wnba_gamelogs_cache.csv` — the API is slow, so we only hit it once.

    **What we compute:**
    - `pre_injury_avg`: average PTS/REB/AST over the 5 games *before* the injury
    - `post_return_avg`: average PTS/REB/AST over the first 5 games *after* return
    - `performance_drop`: post − pre (negative = worse after return)
    """)
    return


@app.cell
def _(Path, injuries_clean, pd, time):
    CACHE_PATH = Path("data/wnba_gamelogs_cache.csv")

    def _fetch_wnba_gamelogs():
        from nba_api.stats.endpoints import PlayerGameLog
        from nba_api.stats.static import players as nba_players

        athlete_names = injuries_clean["Athlete"].dropna().unique()

        # Use the WNBA-specific lookup function
        name_to_id = {}
        for _name in athlete_names:
            try:
                _matches = nba_players.find_wnba_players_by_full_name(_name.strip())
                if _matches:
                    name_to_id[_name] = _matches[0]["id"]
            except Exception:
                pass

        print(f"Matched {len(name_to_id)}/{len(athlete_names)} players to IDs")

        # WNBA seasons use single-year format; param is league_id_nullable
        _seasons = ["2023", "2024", "2025"]
        _all_logs = []
        for _player_name, _player_id in name_to_id.items():
            for _season in _seasons:
                try:
                    _gl = PlayerGameLog(
                        player_id=_player_id,
                        season=_season,
                        league_id_nullable="10",
                        timeout=30
                    ).get_data_frames()[0]
                    if not _gl.empty:
                        _gl["Athlete"] = _player_name
                        _all_logs.append(_gl)
                    time.sleep(0.6)
                except Exception:
                    pass

        if not _all_logs:
            return pd.DataFrame()
        _df = pd.concat(_all_logs, ignore_index=True)
        _df["GAME_DATE"] = pd.to_datetime(_df["GAME_DATE"])
        return _df

    if CACHE_PATH.exists():
        gamelogs = pd.read_csv(CACHE_PATH, parse_dates=["GAME_DATE"])
        print(f"Loaded {len(gamelogs)} game logs from cache")
    else:
        print("Fetching from nba_api (this takes a few minutes)...")
        gamelogs = _fetch_wnba_gamelogs()
        if not gamelogs.empty:
            gamelogs.to_csv(CACHE_PATH, index=False)
            print(f"Cached {len(gamelogs)} game logs")
        else:
            print("No game logs fetched — using injury data only.")
    return (gamelogs,)


@app.cell
def _(gamelogs, injuries_model, np, pd):
    USE_API_DATA = not gamelogs.empty and "Athlete" in gamelogs.columns

    if USE_API_DATA:
        def _perf_window(athlete, ref_date, logs, n=5, before=True):
            _pl = logs[logs["Athlete"] == athlete].sort_values("GAME_DATE")
            _w = _pl[_pl["GAME_DATE"] < ref_date].tail(n) if before else _pl[_pl["GAME_DATE"] > ref_date].head(n)
            return _w[["PTS", "REB", "AST"]].mean().to_dict() if len(_w) >= 3 else None

        _records = []
        for _, _row in injuries_model.iterrows():
            if pd.isna(_row["Date_Injured"]) or pd.isna(_row["Date_Returned"]):
                continue
            _pre = _perf_window(_row["Athlete"], _row["Date_Injured"], gamelogs, before=True)
            _post = _perf_window(_row["Athlete"], _row["Date_Returned"], gamelogs, before=False)
            if _pre and _post:
                _records.append({
                    "Athlete": _row["Athlete"],
                    "injury_type": _row["injury_type"],
                    "injury_type_idx": _row["injury_type_idx"],
                    "days_missed": _row["days_missed"],
                    "season": _row["season"],
                    "position": _row["position"],
                    "prior_injuries": _row["prior_injuries"],
                    "career_year": _row["career_year"],
                    "pre_pts": _pre["PTS"], "pre_reb": _pre["REB"], "pre_ast": _pre["AST"],
                    "post_pts": _post["PTS"], "post_reb": _post["REB"], "post_ast": _post["AST"],
                    "pts_drop": _post["PTS"] - _pre["PTS"],
                    "composite_drop": (_post["PTS"] - _pre["PTS"]) + (_post["REB"] - _pre["REB"]) + (_post["AST"] - _pre["AST"]),
                })
        merged = pd.DataFrame(_records)
        print(f"Merged records with pre/post stats: {len(merged)}")
    else:
        merged = injuries_model[["Athlete", "injury_type", "injury_type_idx", "days_missed", "season",
                                  "position", "prior_injuries", "career_year"]].copy()
        merged["pts_drop"] = np.nan
        merged["composite_drop"] = np.nan
        print("Running in injury-data-only mode (no nba_api game logs)")
    return USE_API_DATA, merged


@app.cell
def _(mo):
    mo.md("""
    ## Stage 2 — Bayesian Models
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Model A: Bayesian Survival Analysis (Weibull)

    **Plain English:** Imagine you're a betting person. For each type of injury,
    you want to know: *"How many days does it typically take before a player can return?"*

    We use a **Weibull survival model** — the statistics equivalent of saying
    "healing is not constant; it speeds up or slows down over time."

    ---

    **Why Weibull, not Exponential?**

    The simpler model (Exponential) assumes the probability of returning is the
    *same every day* — like flipping a coin. That's unrealistic for injuries.
    Ankle sprains don't suddenly heal on day 14; recovery accelerates as
    inflammation reduces.

    The **Weibull** model has a shape parameter **β (beta)**:
    - **β < 1** → recovery slows over time (stubborn injuries like ACL tears)
    - **β = 1** → constant rate (same as Exponential)
    - **β > 1** → recovery accelerates over time (typical soft tissue injuries)

    So by inspecting β per injury type, we learn something clinically meaningful
    about *how* recovery unfolds — not just *when*.

    ---

    **The Bayesian Part:** Instead of one answer, we get a *distribution* of
    plausible return timelines. The 95% credible interval tells us: "We're 95%
    confident the median return time for a knee injury is between X and Y days."
    """)
    return


@app.cell
def _(injuries_model):
    import pymc as pm
    import arviz as az

    _injury_types_list = sorted(injuries_model["injury_type"].unique())
    n_types = len(_injury_types_list)
    injury_types_list = _injury_types_list
    _type_to_idx = {t: i for i, t in enumerate(_injury_types_list)}
    _im = injuries_model.copy()
    _im["type_idx"] = _im["injury_type"].map(_type_to_idx)

    days = _im["days_missed"].values.astype(float)
    type_idx = _im["type_idx"].values.astype(int)

    with pm.Model() as _survival_model:
        alpha_s = pm.HalfNormal("alpha_s", sigma=50, shape=n_types)
        beta_s = pm.HalfNormal("beta_s", sigma=2, shape=n_types)
        _obs = pm.Weibull("obs", alpha=alpha_s[type_idx], beta=beta_s[type_idx], observed=days)
        trace_survival = pm.sample(
            500, tune=200, chains=2, target_accept=0.9,
            progressbar=True, random_seed=42
        )

    print("Survival model sampling complete.")
    print(az.summary(trace_survival, var_names=["alpha_s", "beta_s"]).to_string())
    return az, days, injury_types_list, n_types, pm, trace_survival, type_idx


@app.cell
def _(az, injury_types_list, np, pd, trace_survival):
    import plotly.graph_objects as go
    import plotly.express as px

    _alpha_post = trace_survival.posterior["alpha_s"].values
    _beta_post = trace_survival.posterior["beta_s"].values
    _median_samples = _alpha_post * (np.log(2) ** (1.0 / _beta_post))
    _median_samples = _median_samples.reshape(-1, _median_samples.shape[-1])

    _rows = []
    for _i, _itype in enumerate(injury_types_list):
        _s = _median_samples[:, _i]
        _hdi = az.hdi(_s, hdi_prob=0.94)
        _rows.append({
            "injury_type": _itype,
            "median_days": float(np.median(_s)),
            "hdi_low": float(_hdi[0]),
            "hdi_high": float(_hdi[1]),
        })

    survival_summary = pd.DataFrame(_rows).sort_values("median_days", ascending=False)
    print(survival_summary.to_string(index=False))
    return go, px, survival_summary


@app.cell
def _(go, survival_summary):
    fig_survival = go.Figure()
    for _, _row in survival_summary.iterrows():
        fig_survival.add_trace(go.Scatter(
            x=[_row["hdi_low"], _row["hdi_high"]],
            y=[_row["injury_type"], _row["injury_type"]],
            mode="lines", line=dict(color="#6366f1", width=6),
            showlegend=False,
            hovertemplate=f"<b>{_row['injury_type']}</b><br>94% HDI: {_row['hdi_low']:.1f}–{_row['hdi_high']:.1f} days<extra></extra>"
        ))
        fig_survival.add_trace(go.Scatter(
            x=[_row["median_days"]], y=[_row["injury_type"]],
            mode="markers", marker=dict(color="#f43f5e", size=12, symbol="diamond"),
            showlegend=False,
            hovertemplate=f"<b>{_row['injury_type']}</b><br>Posterior median: {_row['median_days']:.1f} days<extra></extra>"
        ))
    fig_survival.update_layout(
        title="<b>Model A: Predicted Recovery Time by Injury Type</b><br><sup>Diamond = posterior median | Bar = 94% credible interval</sup>",
        xaxis_title="Days Missed (Predicted)", yaxis_title="Injury Type",
        height=500, template="plotly_white", font=dict(family="Inter, sans-serif", size=13),
    )
    fig_survival
    return


@app.cell
def _(mo):
    mo.md(r"""
    **How to read this chart:**

    Each bar is the **94% credible interval** — a range we're 94% confident contains the
    true typical recovery time. The diamond is the **posterior median** (best single estimate).

    - **Wider bars** = more uncertainty (fewer cases or high player-to-player variability)
    - Injuries where HDI barely overlaps with others are statistically distinguishable

    *If a player returns before the left edge of their injury type's bar, they came back
    significantly earlier than expected — our "early return" flag.*
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Model B: Flagging Early Returners

    **Plain English:** Now that we have a Bayesian estimate of how long each injury
    *should* take, we compare it to how long each player *actually* missed.

    Anyone back **before the posterior median** for their injury type gets flagged
    as an **early returner** — our key grouping variable for the performance analysis.

    *Like a doctor's expected recovery timeline: if you're back before they said
    you'd be ready, you're in this group.*
    """)
    return


@app.cell
def _(injuries_model, survival_summary):
    injuries_flagged = injuries_model.merge(
        survival_summary[["injury_type", "median_days"]].rename(columns={"median_days": "expected_days"}),
        on="injury_type", how="left"
    )
    injuries_flagged["early_return"] = (
        injuries_flagged["days_missed"] < injuries_flagged["expected_days"]
    ).astype(int)

    _n_early = injuries_flagged["early_return"].sum()
    _n_total = len(injuries_flagged)
    print(f"Early returners: {_n_early}/{_n_total} ({100*_n_early/_n_total:.1f}%)")
    print("\nEarly return rate by injury type:")
    print(injuries_flagged.groupby("injury_type")[["early_return"]].mean().sort_values("early_return", ascending=False).to_string())
    return (injuries_flagged,)


@app.cell
def _(injuries_flagged, px):
    _er = (
        injuries_flagged.groupby("injury_type")["early_return"]
        .agg(["mean", "count"]).reset_index()
        .rename(columns={"mean": "early_return_rate", "count": "n"})
        .sort_values("early_return_rate", ascending=False)
    )
    fig_early = px.bar(
        _er, x="injury_type", y="early_return_rate",
        text=_er["n"].apply(lambda x: f"n={x}"),
        color="early_return_rate", color_continuous_scale="RdYlGn_r",
        labels={"injury_type": "Injury Type", "early_return_rate": "Fraction Who Returned Early"},
        title="<b>Early Return Rate by Injury Type</b><br><sup>Fraction of players who returned before the posterior median expected recovery time</sup>",
    )
    fig_early.update_traces(textposition="outside")
    fig_early.update_layout(
        template="plotly_white", height=450, showlegend=False,
        coloraxis_showscale=False, font=dict(family="Inter, sans-serif", size=13),
    )
    fig_early
    return


@app.cell
def _(mo):
    mo.md(r"""
    **How to read this chart:**

    A rate of 50% means half the players with that injury came back before the model's
    expected timeline. Rates above 50% suggest systemic pressure for that injury category.

    - Are soft-tissue injuries (hammies, calves) rushed more than structural ones (ACL)?
    - Is there a team effect — do certain franchises return players faster?
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Model C: Bayesian Regression — Does Early Return Hurt Performance?

    **Plain English:** We build a model that asks: *"After accounting for how serious
    the injury was, do players who came back too soon perform worse?"*

    **Why Bayesian regression instead of a t-test?**
    A t-test gives you yes/no: "significant or not." Bayesian regression gives you
    a *distribution* — it quantifies *how much* early return hurts and *how certain we are*.
    If the 95% credible interval for the early-return effect is entirely negative,
    that's strong evidence of a real cost.

    **Variables:**
    - **Outcome**: composite performance drop (PTS + REB + AST: post minus pre)
    - **Predictors** (all continuous predictors standardized):
      - `early_return` — did the player return before the posterior median expected timeline?
      - `injury severity` — days missed (higher = more severe)
      - `prior injuries` — how many times this player was injured before this incident
      - `career year` — years since first appearance in dataset (proxy for experience/age)
      - `position` — guard (−0.5) vs. forward/center (+0.5)
    """)
    return


@app.cell
def _(USE_API_DATA, merged):
    if USE_API_DATA and len(merged) > 10:
        perf = merged.dropna(subset=["composite_drop"]).copy()
        # Use raw median days per injury type as expected threshold (no dependency on PyMC)
        _exp = perf.groupby("injury_type")["days_missed"].median()
        perf["expected_days"] = perf["injury_type"].map(_exp)
        perf["early_return"] = (perf["days_missed"] < perf["expected_days"]).astype(int)
        print(f"Performance records for analysis: {len(perf)}")
        print(perf["injury_type"].value_counts().to_string())
    else:
        perf = None
    return (perf,)


@app.cell
def _(USE_API_DATA, mo, perf, pm):
    if USE_API_DATA and perf is not None and len(perf) > 10:
        def _std(x):
            return (x - x.mean()) / x.std() if x.std() > 0 else x * 0.0

        _y = perf["composite_drop"].values.astype(float)
        _x_early = perf["early_return"].values.astype(float)
        _x_sev = _std(perf["days_missed"].values.astype(float))
        _x_prior = _std(perf["prior_injuries"].values.astype(float))
        _x_career = _std(perf["career_year"].values.astype(float))
        _x_pos = (perf["position"].values.astype(float) - 1.5)

        with pm.Model() as _reg_model:
            _intercept = pm.Normal("intercept", mu=0, sigma=5)
            _beta_early = pm.Normal("beta_early", mu=0, sigma=3)
            _beta_sev = pm.Normal("beta_severity", mu=0, sigma=3)
            _beta_prior = pm.Normal("beta_prior_injuries", mu=0, sigma=3)
            _beta_career = pm.Normal("beta_career_year", mu=0, sigma=3)
            _beta_pos = pm.Normal("beta_position", mu=0, sigma=3)
            _sigma = pm.HalfNormal("sigma", sigma=5)
            _mu = (
                _intercept
                + _beta_early * _x_early
                + _beta_sev * _x_sev
                + _beta_prior * _x_prior
                + _beta_career * _x_career
                + _beta_pos * _x_pos
            )
            pm.Normal("obs_perf", mu=_mu, sigma=_sigma, observed=_y)
            trace_regression = pm.sample(
                1000, tune=500, chains=2, target_accept=0.9,
                progressbar=True, random_seed=42
            )

        import arviz as _az
        print("Regression model complete.")
        print(_az.summary(trace_regression, var_names=[
            "beta_early", "beta_severity", "beta_prior_injuries",
            "beta_career_year", "beta_position"
        ]).to_string())
        has_regression = True
    else:
        trace_regression = None
        has_regression = False
        mo.md("*Regression model skipped — requires nba_api game log data.*")
    return has_regression, trace_regression


@app.cell
def _(go, has_regression, mo, np, trace_regression):
    if has_regression:
        _coefs = [
            ("Early Return", "beta_early", "#f43f5e"),
            ("Injury Severity", "beta_severity", "#6366f1"),
            ("Prior Injuries", "beta_prior_injuries", "#f59e0b"),
            ("Career Year", "beta_career_year", "#10b981"),
            ("Position (Fwd vs Guard)", "beta_position", "#8b5cf6"),
        ]

        fig_regression = go.Figure()
        for _label, _var, _color in _coefs:
            _samp = trace_regression.posterior[_var].values.flatten()
            fig_regression.add_trace(go.Violin(
                x=_samp, name=_label, fillcolor=_color, opacity=0.6,
                line_color=_color, orientation="h", meanline_visible=True, showlegend=True,
            ))
            fig_regression.add_vline(
                x=float(np.median(_samp)), line_dash="dash", line_color=_color,
                annotation_text=f"{np.median(_samp):.2f}", annotation_font_color=_color,
            )
        fig_regression.add_vline(x=0, line_dash="dot", line_color="gray",
                                 annotation_text="No effect", annotation_position="top left")
        fig_regression.update_layout(
            title="<b>Model C: Effect on Post-Return Performance</b><br><sup>Posterior distributions — left of 0 means worse performance (all predictors standardized)</sup>",
            xaxis_title="Change in Composite Stats (PTS+REB+AST)",
            template="plotly_white", height=500, font=dict(family="Inter, sans-serif", size=13),
        )
        fig_regression
    else:
        mo.md("*Visualization requires game log data from nba_api.*")
    return


@app.cell
def _(mo):
    mo.md(r"""
    **How to read this chart:**

    Each curve is a **posterior distribution** — the model's belief about the true effect size.

    - **Early Return Effect mostly left of 0**: early returners perform worse ✓ hypothesis supported
    - **Straddles 0**: ambiguous — can't confidently say early return hurts
    - **Width of curve**: narrow = confident; wide = need more data

    *The beauty of Bayesian: honest uncertainty, not a false yes/no.*
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Model D: Hierarchical Bayesian Model

    **Plain English:** What if we only have 12 ankle injuries? A **hierarchical model**
    lets injury types *borrow strength* from each other — "we don't know much about
    wrist injuries specifically, but we know a lot about injuries in general."

    This is called **partial pooling**:
    - **No pooling**: each injury type is modeled completely independently
    - **Full pooling**: lump everything together, ignore type differences
    - **Partial pooling**: each type has its own estimate, *pulled toward the group average*
      proportionally to how little data we have for it

    *Clinically: this is why population studies matter for individual prognosis —
    data from other patients informs your patient's treatment.*
    """)
    return


@app.cell
def _(days, n_types, pm, type_idx):
    with pm.Model() as _hier_model:
        _mu_alpha = pm.HalfNormal("mu_alpha", sigma=30)
        _sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=20)
        _mu_beta = pm.HalfNormal("mu_beta", sigma=2)
        _sigma_beta = pm.HalfNormal("sigma_beta", sigma=1)

        _alpha_offset = pm.Normal("alpha_offset", mu=0, sigma=1, shape=n_types)
        _beta_offset = pm.Normal("beta_offset", mu=0, sigma=1, shape=n_types)

        alpha_h = pm.Deterministic("alpha_h", _mu_alpha + _alpha_offset * _sigma_alpha)
        beta_h = pm.Deterministic("beta_h", _mu_beta + _beta_offset * _sigma_beta)

        _alpha_pos = pm.math.abs(alpha_h) + 0.01
        _beta_pos = pm.math.abs(beta_h) + 0.01

        pm.Weibull("obs_h", alpha=_alpha_pos[type_idx], beta=_beta_pos[type_idx], observed=days)
        trace_hierarchical = pm.sample(
            500, tune=200, chains=2, target_accept=0.9,
            progressbar=True, random_seed=42
        )

    print("Hierarchical model sampling complete.")
    return (trace_hierarchical,)


@app.cell
def _(az, go, injury_types_list, np, pd, trace_hierarchical):
    _alpha_h_post = trace_hierarchical.posterior["alpha_h"].values.reshape(-1, len(injury_types_list))
    _beta_h_post = trace_hierarchical.posterior["beta_h"].values.reshape(-1, len(injury_types_list))
    _median_h = np.abs(_alpha_h_post) * (np.log(2) ** (1.0 / np.abs(_beta_h_post)))

    _rows_h = []
    for _i, _itype in enumerate(injury_types_list):
        _s = _median_h[:, _i]
        _hdi = az.hdi(_s, hdi_prob=0.94)
        _rows_h.append({
            "injury_type": _itype,
            "hier_median": float(np.median(_s)),
            "hier_low": float(_hdi[0]),
            "hier_high": float(_hdi[1]),
        })

    hier_summary = pd.DataFrame(_rows_h).sort_values("hier_median", ascending=False)

    fig_hier = go.Figure()
    for _, _hrow in hier_summary.iterrows():
        fig_hier.add_trace(go.Scatter(
            x=[_hrow["hier_low"], _hrow["hier_high"]],
            y=[_hrow["injury_type"], _hrow["injury_type"]],
            mode="lines", line=dict(color="#10b981", width=6), showlegend=False,
            hovertemplate=f"<b>{_hrow['injury_type']}</b><br>Hierarchical 94% HDI: {_hrow['hier_low']:.1f}–{_hrow['hier_high']:.1f} days<extra></extra>"
        ))
        fig_hier.add_trace(go.Scatter(
            x=[_hrow["hier_median"]], y=[_hrow["injury_type"]],
            mode="markers", marker=dict(color="#065f46", size=12, symbol="diamond"),
            showlegend=False,
        ))
    fig_hier.update_layout(
        title="<b>Model D: Hierarchical Model — Recovery Time Estimates</b><br><sup>Partial pooling shrinks uncertain estimates toward the group mean</sup>",
        xaxis_title="Days Missed (Predicted)", yaxis_title="Injury Type",
        height=500, template="plotly_white", font=dict(family="Inter, sans-serif", size=13),
    )
    fig_hier
    return


@app.cell
def _(mo):
    mo.md(r"""
    **How to read this vs Model A:**

    - **Narrower intervals for rare injury types** — they've borrowed from the group
    - **Similar estimates for common types** — enough data to stand on their own
    - Overall, the hierarchical model is more **conservative and honest**

    The amount of "shrinkage" toward the group mean tells you how much a given
    injury type relies on borrowing vs. its own data.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Stage 3 — Analysis & Insights
    """)
    return


@app.cell
def _(go, injuries_flagged, px):
    fig_dist = px.strip(
        injuries_flagged,
        x="injury_type", y="days_missed",
        color="early_return",
        hover_data=["Athlete", "expected_days"],
        color_discrete_map={0: "#6366f1", 1: "#f43f5e"},
        labels={"days_missed": "Actual Days Missed", "injury_type": "Injury Type", "early_return": "Early Return"},
        title="<b>Actual vs Expected Recovery Time</b><br><sup>Red = returned before model's posterior median | Blue = returned on/after expected</sup>",
    )
    for _, _erow in injuries_flagged.drop_duplicates("injury_type").iterrows():
        fig_dist.add_trace(go.Scatter(
            x=[_erow["injury_type"]], y=[_erow["expected_days"]],
            mode="markers",
            marker=dict(symbol="line-ew", size=20, color="black", line=dict(width=3, color="black")),
            name="Expected (posterior median)", showlegend=False,
            hovertemplate=f"Expected: {_erow['expected_days']:.1f} days<extra></extra>"
        ))
    fig_dist.update_layout(template="plotly_white", height=550, font=dict(family="Inter, sans-serif", size=13))
    fig_dist
    return


@app.cell
def _(mo):
    mo.md(r"""
    **How to read this chart:**

    Each dot is one injury event. **Red dots returned before the expected timeline**
    (below the black bar for their injury type). Look for clusters of red — are certain
    injury types systematically rushed? Are certain players always red?

    *The black bar is the Bayesian posterior median — a probabilistic estimate of when
    healing typically completes, not a hard rule.*
    """)
    return


@app.cell
def _(USE_API_DATA, go, np, perf, px):
    if USE_API_DATA and perf is not None and len(perf) > 0:
        fig_perf = px.scatter(
            perf, x="days_missed", y="composite_drop",
            color=perf["early_return"].map({0: "On-time / Late", 1: "Early Return"}),
            color_discrete_map={"On-time / Late": "#6366f1", "Early Return": "#f43f5e"},
            hover_data=["Athlete", "injury_type"],
            labels={"days_missed": "Days Missed", "composite_drop": "Performance Change (PTS+REB+AST, post−pre)"},
            title="<b>Performance Impact: Early vs On-Time Returners</b><br><sup>Below 0 = worse performance after returning | Red = early returner</sup>",
        )
        fig_perf.add_hline(y=0, line_dash="dot", line_color="gray", annotation_text="No performance change")
        for _group, _color_g in [("Early Return", "#f43f5e"), ("On-time / Late", "#6366f1")]:
            _subset = perf[perf["early_return"] == (1 if _group == "Early Return" else 0)]
            if len(_subset) > 3:
                _z = np.polyfit(_subset["days_missed"], _subset["composite_drop"], 1)
                _x_line = np.linspace(_subset["days_missed"].min(), _subset["days_missed"].max(), 50)
                fig_perf.add_trace(go.Scatter(
                    x=_x_line, y=np.polyval(_z, _x_line),
                    mode="lines", line=dict(color=_color_g, dash="dash", width=2),
                    name=f"{_group} trend", showlegend=True,
                ))
        fig_perf.update_layout(template="plotly_white", height=500, font=dict(family="Inter, sans-serif", size=13))
        fig_perf
    return


@app.cell
def _(mo):
    mo.md(r"""
    **How to read this chart:**

    - **X-axis**: Days actually missed
    - **Y-axis**: Performance change post-return (negative = worse)
    - **Red dots (early returners)** clustered below zero = hypothesis supported

    The **trend lines** show if early returners' drops worsen with injury severity —
    the more serious the injury they rushed back from, the bigger the cost.

    *If red and blue lines slope differently, that's a clinically meaningful signal.*
    """)
    return


@app.cell
def _(USE_API_DATA, go, np, perf):
    if USE_API_DATA and perf is not None and len(perf) > 0:
        # Sort by raw median days per injury type
        _exp_days = perf.groupby("injury_type")["days_missed"].median()
        _order = _exp_days.sort_values(ascending=False).index.tolist()

        # Bootstrap 94% CI of mean per group
        def _boot_ci(vals, n_boot=2000):
            rng = np.random.default_rng(42)
            means = [rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n_boot)]
            return float(np.percentile(means, 3)), float(np.percentile(means, 97))

        _rows = []
        for _itype in _order:
            for _er, _label in [(1, "Early Return"), (0, "On-time / Late")]:
                _vals = perf[(perf["injury_type"] == _itype) & (perf["early_return"] == _er)]["composite_drop"].dropna().values
                if len(_vals) < 3:
                    continue
                _lo, _hi = _boot_ci(_vals)
                _rows.append({
                    "injury_type": _itype,
                    "label": _label,
                    "mean": float(_vals.mean()),
                    "ci_lo": _lo,
                    "ci_hi": _hi,
                    "n": len(_vals),
                    "exp_days": _exp_days.get(_itype, float("nan")),
                })

        import pandas as _pd
        _s = _pd.DataFrame(_rows)

        _colors = {"Early Return": "#f43f5e", "On-time / Late": "#6366f1"}
        fig_perf_by_type = go.Figure()

        for _label, _color in _colors.items():
            _sub = _s[_s["label"] == _label].reset_index(drop=True)
            # CI bar per row
            for _, _r in _sub.iterrows():
                fig_perf_by_type.add_trace(go.Scatter(
                    x=[_r["ci_lo"], _r["ci_hi"]],
                    y=[_r["injury_type"], _r["injury_type"]],
                    mode="lines",
                    line=dict(color=_color, width=6),
                    showlegend=False,
                    hovertemplate=f"<b>{_r['injury_type']}</b> ({_label})<br>94% CI: {_r['ci_lo']:.2f} to {_r['ci_hi']:.2f}<br>n={_r['n']}<extra></extra>",
                ))
            # Mean dots + n labels — one trace per group for legend
            fig_perf_by_type.add_trace(go.Scatter(
                x=_sub["mean"].tolist(),
                y=_sub["injury_type"].tolist(),
                mode="markers+text",
                name=_label,
                marker=dict(color=_color, size=12, symbol="circle", line=dict(color="white", width=1.5)),
                text=_sub["n"].apply(lambda n: f"n={n}").tolist(),
                textposition="top center",
                textfont=dict(size=10, color=_color),
                hovertemplate="<b>%{y}</b><br>Mean: %{x:.2f}<extra></extra>",
            ))

        fig_perf_by_type.add_vline(x=0, line_dash="dot", line_color="#999",
                                   annotation_text="No change", annotation_position="top left",
                                   annotation_font_color="#999")

        # Annotate expected days on right margin
        for _itype, _d in _exp_days.items():
            fig_perf_by_type.add_annotation(
                x=1.02, xref="paper", y=_itype, yref="y",
                text=f"{_d:.0f}d expected",
                showarrow=False, xanchor="left",
                font=dict(size=10, color="#f59e0b"),
            )

        fig_perf_by_type.update_layout(
            title="<b>Performance Change by Injury Type: Early vs On-Time Return</b><br>"
                  "<sup>Dot = mean composite change (PTS+REB+AST post−pre) | Bar = 94% bootstrap CI | Amber = expected recovery days</sup>",
            xaxis_title="Composite Performance Change (PTS+REB+AST, post−pre)",
            yaxis=dict(categoryorder="array", categoryarray=list(reversed(_order))),
            template="plotly_white",
            height=520,
            font=dict(family="Inter, sans-serif", size=13),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(r=120),
        )
        fig_perf_by_type
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---

    ## Questions for the Doctor

    Based on the data and model outputs, here are the most interesting follow-up
    questions to explore in a clinical conversation:

    ---

    ### On Recovery Timelines
    1. **Do these Bayesian recovery windows match clinical expectations?**
       The model learned from games-missed data — do the predicted timelines align
       with what you'd prescribe as return-to-play criteria?

    2. **Which injury types show the most variability, and why?**
       Wide credible intervals suggest high player-to-player differences — is this
       driven by injury severity, surgical vs. conservative management, or age?

    3. **Are there body parts where players never return to baseline?**
       The data may show permanent performance reduction for certain structural injuries
       (e.g., multiple knee surgeries). Is this clinically documented?

    ---

    ### On Early Return
    4. **Is the early return signal driven by player decisions or team pressure?**
       What's the actual decision-making process for clearing a player before
       the expected window?

    5. **Do early returners show different *types* of performance decline?**
       Does shooting efficiency drop differently than minutes played?
       Is it fatigue, pain compensation, or psychological?

    6. **What's the re-injury rate for early returners?**
       The dataset has `Number_of_Inj` — can we track whether early returners
       appear again with the same injury within the same or next season?

    ---

    ### On Specific Populations
    7. **Does BMI moderate recovery speed?**
       The dataset has BMI — is there a known relationship between body composition
       and soft-tissue vs. structural injury recovery?

    8. **Is early return more common in the WNBA than the NBA for comparable injuries?**
       Given roster size and contract structure differences, do WNBA players face
       different pressures to return early?

    ---

    *This notebook was built for [The Brain Dump](https://eshashah.substack.com/)
    using PyMC (Bayesian modeling) and nba_api (player statistics).*
    """)
    return


if __name__ == "__main__":
    app.run()
