# World Cup Match Predictor

**An ensemble statistical system for FIFA World Cup 2026 match analysis**

World Cup Match Predictor estimates win / draw / loss probabilities, exact-score distributions, and knockout advancement chances from historical international results, Elo ratings, and competition-aware sample weights. The repository is a research codebase with a Streamlit dashboard for inspecting fixtures, model components, and validation metrics.

<p align="center">
  <img src="assets/figures/system-architecture.svg" alt="System architecture of the forecasting stack" width="920"/>
</p>

---

## Abstract

International football forecasting is a low-scoring, high-variance prediction problem. Match outcomes are ordered categories, draws are common, and the information content of a friendly is not comparable to that of a World Cup fixture. World Cup Match Predictor addresses this setting with a three-component ensemble:

1. a Dixon–Coles Poisson score model that produces a joint distribution over scorelines;
2. a draw-aware ordered logistic model on engineered match features;
3. a calibrated multinomial logistic model on the same feature space.

Component probabilities are combined by a linear pool whose weights are selected on rolling-origin folds. Training observations are reweighted by exponential time decay and competition tier, following the literature on dynamic football models. The dashboard exposes the resulting probabilities, score matrices, tactical covariates, and walk-forward diagnostics. Outputs are research estimates, not guarantees of future results.

---

## 1. Research questions

The system is organized around four questions:

1. **Outcome probabilities.** Given two national teams and a match context, what is \(P(\text{win}), P(\text{draw}), P(\text{loss})\)?
2. **Score distribution.** What joint distribution over goals is consistent with those outcomes, including low-score dependence?
3. **Temporal validity.** Do the forecasts remain calibrated when evaluated only on matches that occur after the training window?
4. **Knockout structure.** How should a regulation-time draw be converted into an advancement probability when extra time and penalties are possible?

---

## 2. System architecture

Figure 1 separates four layers. Public match tables are cleaned and joined at prediction time. The representation layer constructs Elo ratings, recent form, attack and defence rates, and tactical covariates. The model layer fits the three probabilistic components and the ensemble. The analysis layer is a local dashboard for fixtures, squad context, and laboratory metrics.

```mermaid
flowchart LR
    subgraph Data["Data layer"]
        R[International results]
        S[Squads and per-90]
        X[xG and match stats]
        F[WC 2026 fixtures]
    end
    subgraph Repr["Representation"]
        E[Elo ratings]
        W[Time-decay × tier weights]
        Phi[Match feature vector]
    end
    subgraph Models["Model layer"]
        DC[Dixon–Coles]
        OL[Ordered logit]
        ML[Multinomial logit]
        ENS[Linear pool]
    end
    subgraph UI["Analysis layer"]
        DASH[Streamlit dashboard]
        LAB[Walk-forward laboratory]
    end
    R --> E
    R --> W
    R --> Phi
    S --> Phi
    X --> Phi
    F --> DASH
    E --> Phi
    W --> DC
    W --> OL
    W --> ML
    Phi --> OL
    Phi --> ML
    DC --> ENS
    OL --> ENS
    ML --> ENS
    ENS --> DASH
    ENS --> LAB
```

---

## 3. Prediction pipeline

A selected fixture is canonicalized, converted into a point-in-time feature vector, scored by each component, and blended. Score markets are read from the Dixon–Coles matrix. Knockout matches add an advancement model.

<p align="center">
  <img src="assets/figures/prediction-pipeline.svg" alt="Match-level prediction pipeline" width="920"/>
</p>

```mermaid
flowchart TD
    A[Fixture: team A, team B, date, venue, stage] --> B[Canonical team names]
    B --> C[Point-in-time features and Elo]
    C --> D[Dixon–Coles score matrix]
    C --> E[Ordered logit 1X2]
    C --> F[Multinomial 1X2]
    D --> G[Linear pool]
    E --> G
    F --> G
    G --> H[Renormalized 1X2 and uncertainty]
    D --> I[Exact scores, over/under 2.5, BTTS]
    H --> J{Knockout?}
    J -- no --> K[Report group-stage forecast]
    J -- yes --> L[Advance probabilities via ET and shootouts]
```

The logical decision rules used after the blend are shown below.

<p align="center">
  <img src="assets/figures/ensemble-logic.svg" alt="Ensemble logic and uncertainty construction" width="920"/>
</p>

---

## 4. Mathematical formulation

### 4.1 Elo ratings

Each team \(i\) carries a rating \(R_i\), initialized at \(1500\). For a match between home team \(A\) and away team \(B\),

$$
R_A^{\text{eff}} = R_A + h \cdot \mathbf{1}_{\{\text{not neutral}\}}, \qquad h = 100,
$$

$$
E_A = \frac{1}{1 + 10^{(R_B - R_A^{\text{eff}})/400}}, \qquad E_B = 1 - E_A.
$$

The realized score is \(S_A \in \{0, 0.5, 1\}\). Ratings update by

$$
R_A' = R_A + K \cdot G(\Delta) \cdot W(\tau) \cdot (S_A - E_A),
$$

with \(K = 32\). The goal-difference multiplier is

$$
G(\Delta) =
\begin{cases}
1, & \Delta \le 1, \\
1.5, & \Delta = 2, \\
(11 + \Delta)/8, & \Delta \ge 3,
\end{cases}
$$

and \(W(\tau)\) is a tournament-importance weight (World Cup \(1.5\), continental finals \(1.25\)–\(1.35\), friendlies \(1.0\)).

When the ensemble is unavailable, a three-way Elo baseline is formed by normalizing \((E_A, \max(0.05, 1 - |E_A - E_B|), E_B)\).

### 4.2 Sample weights

Match \(i\) with age \(\Delta t_i\) days and competition tier \(\tau_i\) receives

$$
\tilde w_i = \max\bigl(w_{\min},\; 2^{-\Delta t_i / h} \cdot m(\tau_i)\bigr),
$$

then the vector is renormalized to mean weight \(1\). The half-life is \(h = 900\) days in the default context and \(h = 540\) days for World Cup forecasting. Tier multipliers used at training time are

| Tier | Examples | \(m(\tau)\) |
|------|----------|-------------|
| Friendly | internationals labelled friendly | 0.45 |
| Minor | Nations League and residual competitions | 0.65 |
| Qualifier | World Cup and continental qualifying | 0.90 |
| Continental | Euro, Copa América, AFCON, Asian Cup, Gold Cup | 1.05 |
| World Cup | FIFA World Cup finals | 1.35 |

This is an operational approximation to the time-decayed likelihood of Dixon and Coles (1997) and the competition-level structure discussed by Baio and Blangiardo (2010).

### 4.3 Dixon–Coles score model

Let \(\mu\) be the weighted mean goals per team. Attack and defence rates are

$$
\alpha_i = \max\Bigl(0.35,\; \frac{\overline{\text{GF}}_i}{\mu}\Bigr), \qquad
\beta_i = \max\Bigl(0.35,\; \frac{\overline{\text{GA}}_i}{\mu}\Bigr).
$$

Expected goals for team \(A\) against team \(B\) are

$$
\lambda_A = \max\bigl(0.2,\; \mu \cdot \alpha_A \cdot \beta_B \cdot \exp(h_{\text{home}} \cdot \mathbf{1}_{\{\text{not neutral}\}})\bigr),
$$

$$
\lambda_B = \max\bigl(0.2,\; \mu \cdot \alpha_B \cdot \beta_A\bigr),
$$

where \(h_{\text{home}} = \mathrm{clip}(\log(\overline{\text{home goals}} / \overline{\text{away goals}}), -0.1, 0.45)\).

Independent Poisson probabilities are corrected on the four low-score cells:

$$
\tau_{\lambda_A,\lambda_B,\rho}(x,y) =
\begin{cases}
1 - \lambda_A \lambda_B \rho, & (x,y) = (0,0), \\
1 + \lambda_B \rho, & (x,y) = (0,1), \\
1 + \lambda_A \rho, & (x,y) = (1,0), \\
1 - \rho, & (x,y) = (1,1), \\
1, & \text{otherwise}.
\end{cases}
$$

The joint score probability on a truncated grid \(\{0,\ldots,G\}^2\) is

$$
P(X=x, Y=y) \propto \tau_{\lambda_A,\lambda_B,\rho}(x,y) \cdot \frac{e^{-\lambda_A}\lambda_A^x}{x!} \cdot \frac{e^{-\lambda_B}\lambda_B^y}{y!},
$$

with \(G = 5\) at prediction time and the matrix renormalized to sum to one. The dependence parameter \(\rho\) is chosen from \(\{-0.15,-0.10,-0.05,0,0.05\}\) by weighted negative log-likelihood. Outcome probabilities are the usual margins:

$$
P(A\text{ win}) = \sum_{x>y} P(X=x,Y=y), \quad
P(\text{draw}) = \sum_{x=y} P(X=x,Y=y), \quad
P(B\text{ win}) = \sum_{x<y} P(X=x,Y=y).
$$

Derived score markets follow immediately:

$$
P(\text{over } 2.5) = \sum_{x+y \ge 3} P(X=x,Y=y), \qquad
P(\text{BTTS}) = \sum_{x \ge 1,\, y \ge 1} P(X=x,Y=y).
$$

### 4.4 Ordered logistic model

Outcomes are encoded as the ordered labels \(Y \in \{0,1,2\}\) for team-A win, draw, and team-B win. After standardizing the feature vector to \(z\), two cumulative logistic models are fit:

$$
P(Y \ge 1 \mid z) = \sigma(\theta_1^\top z), \qquad
P(Y \ge 2 \mid z) = \sigma(\theta_2^\top z),
$$

where \(\sigma(u) = (1+e^{-u})^{-1}\). The second threshold is estimated on the subset \(\{Y \ge 1\}\). Class probabilities are recovered by differencing and renormalizing:

$$
\begin{aligned}
P(Y=0) &= 1 - P(Y \ge 1), \\
P(Y=1) &= P(Y \ge 1) - P(Y \ge 2), \\
P(Y=2) &= P(Y \ge 2).
\end{aligned}
$$

This construction keeps the draw as an explicit intermediate category rather than treating the three outcomes as unordered.

### 4.5 Multinomial logistic model

The discriminative component is a multinomial logistic regression on the training feature set (Elo difference, venue, recent form, goal rates, rest, tournament weight, and international tactical covariates):

$$
P(Y = k \mid z) = \frac{\exp(\beta_k^\top z)}{\sum_{j=0}^{2} \exp(\beta_j^\top z)}, \qquad k \in \{0,1,2\}.
$$

When at least 200 training matches are available and calibration is requested, the fitted classifier is wrapped in isotonic calibration with three folds. Squad per-90 and club tactical proxies are prediction-time overlays; they are excluded from the training matrix so that historical fitting does not leak static roster information.

### 4.6 Ensemble, uncertainty, and advancement

Let \(p^{\text{DC}}, p^{\text{OL}}, p^{\text{ML}} \in \Delta^2\) be the three component forecasts. The ensemble is the linear pool

$$
p = \operatorname{normalize}\bigl(w_{\text{DC}} p^{\text{DC}} + w_{\text{OL}} p^{\text{OL}} + w_{\text{ML}} p^{\text{ML}}\bigr),
$$

with default weights \((0.35, 0.30, 0.35)\). Walk-forward training replaces these defaults by a grid search that minimizes multiclass log-loss on the held-out fold.

An approximate 90% half-width for outcome \(k\) combines component disagreement with binomial variance:

$$
\delta_k = 0.6 \cdot \operatorname{sd}(p^{\text{DC}}_k, p^{\text{OL}}_k, p^{\text{ML}}_k) + 0.4 \cdot 1.645 \sqrt{p_k(1-p_k)}.
$$

For knockout matches with shootout history, team shootout rates are shrunk toward \(1/2\) with a Beta prior of strength \(5\):

$$
\hat\pi_A = \frac{W_A + 5}{N_A + 10}.
$$

The relative penalty share is \(\hat\pi_A / (\hat\pi_A + \hat\pi_B)\). If \(p_D\) is the regulation draw probability and \(s = 0.72\) is the share of draws that reach a shootout, the unnormalized advancement scores are

$$
\begin{aligned}
a_A &= p_A + \tfrac12 s p_D + \tfrac12 s p_D \cdot \frac{\hat\pi_A}{\hat\pi_A+\hat\pi_B}, \\
a_B &= p_B + \tfrac12 s p_D + \tfrac12 s p_D \cdot \frac{\hat\pi_B}{\hat\pi_A+\hat\pi_B}.
\end{aligned}
$$

If shootout history is missing, each side receives half of the draw mass.

### 4.7 Evaluation metrics

For a held-out match with one-hot outcome \(y\) and forecast \(p\), the primary scores are multiclass log-loss and the ranked probability score for ordered labels \(\{0,1,2\}\):

$$
\operatorname{LogLoss}(y,p) = -\sum_{k=0}^{2} y_k \log p_k,
$$

$$
\operatorname{RPS}(y,p) = \frac{1}{2} \sum_{r=0}^{1} \Biggl(\sum_{k=0}^{r} p_k - \sum_{k=0}^{r} y_k\Biggr)^2.
$$

The laboratory reports the project's walk-forward RPS together with log-loss. Accuracy is a secondary diagnostic. Elo and majority-class baselines are computed on the same temporal holdout.

<p align="center">
  <img src="assets/figures/walk-forward.svg" alt="Walk-forward validation windows" width="920"/>
</p>

```mermaid
flowchart LR
    T0[Train on matches before t1] --> V1[Score fold 1]
    V1 --> T1[Expand training window to t2]
    T1 --> V2[Score fold 2]
    V2 --> T2[Expand training window to t3]
    T2 --> V3[Score later folds]
    V3 --> W[Select ensemble weights by log-loss]
```

---

## 5. Data

| File | Source | Role |
|------|--------|------|
| `results.csv` | [martj42/international_results](https://github.com/martj42/international_results) | Historical international matches |
| `goalscorers.csv` | martj42 | Scorer timelines |
| `shootouts.csv` | martj42 | Penalty-shootout history |
| `fixtures.csv` | [openfootball/worldcup.json](https://github.com/openfootball/worldcup.json) | World Cup 2026 schedule |
| `wc_squads.csv`, `wc_per90_stats.csv` | [risingtransfers/world-cup-2026-data](https://github.com/risingtransfers/world-cup-2026-data) | Squads and club per-90 |
| `intl_match_stats.csv` | StatsBomb Open Data and WC 2026 enrichment | xG, shots, shots on target |
| `fifa_rankings_wc2026.csv` | [mominullptr/FIFA-World-Cup-2026-Dataset](https://github.com/mominullptr/FIFA-World-Cup-2026-Dataset) | FIFA rankings |

Runtime artefacts (`elo_ratings.csv`, `models/*.joblib`) are regenerated from these tables. See [`data/README.md`](data/README.md) and [`docs/methodology.md`](docs/methodology.md).

---

## 6. Reproducibility

```bash
git clone https://github.com/ChunyiY/world-cup-match-predictor.git
cd world-cup-match-predictor

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
python scripts/download_data.py --all
streamlit run app.py --server.port 8765
```

Open the local dashboard, choose a fixture, and run the match analysis. The first launch fits Elo ratings and the ensemble; a full retrain with calibration is available from the sidebar after the data tables change. If the World Cup schedule window has already closed, the dashboard keeps the completed fixture list available for retrospective analysis.

```bash
pytest tests/ -q
```

Continuous integration installs the pinned scientific stack and runs the test suite on Python 3.11.

---

## 7. Repository layout

```
world-cup-match-predictor/
├── app.py                      # Streamlit research dashboard
├── assets/figures/             # Architecture, pipeline, and validation diagrams
├── docs/methodology.md         # Extended methods notes
├── src/
│   ├── elo.py                  # Elo ratings and tournament weights
│   ├── dixon_coles.py          # Poisson score model with ρ correction
│   ├── ordered_logit.py        # Cumulative logistic W/D/L model
│   ├── model.py                # Multinomial classifier and calibration
│   ├── ensemble.py             # Linear pool and uncertainty
│   ├── competition_weights.py  # Time decay and competition tiers
│   ├── walk_forward.py         # Rolling-origin evaluation
│   └── match_analyzer.py       # Fixture-level inference
├── data/                       # Source tables
├── models/                     # Cached estimators
├── tests/                      # Unit tests
└── scripts/download_data.py
```

---

## 8. Limitations

- International samples are sparse for some national teams; attack and defence rates are therefore floored and shrunk toward league averages.
- Club per-90 statistics are weak proxies for international intensity and are discounted at prediction time.
- The Dixon–Coles implementation estimates strengths by weighted averages rather than a full joint maximum-likelihood fit of all attack, defence, and home-advantage parameters.
- The ordered logit is a two-threshold approximation, not a fully constrained proportional-odds model.
- Walk-forward metrics describe historical predictive performance. They do not imply future accuracy, and the dashboard is not a wagering or financial product.

---

## 9. Citation

If you use this codebase, cite it as:

```bibtex
@software{world_cup_match_predictor_2026,
  title  = {World Cup Match Predictor},
  author = {Yang, Chunyi},
  year   = {2026},
  note   = {Ensemble Dixon--Coles, ordered logit, and multinomial models for FIFA World Cup 2026 match analysis}
}
```

Machine-readable metadata are in [`CITATION.cff`](CITATION.cff).

---

## License

MIT. Use the forecasts as research estimates and only where applicable law permits.

## References

1. Maher, M. J. (1982). Modelling association football scores. *Statistica Neerlandica*, 36(3), 109–118.
2. Dixon, M. J., and Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. *Journal of the Royal Statistical Society: Series C*, 46(2), 265–280.
3. Rue, H., and Salvesen, Ø. (2000). Prediction and retrospective analysis of soccer matches in a league. *Journal of the Royal Statistical Society: Series D*, 49(3), 399–418.
4. Baio, G., and Blangiardo, M. (2010). Bayesian hierarchical model for the prediction of football results. *Journal of Applied Statistics*, 37(2), 253–264.
5. Groll, A., Schauberger, G., and Tutz, G. (2015). Prediction of major international soccer tournaments based on team-specific regularized Poisson regression. *Journal of Quantitative Analysis in Sports*.
6. Hvattum, L. M., and Arntzen, H. (2010). Using ELO ratings for match result prediction in association football. *International Journal of Forecasting*, 26(3), 460–470.
7. Epstein, E. S. (1969). A scoring system for probability forecasts of ranked categories. *Journal of Applied Meteorology*, 8(6), 985–987.
