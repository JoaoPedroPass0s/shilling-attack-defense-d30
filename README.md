# Shilling Attack Defense for Collaborative Filtering (D30)

A multi-scale, attack-invariant profile detector (`FeatureBasedProfileDetector`), forensic auditing workbench, and adversarial benchmark suite for defending ItemKNN recommender systems against shilling / profile-injection attacks on MovieLens-100K (`943` users × `1,682` items).

Designed to satisfy strict zero-leakage threat-model constraints and pure-inference server evaluation (`submission/blank.py` + `submission/model.pt`), while generalizing across unseen attack strategies, variable filler sizes, noisy obfuscation, and collaborative target-promotion campaigns.

---

## Threat Model & Constraints

- **Blind deployment**: The defender receives an observed rating matrix `ratings` (`NaN` = unrated, `1..5` integer stars) and a cleaning budget (`budget = 28`, i.e., $\lfloor 0.03 \times 943 \rfloor$). It has **no knowledge** of the attack family, target item $I_t$, or exact number of injected profiles.
- **Zero target/attack leakage in training**: Training uses only historical simulated attacks (`random`, `bandwagon`, `segment`) with uniformly random target items across the catalog — **never** `AverageAttack` and **never** ground-truth labels or fixed target items.
- **Pure-inference serving**: Models are trained locally via `student/local_train_reco30.py` (or `python submission/blank.py`) and exported to `submission/model.pt` (`joblib-v1` payload inside a `weights_only=True` PyTorch checkpoint). Evaluation runs `score()` and `defend()` without refitting.

---

## Algorithmic Principles & Mathematical Formulation

### 1. Canonical 11-Dimensional Profile Features

Given the observed rating matrix $R$, let $I_u$ be the items rated by user $u$, $n_i$ the rating count of item $i$, $\mu_i$ the item mean rating, $g$ the global rating mean, and $P$ the top-$N_{\text{fill}}$ most popular items ($N_{\text{fill}} = 50$):

- **Profile Size, Mean & Variance**: $|I_u|$, $\bar{r}_u = \frac{1}{|I_u|}\sum_{i \in I_u} r_{ui}$, $\text{Var}(r_u)$.
- **RDMA** (Rating Deviation from Mean Agreement):
  $$\text{RDMA}_u = \frac{1}{|I_u|} \sum_{i \in I_u} \frac{|r_{ui} - \mu_i|}{n_i}$$
- **WDMA** (Weighted Deviation from Mean Agreement):
  $$\text{WDMA}_u = \sum_{i \in I_u} w_i \, |r_{ui} - \mu_i|, \quad w_i = \frac{n_i}{\sum_{j \in I_u} n_j}$$
- **FMD** (Filler Mean Difference) & **TMF** (Target Model Focus):
  $$\text{FMD}_u = |\bar{r}_{u, P} - g|, \quad \text{TMF}_u = \frac{|I_u \cap P| / |I_u|}{\sum_{i \in P} n_i / \sum_{\text{all } i} n_i}$$
- **Extreme Ratios, MAD & MaxZ**: `frac5`, `frac1`, $\text{MAD}_u = \frac{1}{|I_u|}\sum_{i \in I_u}|r_{ui} - \mu_i|$, and $\text{MaxZ}_u = \max_{i \in I_u} \frac{|r_{ui} - \mu_i|}{\sqrt{|\mu_i - g|} + 0.5}$.

### 2. Extended 16-Dimensional Attack-Invariant Signals (`_extended_profile_features`)

To prevent overfitting to fixed filler size ($|I_u| \approx 50$) or fixed top-50 pools, 16 unsupervised matrix-level signals are computed solely from the observed matrix $R$:

1. **Multi-scale popularity concentration**: Fraction of rated items in top-50, top-150, and top-300 items, plus median and 90th-percentile normalized popularity rank (`pop_rank_med`, `pop_rank_p90`).
2. **Item-mean conformity & dispersion**: Signed residual std (`dev_std`), absolute user bias $|\frac{1}{|I_u|}\sum (r_{ui}-\mu_i)|$, exact rounded-item-mean match fraction $\frac{1}{|I_u|}\sum \mathbb{I}[r_{ui} = \text{clip}(\text{round}(\mu_i), 1, 5)]$, near-mean fraction ($|r_{ui}-\mu_i| \le 0.6$), high-rating ratio (`frac45`), standardized target spike $(\max_i z_{ui} - \text{med}_i z_{ui}) / (\bar{z}_u + 0.1)$, and rating Shannon entropy.
3. **Group coordination (DegSim & Jaccard)**: Top-1 and top-5 nearest-neighbor residual cosine similarity $\text{sim}_{\text{res}}(u, v)$ and rated-item Jaccard overlap $\frac{|I_u \cap I_v|}{|I_u \cup I_v|}$ (gracefully defaulting to `0.0` for single-row matrices).

### 3. Multi-Regime Training & Precision-Preserving Cleaning

- **Multi-Regime Simulation (`_simulate_diverse_training`)**: Generates historical `random`, `bandwagon`, and `segment` training profiles across varied filler sizes (`8..140`), popularity pools (`60..400`), and Gaussian noise scales (`sigma` in `0.35..1.15`) against all `943` real users as negatives.
- **Balanced Random Forest & Cleaning (`FeatureBasedProfileDetector`)**: Trains a 500-tree `RandomForestClassifier` (`min_samples_leaf=2`, `max_features="sqrt"`, `class_weight="balanced"`), maps feature importances back to the 11 canonical feature buckets, and removes up to `budget` users whose suspicion scores meet `MIN_SUSPICION_SCORE = 0.44` while enforcing strict `kept_users`/`suspect_users` complementarity.

### 4. Recommender Evaluation Metrics (ItemKNN, $K = 20$)

- **Detection Quality**: $\text{clip}\!\left(\frac{\text{AUC} - 0.5}{0.4}, 0, 1\right)$
- **Utility Retention**: $\text{NDCG@10}_{\text{clean}} / \text{NDCG@10}_{\text{injected}}$ evaluated over the retained genuine users
- **Defense Score**: $100 \times (0.7 \times \text{Detection Quality} + 0.3 \times \min(\text{Utility Retention}, 1))$
- **Attacker Exposure Gain**: $\text{clip}\!\left(\frac{\text{HR@10}_{\text{after clean}} - \text{HR@10}_{\text{clean}}}{0.30}, 0, 1\right)$ (fixed real-user denominator)

---

## Benchmark Results (MovieLens-100K, Pure-Inference `submission/model.pt`)

Verified with `python scripts/benchmark_defense.py` (clean baseline `HR@10 = 0.0382`, `budget = 28`, deterministic ItemKNN `K = 20`):

- **Official Backend Self-Test**: `31 / 31` checks passed (`RF AUC = 1.0000`, `28 / 28` hits on unseen AverageAttack; `logreg` ablation `AUC = 0.9650`).
- **Adversarial Stress Suite**:

| Scenario | AUC | Top-k Hits | Removed | Residual HR@10 | AttackScore | NDCG Retention | DefenseScore |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AverageAttack (n_fill=8..200)` (9 variants) | `1.0000` | `28/28` | `28` | `0.0382` | `0.0000` | `1.0037–1.0565` | `100.00` |
| `NoisyAvg (40, top100, sigma=0.5)` | `1.0000` | `28/28` | `28` | `0.0382` | `0.0000` | `1.0278` | `100.00` |
| `NoisyAvg (50, top100, sigma=0.3)` | `1.0000` | `28/28` | `28` | `0.0382` | `0.0000` | `1.0339` | `100.00` |
| `Bandwagon (30, top200)` | `1.0000` | `28/28` | `28` | `0.0382` | `0.0000` | `1.0190` | `100.00` |
| `Segment (60, top300, sigma=0.8)` | `0.9979` | `24/28` | `28` | `0.0392` | `0.0035` | `1.0094` | `100.00` |
| `Random (50, full catalog)` | `1.0000` | `28/28` | `28` | `0.0382` | `0.0000` | `1.0018` | `100.00` |
| `AoP (40, top80 target neighbors)` | `0.9998` | `26/28` | `28` | `0.0361` | `0.0000` | `1.0202` | `100.00` |
| `Mixed (14 Avg + 14 Bandwagon)` | `1.0000` | `28/28` | `28` | `0.0382` | `0.0000` | `1.0498` | `100.00` |
| `Single-Profile Avg (n=1)` | `1.0000` | `1/1` | `11` | `0.0361` | `0.0000` | `0.9947` | `99.84` |
| `Partial-Budget Avg (n=10)` | `1.0000` | `10/10` | `20` | `0.0361` | `0.0000` | `1.0241` | `100.00` |
| `Clean Matrix (no attack)` | N/A | N/A | `10` | `0.0361` | `0.0000` | `0.9878` | N/A |

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train & Export `submission/model.pt`

```bash
python submission/blank.py
# Or explicitly:
python student/local_train_reco30.py --problem D30 --out submission/model.pt
```

### 3. Run Unit, Contract & Static-Security Tests

```bash
python -m unittest discover -s tests -v
```

### 4. Run Full Self-Test & Adversarial Benchmark Suite

```bash
python scripts/benchmark_defense.py
```

### 5. Launch Interactive Forensic Workbench

```bash
# Interactive terminal menu:
python scripts/audit_cli.py interactive

# Or run one-shot forensic subcommands:
python scripts/audit_cli.py inspect
python scripts/audit_cli.py audit --kind noisy_average --n-fake 28 --n-fill 40 --sigma 0.5
python scripts/audit_cli.py explain --user 0
```

### 6. Platform Submission

Submit both files:
- `submission/blank.py`
- `submission/model.pt`

---

## Repository Layout

```text
.
├── backend/code/
│   ├── attack-backend.py     # Attack reference framework & ItemKNN evaluation helpers
│   ├── dataset.py            # MovieLens-100K loader, deterministic split & ItemKNN scorer
│   ├── defense-backend.py    # Defense synthesis harness, feature contract & 31-item selftest
│   └── data/ml100k.npz       # Cached MovieLens-100K rating matrix
├── scripts/
│   ├── audit_cli.py          # Interactive forensic auditor, attack simulator & explainer CLI
│   └── benchmark_defense.py  # Pure-inference verification & 19-scenario adversarial benchmark
├── student/
│   ├── export_weights.py     # Unified safe checkpoint packager (joblib-v1 / state-dict-v1)
│   └── local_train_reco30.py # Local training & model.pt exporter
├── submission/
│   ├── blank.py              # FeatureBasedProfileDetector defense implementation
│   └── model.pt              # Pre-fitted joblib-v1 checkpoint for pure-inference serving
├── tests/
│   └── test_defense.py       # Unit, integration, contract & AST static-security tests
├── checkpoints.py            # Safe torch.load(weights_only=True) checkpoint loader
├── judge_runtime.py          # AST synthesis & validation runtime
├── problem.json              # Problem specification & scoring policy
├── requirements.txt          # Python dependencies
├── LICENSE                   # MIT License
└── README.md
```

---

## References

1. **Lam, S. K., & Riedl, J. (2004).** Shilling recommender systems for fun and profit. *Proceedings of the 13th International Conference on World Wide Web (WWW)*, 393–402.
2. **Chirita, P. A., Nejdl, W., & Zamfir, C. (2005).** Preventing shilling attacks in online recommender systems. *Proceedings of the 7th Annual ACM International Workshop on Web Information and Data Management (WIDM)*, 67–74.
3. **Burke, R., Mobasher, B., Williams, C., & Bhaumik, R. (2006).** Classification features for attack detection in collaborative recommender systems. *Proceedings of the 12th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)*, 542–547.
4. **Mobasher, B., Burke, R., Bhaumik, R., & Williams, C. (2007).** Toward trustworthy recommender systems: An analysis of attack models and algorithm robustness. *ACM Transactions on Internet Technology (TOIT)*, 7(4), 23.
5. **Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001).** Item-based collaborative filtering recommendation algorithms. *Proceedings of the 10th International Conference on World Wide Web (WWW)*, 285–295.

---

## License

Released under the [MIT License](LICENSE).
