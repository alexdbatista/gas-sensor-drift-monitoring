> **Archived.** A copy of this project is kept in [data-science-portfolio/archive/gas-sensor-drift-monitoring](https://github.com/alexdbatista/data-science-portfolio/tree/main/archive/gas-sensor-drift-monitoring). Current work: [data-science-portfolio](https://github.com/alexdbatista/data-science-portfolio).

# Gas Sensor Drift Monitoring — Concept Drift Detection & Adaptive ML

**Demonstrating the real-world challenge of sensor calibration decay and adaptive retraining strategies**

**Tech:** Python, scikit-learn, matplotlib/seaborn  
**Notebooks:** 3-part analysis pipeline  
**Author:** Alex Domingues Batista (Analytical Chemistry background → Data Science)

---

## Key Results (TL;DR)
- **Concept drift confirmed:** 94+ features show statistically significant drift (p < 0.001, KS test)
- **Model degradation quantified:** Static model accuracy drops from **96% → 75%** over 36 months
- **Solution validated:** Windowed retraining strategy maintains **95% accuracy** (vs 75% static)
- **Business impact:** Adaptive retraining saves **$5.3M over 36 months** (11,600% ROI)
- **Real-world insight:** Demonstrates why production ML models require continuous monitoring
- **Domain transfer:** Analytical instrument calibration principles applied to ML model maintenance

---

## Problem Statement

In analytical chemistry, instrument calibration drifts over time due to:
- Sensor aging and contamination
- Environmental changes (temperature, humidity)
- Chemical matrix effects

**The same problem exists in ML:** A model trained on Month 1 sensor data will degrade when predicting on Month 36 data because the sensors themselves have drifted. This is called **concept drift**.

**Business Impact:**
- **False positives/negatives** accumulate as accuracy degrades
- **Critical systems** (environmental monitoring, safety) fail silently
- **Reactive fixes** are expensive vs. proactive recalibration

This project demonstrates:
1. How to **detect** concept drift using real gas sensor data
2. How to **quantify** model performance decay over time
3. How to **solve** it with adaptive retraining strategies

---

## Dataset

**Gas Sensor Array Drift Dataset** from UCI Machine Learning Repository

- **Source:** [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/gas+sensor+array+drift+dataset)
- **Sensors:** 16 MOX (metal oxide) gas sensors
- **Time span:** 36 months (10 batches)
- **Target:** 6 gas classes (Ethanol, Ethylene, Ammonia, Acetaldehyde, Acetone, Toluene)
- **Challenge:** Sensor response characteristics drift over time due to aging

**Data Structure:**
- 10 batch files (`batch1.dat` to `batch10.dat`)
- Each batch = 1 measurement campaign ~3-4 months apart
- LibSVM format: `class_label feature_1:value feature_2:value ...`

---

## Analysis Pipeline

### 📊 Notebook 1: Visualizing the Drift
**File:** `01_visualizing_the_drift.ipynb`

**Goal:** Detect and quantify sensor calibration drift using statistical methods

**Analysis Performed:**
- **Class Distribution Analysis:** Sample size and balance across 10 time points
- **Statistical Drift Detection:** Kolmogorov-Smirnov tests on 128 features (Batch 1 vs 10)
- **PCA Evolution:** Centroid trajectory showing gradual drift over 36 months
- **Feature-Level Analysis:** Coefficient of variation to identify most volatile sensors
- **Comprehensive Heatmaps:** Feature mean evolution across time

**Key Findings:**
- **94+ features** show statistically significant drift (p < 0.001)
- **Median KS statistic ~0.3-0.4:** Massive distributional shift
- **PCA drift trajectory:** Gradual, monotonic ~3 units per batch
- **Heterogeneous patterns:** Different sensors age differently

**Why this matters:** Statistical validation proves drift is real, not random noise. Essential for business case justification.

---

### 📉 Notebook 2: Model Decay Analysis
**File:** `02_model_decay_analysis.ipynb`

**Goal:** Quantify performance degradation and business impact of ignoring drift

**Experiment:**
1. Train Random Forest classifier on **Batch 1** (Month 1)
2. Test on **all 10 batches** without retraining
3. Track overall and per-class metrics

**Analysis Performed:**
- **Accuracy degradation tracking** over 36 months
- **Per-class F1 score analysis** (6 gas types)
- **Confusion matrix evolution** (Batch 1, 5, 10)
- **Cost-benefit analysis:** Operational impact quantification

**Key Results:**
- **Batch 1 accuracy:** 96% (excellent baseline)
- **Batch 10 accuracy:** 75% (21% performance loss)
- **Heterogeneous degradation:** Some gases drop below 80% threshold
- **Estimated 36-month cost:** $8.5M in operational errors (false alarms + missed detections)

**Insight:** Mirrors analytical instrument behavior—calibration slowly drifts, not breaks. Cost impact justifies intervention.

---

### ✅ Notebook 3: Adaptive Calibration Solution
**File:** `03_adaptive_calibration.ipynb`

**Goal:** Evaluate retraining strategies and demonstrate ROI

**Experiments:**
- **Strategy 1:** Static (Batch 1 only) — baseline
- **Strategy 2:** Previous Batch — retrain on immediate prior
- **Strategy 3:** Windowed (last 3 batches) — rolling window ⭐ WINNER
- **Strategy 4:** Cumulative (all historical) — use all past data

**Key Results:**
- **Static Model:** Mean accuracy 82%, degrades to 75%
- **Windowed Model:** Mean accuracy **95%**, maintains 93%+ throughout
- **Performance recovery:** +13 percentage points sustained
- **ROI Analysis:** Windowed retraining saves $5.3M over 36 months
  - Operational cost reduction: $8.5M → $3.2M
  - Retraining investment: $45K
  - ROI: **11,600%**

**Production Recommendations:**
- ✅ Use windowed retraining (3-5 batches) for optimal balance
- ✅ Implement drift monitoring dashboard (KS statistics)
- ✅ Set retraining triggers: Every 3-4 months OR drift threshold exceeded
- ✅ Quality gates: Min 90% accuracy, max 5% false negative rate

**What Didn't Work (Dead Ends):**
- ❌ Single previous batch: Too volatile
- ❌ Cumulative all data: Overfits to old calibration
- ❌ Fixed schedule without monitoring: Over-retrains in stable periods

**Real-world parallel:** This is exactly how analytical labs operate—they recalibrate instruments weekly/monthly using fresh standards.

---

## Why This Project Matters (Career Bridge)

### From Analytical Chemistry → Data Science

**Common thread:** Both fields deal with **instrument reliability over time**

| Analytical Lab | Production ML |
|---|---|
| HPLC baseline drift | Model accuracy decay |
| Calibration curves shift | Feature distributions change |
| Recalibrate with standards | Retrain with new data |
| QC samples monitor quality | Drift detection monitors performance |
| Preventive maintenance | Adaptive model updates |

**Key transferable skill:** I don't just build models—I think about their **lifecycle management**, not just initial deployment.

---

## Technical Details

### Model Choice
- **Random Forest Classifier** (50 trees, max_depth=10)
- Chosen for robustness to feature scaling and interpretability
- Fast training suitable for frequent retraining

### Validation Strategy
- Time-series aware evaluation (no random shuffle)
- Train on historical data, predict on future data
- Simulates real deployment scenario

### Metrics
- **Accuracy** (balanced dataset, all classes equally important)
- Could extend to precision/recall if class imbalance exists

---

## Project Structure

```
gas-sensor-drift-monitoring/
│
├── 01_visualizing_the_drift.ipynb      # Statistical tests + PCA visualization
├── 02_model_decay_analysis.ipynb       # Quantify model degradation + cost analysis
├── 03_adaptive_calibration.ipynb       # Compare 4 retraining strategies + ROI
├── Dataset/
│   ├── batch1.dat                       # Month 1 data
│   ├── batch2.dat                       # Month 6 data
│   └── ...
│   └── batch10.dat                      # Month 36 data
├── README.md                            # This file
├── requirements.txt                     # Python dependencies
├── ENHANCEMENT_PLAN.md                  # Future work roadmap
└── .gitignore                           # Exclude large data files
```

---

## Reproducibility (How to Run)

### 1. Download Dataset
```bash
# Download from UCI ML Repository
wget https://archive.ics.uci.edu/ml/machine-learning-databases/00270/Dataset.zip
unzip Dataset.zip
```

### 2. Setup Environment
```bash
git clone https://github.com/alexdbatista/gas-sensor-drift-monitoring.git
cd gas-sensor-drift-monitoring
pip install -r requirements.txt
```

### 3. Run Notebooks
```bash
jupyter notebook
# Open and run in order: 01 → 02 → 03
```

---

## Tech Stack

- **Core:** Python 3.10+
- **ML:** scikit-learn (RandomForest, PCA, StandardScaler)
- **Data:** pandas, numpy
- **Viz:** matplotlib, seaborn
- **Format:** Jupyter notebooks

---

## Future Extensions

1. **Drift detection algorithms**
   - Implement statistical tests (KS test, chi-square)
   - Add ADWIN (Adaptive Windowing) for automatic drift detection

2. **Optimal retraining frequency**
   - Analyze cost-benefit of monthly vs quarterly recalibration
   - Balance compute cost vs accuracy gain

3. **Ensemble approaches**
   - Combine multiple models trained at different time points
   - Weight predictions based on data recency

4. **Online learning**
   - Implement incremental learning (update model without full retrain)
   - Test streaming ML algorithms (Hoeffding Trees, etc.)

---

## Contact

**Alex Domingues Batista**  
📧 alexdbatista@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/alexdbatista)  
💻 [GitHub](https://github.com/alexdbatista)

---

## Dataset Citation

```
Vergara, A., Vembu, S., Ayhan, T., Ryan, M., Homer, M., & Huerta, R. (2012).
Chemical gas sensor drift compensation using classifier ensembles.
Sensors and Actuators B: Chemical, 166, 320-329.
```

**UCI ML Repository:**  
https://archive.ics.uci.edu/ml/datasets/gas+sensor+array+drift+dataset
