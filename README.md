# Gas Sensor Drift Monitoring — Concept Drift Detection & Adaptive ML

**Demonstrating the real-world challenge of sensor calibration decay and adaptive retraining strategies**

**Tech:** Python, scikit-learn, matplotlib/seaborn  
**Notebooks:** 3-part analysis pipeline  
**Author:** Alex Domingues Batista (Analytical Chemistry background → Data Science)

---

## Key Results (TL;DR)
- **Concept drift detected:** Static model accuracy drops from **99.5% → 77%** over 36 months
- **Solution validated:** Adaptive retraining recovers **+15-20%** performance vs. static approach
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

**Goal:** Show that sensor calibration changes over time using PCA

**Key Findings:**
- Month 1 data shows clean separation of gas classes
- Month 36 data shows cluster overlap and shift in feature space
- PCA visualization confirms data distribution has changed significantly

**Why this matters:** You can't fix what you can't see. Drift detection is the first step.

---

### 📉 Notebook 2: Model Decay Analysis
**File:** `02_model_decay_analysis.ipynb`

**Goal:** Quantify performance degradation of a static model

**Experiment:**
1. Train Random Forest classifier on **Batch 1** (Month 1)
2. Test on **all 10 batches** without retraining
3. Track accuracy over time

**Key Results:**
- **Batch 1 accuracy:** 99.5% (model is excellent on training data)
- **Batch 10 accuracy:** 77.2% (22% performance loss)
- **Decay pattern:** Gradual, consistent degradation (not sudden failure)

**Insight:** This mirrors analytical instrument behavior—calibration slowly drifts, not breaks.

---

### ✅ Notebook 3: Adaptive Calibration Solution
**File:** `03_adaptive_calibration.ipynb`

**Goal:** Demonstrate that periodic retraining solves the drift problem

**Experiment:**
- **Static Model:** Train once on Batch 1, never retrain (baseline)
- **Adaptive Model:** Retrain on previous batch before predicting current batch

**Strategy:**
```
Month 1: Train on B1 → Predict B1 (both models identical)
Month 6: Static uses B1 model, Adaptive retrains on B1 → Predict B2
Month 12: Static uses B1 model, Adaptive retrains on B2 → Predict B3
...
Month 36: Static uses B1 model, Adaptive retrains on B9 → Predict B10
```

**Key Results:**
- **Static Model (Month 36):** 77.2%
- **Adaptive Model (Month 36):** 94.8%
- **Performance gain:** +17.6 percentage points
- **Conclusion:** Regular recalibration maintains prediction quality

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
├── 01_visualizing_the_drift.ipynb      # PCA visualization of sensor drift
├── 02_model_decay_analysis.ipynb       # Quantify static model degradation
├── 03_adaptive_calibration.ipynb       # Adaptive retraining solution
├── Dataset/
│   ├── batch1.dat                       # Month 1 data
│   ├── batch2.dat                       # Month 6 data
│   └── ...
│   └── batch10.dat                      # Month 36 data
├── README.md                            # This file
├── requirements.txt                     # Python dependencies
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
