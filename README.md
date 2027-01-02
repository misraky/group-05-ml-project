# Crop Leaf Disease Detector (Maize / Corn)

**Injibara University — Department of Software Engineering**  
**Course:** Machine Learning (Group Project Assignment — Approved Topic No. 5)  
**Instructor:** Wanos Guade Wolle  

An end-to-end machine learning and web application system that classifies **Maize (Corn) leaf health and foliar diseases** into four categories using a curated subset of the public **PlantVillage** dataset, comparing classical machine learning baselines against deep learning convolutional architectures and serving the winning **MobileNetV2** model through a live local Flask web interface.

---

## 1. Project Overview & Dataset Citation

Crop diseases such as Gray Leaf Spot, Common Rust, and Northern Leaf Blight cause severe yield losses in maize production when not diagnosed early. Following the assignment's scope for Topic No. 5, we focus on a compact, high-impact **4-class Maize (Corn) subset** of PlantVillage (`3,852` RGB images at `256x256` resolution, zero corrupted files):

| Class Label | PlantVillage Folder | Images | Share |
| :--- | :--- | :---: | :---: |
| **Gray Leaf Spot** | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 513 | 13.32% |
| **Common Rust** | `Corn_(maize)___Common_rust_` | 1,192 | 30.94% |
| **Northern Leaf Blight** | `Corn_(maize)___Northern_Leaf_Blight` | 985 | 25.57% |
| **Healthy** | `Corn_(maize)___healthy` | 1,162 | 30.17% |
| **Total** | | **3,852** | **100.00%** |

### Dataset Citation
> Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv preprint arXiv:1511.08060.  
> Official Repository: https://github.com/spMohanty/PlantVillage-Dataset

---

## 2. Google Colab Notebook & Experimental Results

- **Notebook File:** [`notebooks/experiment.ipynb`](notebooks/experiment.ipynb)
- **Open in Google Colab:** Upload `notebooks/experiment.ipynb` to Google Drive and open with Google Colab, or link directly once pushed to GitHub using:  
  `https://colab.research.google.com/github/<YOUR_GITHUB_ORG_OR_USER>/group-05-ml-project/blob/main/notebooks/experiment.ipynb`

All four models were trained strictly on the **Training split (`n = 2,618`)**, tuned/early-stopped on the **Validation split (`n = 463`)**, and evaluated on the **exact same untouched Held-Out Test split (`n = 771`, stratified 20%)** with zero data leakage:

| Rank | Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | F1-Score (Weighted) | Inference (ms/img) | Size (MB) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **MobileNetV2 (Transfer Learning)** *(Selected)* | **96.89%** | **95.63%** | **95.82%** | **95.72%** | **96.89%** | 25.25 ms | 9.34 MB |
| 2 | SVM — RBF Kernel (`C=10.0`) | 96.50% | 95.59% | 94.63% | 95.06% | 96.45% | 0.67 ms | 6.66 MB |
| 3 | Logistic Regression (`C=1.0`) | 95.20% | 93.39% | 93.67% | 93.53% | 95.23% | 0.01 ms | 0.05 MB |
| 4 | Compact Custom CNN (Scratch) | 94.81% | 92.60% | 93.37% | 92.93% | 94.87% | 2.02 ms | 0.42 MB |

---

## 3. Repository Structure

```text
group-05-ml-project/
|-- README.md                     # Project overview, citation, Colab link & run steps
|-- report.pdf                    # 8-page formal project report
|-- requirements.txt              # Python dependencies
|-- notebooks/
|   |-- experiment.ipynb          # Reproducible EDA, ML & DL training, evaluation & export
|-- model/
|   |-- best_model.pth            # Winning trained MobileNetV2 weights (9.34 MB)
|   |-- model_metadata.json       # Metrics, class names & agronomic descriptions
|   |-- custom_cnn.pth            # Compact Custom CNN checkpoint
|   |-- mobilenet_v2.pth          # MobileNetV2 checkpoint
|   |-- classical_svm.joblib      # Tuned RBF SVM pipeline (StandardScaler + SVC)
|   |-- classical_logreg.joblib   # Tuned Logistic Regression pipeline
|-- app/
|   |-- app.py                    # Flask backend loading model/best_model.pth
|   |-- templates/index.html      # Interactive leaf upload & diagnostic UI
|   |-- static/style.css          # Responsive styling
|   |-- sample_leaves/            # 4 unseen test-set leaf images for quick demo
|-- reports_assets/               # Generated EDA, training curve & confusion matrix plots
```

---

## 4. Local Setup & Running the Web Application

### Prerequisites
- Python 3.10+ (tested on Python 3.15)
- `pip`

### Step-by-Step Local Launch (Windows / macOS / Linux)
1. **Clone or open the repository directory:**
   ```bash
   cd group-05-ml-project
   ```
2. **(Recommended) Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Launch the Flask web application:**
   ```bash
   python app/app.py
   ```
5. **Open in your browser:**  
   Visit [http://127.0.0.1:5000](http://127.0.0.1:5000). You can drag-and-drop any maize leaf image (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`) or click one of the 4 unseen test-set sample leaves to see live model inference, confidence scores, per-class probability bars, agronomic guidance, and the experimental model comparison table.

### Re-running Experiments (Optional)
The trained model (`model/best_model.pth`) and metadata (`model/model_metadata.json`) are already included in `model/`. If you want to re-run the entire training pipeline from scratch, open `notebooks/experiment.ipynb` in Jupyter or Google Colab and run all cells — it automatically fetches the 4-class PlantVillage Maize subset from GitHub via `git sparse-checkout`, trains all 4 models, generates plots, and exports `model/best_model.pth`.

## 5. Dataset Integrity & Leak-Free Split Summary
- Verified 3,852 RGB images (256×256, zero corrupted files) across 4 Maize classes.
- Stratified 3-way split (`random_state=42`):
  - Training (68%): 2,618 images
  - Validation (12%): 463 images
  - Held-Out Test (20%): 771 images
