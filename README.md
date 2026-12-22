 Team GridPulse
Next-Day Peak Demand Recognition in Buildings Using CNN

Team Members
- Dileep Varadha
- Sunil Lalith

Programme: MSc Robotics Engineering  
University: University of Europe for Applied Sciences  
Academic Period:** 2026–2028

Project Overview
Team GridPulse is a machine-learning project that uses historical building energy-demand data to recognize whether the next day's peak demand is likely to occur.

Dataset
Building Data Genome Project 2 (BDG2).

 Methodology
- Data preprocessing and normalization
- Seven-day historical input sequences
- Logistic Regression baseline
- Convolutional Neural Network
- Class-weighted CNN
- Binary peak-demand classification

Model Results

| Model | Accuracy | Peak Recall | Peak F1 |
|---|---:|---:|---:|
| Logistic Regression | 31.97% | 100% | 9.09% |
| Original CNN | 82.31% | 60% | 18.75% |
| Class-Weighted CNN | 93.20% | 100% | 50.00% |

The test set contains only five peak examples, so these results should be interpreted cautiously.

Repository Files
- `app.py` — Streamlit application
- `Team_GridPulse_Weighted_CNN.keras` — Trained model
- `preprocessing_config.json` — Preprocessing configuration
- `requirements.txt` — Python dependencies

Live Application
https://team-gridpulse-ctq34krtwncesdeyntlywe.streamlit.app/

 GitHub Repository
https://github.com/varadadileep261-debug/Team-GridPulse

 Limitations
The project uses numerical time-series data rather than image data. The reported results are preliminary and should not be interpreted as proof of generalization to all buildings.

Reproducibility
Install dependencies using:

```bash
pip install -r requirements.txt
```

Run the application using:

```bash
streamlit run app.py
```

 Authors
Dileep Varadha and Sunil Lalith  
University of Europe for Applied Sciences
