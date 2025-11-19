# Interpretable NLP: Applying SHAP to Transformer Model Predictions

This project demonstrates model interpretability in Natural Language Processing (NLP) using *SHAP (Shapley Additive Explanations)* applied to a pretrained *transformer text classification model. The goal is to uncover *why the model makes certain predictions by analyzing token-level contributions for both correct and incorrect high-confidence cases.

---

## 📌 Project Objectives

### ✔ 1. Load a Pretrained Transformer Model  
A pretrained DistilBERT sentiment classification model is loaded along with the provided dataset. Texts are tokenized and prepared for inference.

### ✔ 2. Generate Predictions  
The model performs inference on the dataset.  
We identify:

- *10 highly confident correct predictions*  
- *10 highly confident incorrect predictions*

These 20 instances form the interpretability analysis set.

### ✔ 3. Apply SHAP TextExplainer  
Using shap.Explainer, SHAP values are computed to interpret token-level importance.  
Each token’s positive or negative contribution toward the predicted class is extracted.

### ✔ 4. Analyze & Compare  
A textual interpretation compares:

- Why the model succeeds (correct high-confidence predictions)
- Why the model fails (high-confidence incorrect predictions)
- Reliance on meaningful vs. spurious tokens

We also produce the *Top 5 Most Influential Tokens* across all analyzed samples.

---

## 📂 Repository Structure

│── main.py                   # Full implementation (model loading, prediction, SHAP) │── README.md                 # Project explanation and documentation │── dataset.csv               # Provided dataset (from Cultus) │── token_explanations.csv    # SHAP output for 20 analyzed samples

---

## 🚀 How to Run

1. Install dependencies:

```bash
pip install transformers torch shap pandas numpy

2. Place the provided dataset.csv in the project folder.


3. Run the project:



python main.py

4. Outputs:



token_explanations.csv (token-level SHAP explanations)

Console summary of the top 5 global influential tokens



---

🧠 Model Used

distilbert-base-uncased-finetuned-sst-2-english
Fine-tuned for sentiment classification.



---

📊 Deliverables Included (Requirements Met)

✔ Python implementation

Complete main.py with preprocessing, prediction, SHAP explanations.

✔ Detailed analysis report

Token explanations stored in .csv, plus printed summaries.

✔ Top 5 Influential Tokens Summary

Automatically extracted from SHAP outputs.


---

📌 Notes & Assumptions

Dataset path may be changed depending on Cultus' file structure.

GPU automatically used if available.

SHAP TextExplainer provides interpretable token-wise attributions.



---

✅ Status

All project requirements satisfied and ready for submission.# nlp_prediction
