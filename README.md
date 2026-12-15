# 🌸 Iris Flower Classification

A beginner-friendly machine learning project that classifies Iris flowers into three species (**setosa**, **versicolor**, **virginica**) from their measurements, using Python and Scikit-learn.

## Objective

- Use flower measurements as input data
- Train a model to predict the species
- Evaluate accuracy and performance on unseen test data
- Understand basic classification concepts

## Dataset

The classic Iris dataset (built into Scikit-learn): 150 samples, 50 per species.

| Feature | Description |
|---|---|
| sepal length (cm) | Length of the sepal |
| sepal width (cm) | Width of the sepal |
| petal length (cm) | Length of the petal |
| petal width (cm) | Width of the petal |

**Target:** species (setosa, versicolor, virginica)

## Approach

1. Load and inspect the data
2. Exploratory data analysis (pair plot, box plots, correlation heatmap)
3. Train/test split (80/20, stratified)
4. Compare 5 models with 5-fold cross-validation: Logistic Regression, KNN, Decision Tree, Random Forest, SVM
5. Tune the best model (SVM) with `GridSearchCV`
6. Evaluate on the test set: accuracy, precision, recall, F1-score, confusion matrix
7. Check for overfitting
8. Predict new flowers and save the model with `joblib`

## Results

| Metric | Value |
|---|---|
| Cross-validation accuracy (tuned SVM) | ~97.5% |
| Test accuracy | ~93.3% |

- *Setosa* is classified perfectly.
- Mistakes occur only between *versicolor* and *virginica*, whose measurements overlap.
- Petal length and petal width are the most informative features.

Results may vary slightly with a different random seed. With only 30 test samples, one wrong prediction changes accuracy by about 3%.

## Project structure

```
iris-flower-classification/
├── iris_classification.ipynb   # Full notebook with code, outputs and explanations
├── iris_model.pkl              # Saved trained model
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

## How to run

```bash
git clone https://github.com/NikhilKashyap09/iris-flower-classification.git
cd iris-flower-classification
pip install -r requirements.txt
jupyter notebook iris_classification.ipynb
```

Or open the notebook in [Google Colab](https://colab.research.google.com) and run all cells.

## Use the saved model

```python
import joblib, pandas as pd

model = joblib.load("iris_model.pkl")
flower = pd.DataFrame(
    [[6.8, 3.0, 5.9, 2.1]],
    columns=["sepal length (cm)", "sepal width (cm)",
             "petal length (cm)", "petal width (cm)"])
print(["setosa", "versicolor", "virginica"][model.predict(flower)[0]])  # virginica
```

## Tools used

Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Jupyter

## Key concepts learned

- Supervised learning and classification
- Features vs. labels
- Train/test split and cross-validation
- Overfitting vs. underfitting
- Accuracy, precision, recall, F1-score and the confusion matrix
- Hyperparameter tuning

## Author

Your Name · [GitHub](https://github.com/NikhilKashyap09)
