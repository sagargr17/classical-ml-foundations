# Classical Machine Learning Foundations

From-scratch algorithm implementations and end-to-end tabular machine learning pipelines covering optimization, neural networks, classification, and regression in Python.

> **Note:** This repository documents core ML mechanics and experimental baselines built during self-study .

## Repository Structure

- **`fundamentals/`** — Core algorithmic implementations built from scratch:
  - `neural_network.py` — Feedforward neural network forward/backward propagation.
  - `stochastic_gradient_descent.py` — Iterative parameter optimization using SGD.
  - `svm.py` — Support Vector Machine margin optimization and classification.
- **`projects/`** — Applied tabular classification and regression workflows:
  - `customer_churn/` — Binary churn prediction (`model.py`) and overfitting/generalization analysis (`generalization.py`).
  - `customer_type_classification/` — Multi-class customer segmentation (`model.py`).
  - `house_price_predictor/` — Continuous target regression pipeline (`train_and_eval.py`).
  - `stock_price_predictor/` — Historical price modeling and evaluation (`train_and_eval.py`).
- **`data/`** — Sample datasets and dataset schema/source notes (`data/README.md`).

## Key Concepts & Takeaways

- **Optimization & Gradients:** Implementing SGD and backpropagation manually highlights how learning rates, feature scaling, and initialization affect convergence.
- **Generalization vs. Overfitting:** Comparing training and validation performance across model complexities reinforces proper data splitting and regularization.
- **Tabular & Time-Series Caveats:** Standard random splits work well for independent tabular records (churn, housing), whereas sequential financial data requires chronological splits to prevent data leakage.

## Setup & Usage

## citesion 

- Machine Learning For Absolute Beginners Oliver Theobald
- https://www.deeplearningbook.org/ 
- The Matrix Cookbook Kaare Brandt Petersen Michael Syskind Pedersen

