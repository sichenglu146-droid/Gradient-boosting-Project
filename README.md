# Home Credit Repayment Risk Modelling

## Description

This project compares logistic regression and LightGBM on 307,511 labelled loan applications to assess how well they rank applicants by subsequent repayment difficulty. It also simulates a review queue to show what a change in model performance means when only 10% of applications can be reviewed.

## Requirements

- Python 3.15. The recorded run used pandas 3.1.2, scikit-learn 1.10.0, LightGBM 4.7.0 and Matplotlib 3.11.2.
- On macOS, the LightGBM wheel requires the OpenMP runtime (`libomp`).
- `ipykernel` is needed only for the optional notebook.

## Installation

1. On macOS, install [Homebrew](https://brew.sh/) if it is missing and follow the installer’s **Next steps** to make `brew` available in your terminal. Then install the OpenMP runtime if needed.

   ```sh
   brew install libomp
   ```

2. From the project root, create an environment and install dependencies.

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

3. Download the [Home Credit Default Risk data](https://www.kaggle.com/competitions/home-credit-default-risk/data) and save the archive as `data/home-credit-default-risk.zip`. The scripts read `application_train.csv` directly from the archive.

## Usage

```sh
python audit.py data/home-credit-default-risk.zip
python train.py data/home-credit-default-risk.zip
```

The audit records data quality and class balance. The training script uses stratified three-fold cross-validation for model selection within the training set, then compares both models on the same 20% holdout.

| Holdout metric | Logistic regression | LightGBM |
| --- | ---: | ---: |
| ROC-AUC | 0.7490 | 0.7603 |
| Average precision | 0.2307 | 0.2520 |
| Repayment difficulty cases found in 6,150 simulated reviews | 1,633 | 1,727 |

The scripts write the audit, model scores, ROC and precision–recall curves, review results and LightGBM feature gains to `outputs/`.

## Project structure

- `audit.py` — checks the labelled application table.
- `train.py` — fits and evaluates both models and simulates a fixed review budget.
- `notebooks/01_project_workflow.ipynb` — walks through the experiment and displays results.
- `requirements.txt` — lists the Python dependencies.
- `data/` — holds the source archive.
- `outputs/` — contains tables and figures.

## Known issues

The experiment uses a random holdout from one dataset. Performance on later applicants or at another lender remains unverified. The review exercise uses an assumed capacity and historical labels. The dataset dictionary also does not establish when its external scores became available, which would need checking before operational use.

## Credits

Sicheng Lu. OpenAI Codex assisted with implementation and documentation. Data and field definitions come from the [Home Credit Default Risk competition](https://www.kaggle.com/competitions/home-credit-default-risk).
