# Fashion Without a Designer

Machine Learning II · RK2 · Variant 7  
Author: Yeldos Taipaqov

This project discovers visual clothing groups in Fashion-MNIST, generates new
garment images, audits representation bias, and deploys a clothing classifier
through FastAPI.

## Research question

Can generative models create useful clothing variations from learned visual
representations, and how reliably can they represent different garment categories
and visual styles?

The project investigates the thesis that a generator's creativity is interpolation
within its training distribution.

## Dataset

[ Fashion-MNIST ](https://github.com/zalandoresearch/fashion-mnist) contains
60,000 training and 10,000 test grayscale images, each 28 × 28 pixels, across
10 clothing categories. The experiments use 1,500 images for clustering and
12,000 for model training. The official test split is retained for evaluation.

## Project structure

| File or directory | Purpose |
|---|---|
| `main.ipynb` | Stage 1: clustering; Stage 2: VAE and conditional GAN |
| `stage3_fairness.ipynb` | Stage 3: representation, fairness, mitigation, model export |
| `models/` | VAE, GAN, PCA and classifier artifacts |
| `results/` | CSV experiment results |
| `app.py` | FastAPI prediction service |
| `monitoring.py` | PSI and KS drift simulation with MLflow |
| `tests/test_api.py` | Five API tests |
| `Dockerfile` | Container build |
| `.github/workflows/ci.yml` | Lint, test and Docker build workflow |
| `requirements.txt` | Pinned service and monitoring dependencies |
| `model_card.md` | Model purpose, performance, fairness and limitations |
| `Fashion_Without_a_Designer_Report.pdf` | Final research report (add to repository root) |

## Main results

| Experiment | Recorded result |
|---|---:|
| Selected K-Means cluster count | 3 |
| Selected agglomerative cluster count | 4 |
| K-Means bootstrap ARI | 0.923 ± 0.037 |
| Agglomerative bootstrap ARI | 0.628 ± 0.073 |
| Best VAE (beta = 4), TSTR accuracy | 70.41% ± 0.35 percentage points |
| cGAN TSTR accuracy | 10.55% ± 4.08 percentage points |
| Original classifier test accuracy | 80.86% |
| Mitigated classifier test accuracy | 79.38% |
| TPR gap before / after mitigation | 0.1954 / 0.0697 |
| Mean PSI at brightness shift 0.1 | 1.1211 |

The VAE outperformed the GAN in the recorded runs. The GAN had very low
within-class diversity, suggesting mode collapse. Reweighting substantially
reduced the TPR gap at a small accuracy cost. Brightness represents a visual
subgroup and is only an approximate style feature.

## Setup (Windows PowerShell)

Use Python 3.12 and open the project root in VS Code.

```powershell
git clone https://github.com/yeldss2164/Fashion-Without-a-Designer.git
cd Fashion-Without-a-Designer
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the experiments, install the additional notebook and training packages:

```powershell
python -m pip install torch torchvision matplotlib ipykernel
```

The service can use the saved classifier and PCA directly. To reproduce the
experiments, select the virtual environment as the Jupyter kernel, then run
all cells in `main.ipynb` followed by `stage3_fairness.ipynb`. Fashion-MNIST
downloads automatically to `data/`. Training on CPU can take time.
Keep the notebook files saved with their source cells and use the CSV files
to reproduce the report tables. Seeds 42–46 are used for five-run experiments.

## API

Start the service from the project root:

```powershell
python -m uvicorn app:app --reload
```

Open [Swagger UI](http://127.0.0.1:8000/docs).

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Service status |
| POST | /predict | Classify a 28 × 28 image |

The prediction request contains exactly 784 flattened pixels normalized to
the interval [0, 1]. The response contains the predicted clothing category,
confidence and the three highest-ranked category suggestions.

Example in a second terminal:

```powershell
python -c "import httpx; print(httpx.get('http://127.0.0.1:8000/health').json()); print(httpx.post('http://127.0.0.1:8000/predict', json={'pixels': [0.5]*784}).json())"
```

The constant-pixel input is a smoke test. For a realistic example, use a
Fashion-MNIST test image as demonstrated in the fairness notebook.

## Testing and CI

```powershell
python -m ruff check app.py monitoring.py tests
python -m pytest tests -v
```

GitHub Actions runs the lint check, all five API tests and the Docker build on
push and pull request. The workflow succeeded for commit `d732f79`.

[View GitHub Actions](https://github.com/yeldss2164/Fashion-Without-a-Designer/actions)

## Docker

With Docker Desktop running, build and start the container:

```powershell
docker build -t fashion-api .
docker run --rm -p 8000:8000 fashion-api
```

Stop any existing local Uvicorn process before starting the container on port 8000.

## Monitoring and MLflow

Run the fairness notebook through its final export cell to create
`data/drift_reference.npz`. This generated file is excluded from version control.

```powershell
python monitoring.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open [MLflow UI](http://127.0.0.1:5000). The script simulates brightness
changes and records Population Stability Index (PSI), the
Kolmogorov–Smirnov statistic and p-values, along with model artifacts.
The results are exported to `results/drift.csv`.

## Rollback plan

If monitoring identifies substantial distribution changes or validated
performance degradation, investigate input preprocessing and evaluate
the baseline on representative data. Stop the current container and launch
the previous classifier with its matching PCA:

```powershell
docker run --rm -p 8000:8000 -e MODEL_PATH=models/classifier_baseline.pkl fashion-api
```

Validate the replacement through the API tests and monitored evaluation
before redeploying a new model.

## Limitations and ethics

- Fashion-MNIST contains small grayscale images and limited style information.
- Average brightness is an approximate visual feature for the fairness audit.
- Nearest-neighbor distances are an exploratory memorization check.
- The classifier offers category suggestions based on model scores.
- Generated garment ideas require human review before commercial use.

Refer to [model_card.md](model_card.md) for model details and fairness results.

## AI assistance

AI tools assisted with code examples, debugging guidance and report drafting.
The experimental results are recorded in the project CSV files.
