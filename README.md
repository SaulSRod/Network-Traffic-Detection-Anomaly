## Project Overview

This project investigates whether machine learning models can differentiate normal network traffic from malicious network traffic while minimizing false positives. Logistic Regression and Random Forest are compared against a majority-class baseline. The project also investigates repeated records, differences between validation and testing performance, feature importance, and detection performance across individual attack categories.

Python is used for data processing, exploratory data analysis, model training, and evaluation. PostgreSQL, running locally through Docker, is used to store the original training and testing datasets. A single Python script executes the complete workflow.

## Project Structure

The following is the expected layout for running the project. Keep the Python scripts, Docker Compose file, and `data/` and `database/` directories together.

```text
Network-Traffic-Anomaly-Detection/
├── CS439 Final Project Report.pdf
├── README.md
├── .gitignore
└── Code/
    └── Network-Traffic-Anomaly-Detection/
        ├── requirements.txt
        ├── docker-compose.yml
        ├── run_etl.py
        ├── run_project.py
        ├── data/
        │   └── raw/
        │       ├── UNSW_NB15_training-set.csv
        │       └── UNSW_NB15_testing-set.csv
        ├── database/
        │   ├── database.sql
        │   └── queries.sql
        ├── results/     # Generated CSV results
        └── figures/     # Generated plots and report tables
```

Note: The `results/` and `figures/` directories are created automatically if they don't already exist when run_project.py is executed.

## Running the Project

### Full workflow (recommended way to run the project)

From the project root, run:

```powershell
python run_project.py
```

Note: Ensure that Docker Desktop is installed and running, all required Python dependencies are installed, and both CSV datasets are located in data/raw/ before running the script. If the user does not have Docker installed or does not wish to set it up, a CSV-only execution method is provided below under "Alternative execution options."

This script performs the following steps:

1. Starts the PostgreSQL 16 container using Docker Compose and waits for a database connection.
2. Executes the ETL process, validates the source records, creates the database table and views, and loads both dataset partitions.
3. Retrieves the data from PostgreSQL and verifies that the records match the original CSV files.
4. Performs data quality assessment, descriptive statistics, correlation analysis, and exploratory visualizations.
5. Creates a group-aware training and validation split to keep identical predictive feature records within the same partition.
6. Trains the majority-class baseline, Logistic Regression, and Random Forest; evaluates nine model hyperparameter configurations plus the baseline using validation data.
7. Retrains the selected configurations on the full original training dataset and evaluates them using the official testing dataset.
8. Performs additional experiments and saves numerical results and figures.

Successful execution prints `Project completed` and the locations of the generated results and figures. Model training can take some considerable time depending on the device you have and it's capabilities. The provided low-memory runner limits numerical-library threads and Random Forest parallelism to reduce memory usage.

### Alternative execution options

| Command | Purpose |
| --- | --- |
| `python run_project.py --skip-etl` | Reuses previously loaded database records; still compares them with the original CSVs. |
| `python run_project.py --no-docker-start` | Uses an already running PostgreSQL database without starting Docker Compose. |
| `python run_project.py --csv-only` | Runs the analysis directly from the original CSV files, bypassing Docker and PostgreSQL. |

The CSV-only option is a final fallback for environments where Docker and PostgreSQL are unavailable. It does not reproduce the database portion of the project. Do not combine it with the database options.

## PostgreSQL and ETL

The database service uses PostgreSQL 16 with the following default local configuration:

| Setting | Value |
| --- | --- |
| Host | 127.0.0.1 |
| Port | 5432 |
| Database | network_anomaly_db |
| User | postgres |
| Main table | network_traffic |
| Views | network_training, network_testing |

The database uses a composite primary key consisting of `dataset_split` and `id`. Both partitions are loaded in a single transaction. The ETL script preserves repeated network feature records while validating IDs, labels, column names, missing values, and record counts.

To execute only the database setup and ETL portion:

```powershell
docker compose up -d
python run_etl.py
```

To inspect the loaded data:

```powershell
docker compose exec postgres psql -U postgres -d network_anomaly_db
```

```sql
SELECT dataset_split, COUNT(*)
FROM network_traffic
GROUP BY dataset_split;
```

Expected counts: `train` = 175,341; `test` = 82,332. More example queries can be found in `database/queries.sql`. Enter `\q` to exit psql.

To stop the database after use:

```powershell
docker compose stop
```

The supplied Compose configuration uses local-only trust authentication for development. Re-running the ETL replaces the contents of this project's `network_traffic` table; use a dedicated project database. Do not delete the Docker volume unless you intend to remove the stored data.


## Requirements

- Python 3 with the dependencies listed below (the scripts were run using Python 3.14.7).
- Docker Desktop with Docker Compose, running locally for the PostgreSQL workflow.
- Sufficient disk space and memory for the datasets, database, and model training.

Python dependencies:

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- SQLAlchemy
- psycopg2-binary

No API keys are required. PostgreSQL is provided by the Docker container, so a separate PostgreSQL installation is not required.

## Setup Instructions (Windows / PowerShell)

Open a terminal in the Code/Network-Traffic-Anomaly-Detection/ directory containing run_project.py. Creating a virtual environment is recommended. Install the required packages using the following commands:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The commands below use `python` for readability. Activate the virtual environment first, or replace `python` with `.\.venv\Scripts\python.exe` in every command if activation is unavailable.

```powershell
.\.venv\Scripts\Activate.ps1
```

Make sure both original CSV files are in `data/raw/` before continuing. Start Docker Desktop and wait until the Docker engine is running.

## Generated Outputs

All numerical outputs are stored as CSV files in `results/`. Some of the main outputs are:

| File | Description |
| --- | --- |
| `data_quality.csv` | Missing values, record counts, and duplicate statistics |
| `duplicates_by_attack.csv` | Repeated records by attack category |
| `feature_summary_by_label.csv` | Descriptive statistics by classification label |
| `label_correlation.csv` | Pearson correlations with the binary target |
| `validation_split_distribution.csv` | Class proportions in the internal partitions |
| `hyperparameter_tuning.csv` | Results of all validation configurations |
| `selected_hyperparameters.csv` | Selected configuration for each model |
| `validation_results.csv` | Validation classification metrics |
| `test_results.csv` | Official testing classification metrics |
| `test_confusion_counts.csv` | True/false positive and negative counts |
| `accuracy_shift_decomposition.csv` | Analysis of validation-to-test accuracy changes |
| `test_overlap_summary.csv` | Exact feature overlap between original partitions |
| `non_overlap_results.csv` | Evaluation after excluding overlapping test records |
| `correlation_vs_rf_importance.csv` | Comparison of correlation and Random Forest importance |
| `attack_category_recall.csv` | Detection performance by attack category |

The tables included in the final report were formatted separately using the CSV outputs generated by the main runner. Although the main runner does not regenerate the report table images, their numerical contents can be reproduced using the saved CSV results. Re-running the main script will overwrite existing CSV results and plots with the same filenames. Other files within the directories remain unchanged.

## Troubleshooting

- **Docker connection error:** Verify Docker Desktop is running and check `docker compose ps` and `docker compose logs postgres`. On Windows, Docker may require WSL 2 and virtualization support.
- **Port 5432 already in use:** Stop the conflicting service or change the host port in `docker-compose.yml` and set the `NETWORK_DB_URL` environment variable to match. For example, with host port 5433: `$env:NETWORK_DB_URL = "postgresql+psycopg2://postgres@127.0.0.1:5433/network_anomaly_db"`.
- **Missing dataset files:** Confirm the exact filenames and verify they are in `data/raw/`.
- **Missing Python packages:** Install dependencies using the same Python environment used to execute the scripts.
- **Memory allocation errors:** Use the script `run_project.py` as is, close memory-intensive applications, and avoid running multiple training processes concurrently. The current script limits numerical-library threads and uses one Random Forest worker.