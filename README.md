# Comparative Performance Analysis of Time-Series and Machine Learning Models for Cellular Network Data Traffic Forecasting

Forecasts cellular demand from hourly macro-cell traffic (`M1`) in
`hetnet_traffic_hourly_1year.csv` (8,760 rows, 2024) with **Apache Kafka** streaming,
an interactive **Streamlit + Plotly** dashboard, and offline **SARIMA**, **XGBoost** and **LSTM** benchmarks.

## Project structure

```
CellularForecastApp/
├── app.py                    # entry point: launches the Streamlit dashboard (reads results/)
├── data_loader.py            # loading, split, lag features, LSTM windows + scaling
├── train_models.py           # trains/evaluates all models, writes results + exports
├── kafka_stream.py           # CSV telemetry producer and Kafka forecast consumer
├── docker-compose.yml        # local Apache Kafka broker (KRaft)
├── Dockerfile                # Render Free image with Kafka + Streamlit
├── start.sh                  # starts Kafka, topics, app and demo producer
├── tests/test_kafka_stream.py # focused streaming/forecast tests
├── requirements.txt          # ALL dependencies (training + dashboard)
├── requirements-deploy.txt   # lean dashboard-only deps (Render / cloud)
├── render.yaml               # Render blueprint
├── .streamlit/config.toml
├── data/hetnet_traffic_hourly_1year.csv
├── exports/                  # model weights (created by train_models.py)
└── results/                  # model_benchmark_results.csv, test_predictions.csv, 72 h plot, log, metadata
```

## Run locally

```bash
cd CellularForecastApp
python -m venv .venv
source .venv/bin/activate            # Linux/macOS
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python data_loader.py                # optional: sanity-check the pipeline
python train_models.py               # full benchmark (SARIMA is the slowest step)
python app.py                        # launches http://localhost:8501  (same as: streamlit run app.py)
```

Useful flags: `--epochs 30`, `--skip-sarima`, `--skip-xgboost`, `--skip-lstm`, `--seed 7`,
`--sarima-order 1,0,1`, `--sarima-seasonal 1,1,1,24`, `--sarima-maxiter 30`, `--data-path path/to/file.csv`.

## Dashboard tabs

`Kafka Stream` (consumed live forecasts) · `Overview` (all benchmark models overlaid) · `SARIMA` · `XGBoost` ·
`LSTM` (per-model KPIs, forecast, residuals, predicted-vs-actual scatter, residual histogram, MAE by hour and weekday,
hyperparameters) · `Benchmark` · `About`.
The sidebar sliders (horizon 24-168 h, window start) apply to every tab.

## Apache Kafka streaming

The streaming pipeline publishes timestamped `M1` demand records to Kafka. A consumer forecasts the
next hour using a seasonal-naive baseline (same hour last week, then same hour yesterday, then the
latest observation) and publishes each result to `cellular.forecasts`. The Streamlit **Kafka Stream**
tab reads the forecast topic directly, so it works across restarts without relying on Render's
ephemeral local filesystem. This stream forecast is separate from the offline SARIMA/XGBoost/LSTM
benchmark.

Requirements: Docker Desktop with Docker Compose, and the project's Python dependencies.

```powershell
# Start the local Apache Kafka broker
docker compose up -d kafka

# Terminal 1: start the forecast consumer
python kafka_stream.py consume

# Terminal 2: replay 24 source records as a short stream
python kafka_stream.py produce --limit 24 --interval-seconds 0.1

# Run the focused tests
python -m unittest discover -s tests
```

By default, the local broker is `localhost:9092`; topics are `cellular.telemetry` and
`cellular.forecasts`. Producer events include a schema version, event ID, cell ID, timestamp, and
non-negative demand in MB. The consumer commits offsets after publishing a forecast. Delivery is
at-least-once, so a restart can repeat the last output record.

### Kafka on Render Free

The Render Free service runs a single-node Apache Kafka KRaft broker and Streamlit in the same Docker
container. Kafka listens only on `127.0.0.1:9092`; it is not exposed publicly. On startup, the service
creates both topics and replays 200 sample records from the included CSV. The Streamlit app starts its
forecasting consumer automatically when the page is first opened. No external broker, paid Render
service, or Kafka credentials are required. The web page reads forecasts directly from the Kafka
topic and refreshes every 10 seconds.

Sync the `render.yaml` Blueprint from the repository's `main` branch. Its service name matches the
existing Render service (`cellular-forecast-app`), so the sync updates that service instead of creating
a second one. It selects the Free plan and `Dockerfile`, which installs Java 17, Apache Kafka 3.9.1,
and the lean Python dependencies (including `kafka-python`). If the deployed service still reports
`No module named kafka`, confirm its latest deploy uses the Dockerfile and wait for that build to finish.

**Free-tier limitation:** Render can spin a Free web service down after inactivity and can restart it;
its filesystem is ephemeral and cannot use a persistent disk. Kafka data is therefore temporary and
is recreated/reseeded when the service starts. This setup is a free, self-contained demo using the
included historical dataset, not a durable production broker or a live cellular-network feed.

## Methodology

| Item | Setting |
|---|---|
| Split | Chronological 80 % / 20 % (7,008 train / 1,752 test hours), no shuffling |
| SARIMA | (1,0,1)x(1,1,1,24); fitted on train, then rolling 1-step-ahead filtering over test without refitting |
| XGBoost | `lag_1`, `lag_24`, `lag_168`, `hour_of_day`, `day_of_week`; early stopping on last 10 % of train |
| LSTM | 2 layers x 64 units, 24-hour windows, MinMaxScaler fitted on train only, early stopping |
| Metrics | RMSE, MAE (MB), training time (s), inference latency (ms/record, batch-amortised) |
| Post-processing | Predictions clipped at 0 MB |

All models are scored on identical test timestamps with one-step-ahead forecasts from true history, so the
comparison is like-for-like. Seasonal period 24 captures the daily cycle; the strong weekly pattern is only
captured by XGBoost (`lag_168`, `day_of_week`) - worth discussing in the paper. Run-to-run results vary slightly
(LSTM especially); report the seed and `results/run_metadata.json`.

## Deploy on Render

Apply the Blueprint in `render.yaml` to the existing repository's `main` branch. It builds the
Dockerfile on the Free plan; the container starts the broker, creates Kafka topics, seeds telemetry,
and serves the Streamlit app. The consumer starts automatically when the app is first opened. No
separate worker, database, managed Kafka plan, or credentials are needed for this demo.

## Retraining after deployment
Re-run `python train_models.py` locally, commit the updated `results/` and `exports/` to the deployed branch, and push; the app redeploys automatically.
