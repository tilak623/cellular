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

### Connect the Render website to a managed Kafka broker

The Render web service runs the Kafka consumer in a background thread within the Streamlit process;
it does not require a separate paid worker. Kafka itself must be a managed broker reachable from
Render. Create the `cellular.telemetry` and `cellular.forecasts` topics in the broker's console.

In the Render service's **Environment** settings, add:

| Variable | Value |
|---|---|
| `KAFKA_CONSUMER_ENABLED` | `true` |
| `KAFKA_BOOTSTRAP_SERVERS` | Broker host(s) and port(s), comma-separated |
| `KAFKA_SECURITY_PROTOCOL` | `SASL_SSL` (or the protocol required by your provider) |
| `KAFKA_SASL_MECHANISM` | `PLAIN`, `SCRAM-SHA-256`, or `SCRAM-SHA-512` as required |
| `KAFKA_SASL_USERNAME` | Broker username/API key |
| `KAFKA_SASL_PASSWORD` | Broker password/API secret |

Keep credentials in Render environment variables; never commit them. The Blueprint declares the
broker address and credentials as unsynced variables so they can be supplied privately. Deploy the
branch containing these changes and use the build command `pip install -r requirements-deploy.txt`;
that file installs `kafka-python`. If Render reports `No module named kafka`, verify the deployed
branch/commit and build log, then trigger a fresh deploy after confirming that dependency installed.

The page's **Kafka Stream** tab polls the forecast topic every 10 seconds. To test it, configure the
same broker variables in a local PowerShell session and publish sample records:

```powershell
python -m pip install kafka-python==2.2.15
$env:KAFKA_BOOTSTRAP_SERVERS = "your-broker-host:9092"
$env:KAFKA_SECURITY_PROTOCOL = "SASL_SSL"
$env:KAFKA_SASL_MECHANISM = "PLAIN"
$env:KAFKA_SASL_USERNAME = "your-user"
$env:KAFKA_SASL_PASSWORD = "your-secret"
python kafka_stream.py produce --limit 200 --interval-seconds 0.1
```

Replace the example connection settings with those from your broker. For real forecasting, a network
telemetry producer must continuously send current cell measurements in the documented event schema;
the CSV producer is a test/replay source. The local Docker Compose broker remains for development
only and is not started by Render.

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

The full `requirements.txt` includes PyTorch and is intended for local model training. Render should
use the lean deployment requirements, which include `kafka-python` but omit model-training libraries.

1. Connect the existing GitHub repository to Render and deploy its `main` branch, or apply the
   Blueprint in `render.yaml`.
2. Use build command `pip install -r requirements-deploy.txt` and start command
   `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.
3. Configure the managed broker environment variables listed in
   [Connect the Render website to a managed Kafka broker](#connect-the-render-website-to-a-managed-kafka-broker).
4. Ensure the broker allows connections from Render and both Kafka topics exist.

The Render service consumes telemetry in a background thread and the dashboard reads forecast
records from Kafka, so it does not depend on a Render persistent disk or an additional worker.
Free Render services may sleep when idle; the consumer reconnects when the web service starts again.

## Retraining after deployment
Re-run `python train_models.py` locally, commit the updated `results/` and `exports/` to the deployed branch, and push; the app redeploys automatically.
