#!/bin/sh
set -eu

KAFKA_HOME="${KAFKA_HOME:-/opt/kafka}"
KAFKA_CONFIG="/tmp/kafka-server.properties"
KAFKA_DATA_DIR="/tmp/kafka-data"
BOOTSTRAP_SERVERS="${KAFKA_BOOTSTRAP_SERVERS:-127.0.0.1:9092}"
TELEMETRY_TOPIC="${KAFKA_TELEMETRY_TOPIC:-cellular.telemetry}"
FORECAST_TOPIC="${KAFKA_FORECAST_TOPIC:-cellular.forecasts}"
KAFKA_PID=""
APP_PID=""

shutdown() {
    if [ -n "$APP_PID" ]; then
        kill "$APP_PID" 2>/dev/null || true
    fi
    if [ -n "$KAFKA_PID" ]; then
        kill "$KAFKA_PID" 2>/dev/null || true
    fi
}
trap shutdown EXIT INT TERM

mkdir -p "$KAFKA_DATA_DIR"
cat > "$KAFKA_CONFIG" <<EOF
process.roles=broker,controller
node.id=1
controller.quorum.voters=1@127.0.0.1:9093
listeners=PLAINTEXT://127.0.0.1:9092,CONTROLLER://127.0.0.1:9093
advertised.listeners=PLAINTEXT://127.0.0.1:9092
controller.listener.names=CONTROLLER
listener.security.protocol.map=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT
inter.broker.listener.name=PLAINTEXT
log.dirs=$KAFKA_DATA_DIR
num.partitions=1
num.network.threads=2
num.io.threads=2
background.threads=2
offsets.topic.replication.factor=1
transaction.state.log.replication.factor=1
transaction.state.log.min.isr=1
group.initial.rebalance.delay.ms=0
log.retention.hours=24
log.retention.bytes=268435456
log.segment.bytes=16777216
log.cleaner.enable=false
EOF

CLUSTER_ID_PATH="/tmp/kafka-cluster-id"
if [ ! -s "$CLUSTER_ID_PATH" ]; then
    "$KAFKA_HOME/bin/kafka-storage.sh" random-uuid > "$CLUSTER_ID_PATH"
fi
if [ ! -f "$KAFKA_DATA_DIR/meta.properties" ]; then
    "$KAFKA_HOME/bin/kafka-storage.sh" format \
        -t "$(cat "$CLUSTER_ID_PATH")" \
        -c "$KAFKA_CONFIG"
fi

"$KAFKA_HOME/bin/kafka-server-start.sh" "$KAFKA_CONFIG" &
KAFKA_PID=$!

attempt=0
until "$KAFKA_HOME/bin/kafka-topics.sh" --bootstrap-server "$BOOTSTRAP_SERVERS" --list >/dev/null 2>&1; do
    if ! kill -0 "$KAFKA_PID" 2>/dev/null; then
        exit 1
    fi
    attempt=$((attempt + 1))
    if [ "$attempt" -ge 60 ]; then
        echo "Kafka did not become ready within 120 seconds." >&2
        exit 1
    fi
    sleep 2
done

"$KAFKA_HOME/bin/kafka-topics.sh" --bootstrap-server "$BOOTSTRAP_SERVERS" \
    --create --if-not-exists --topic "$TELEMETRY_TOPIC" --partitions 1 --replication-factor 1
"$KAFKA_HOME/bin/kafka-topics.sh" --bootstrap-server "$BOOTSTRAP_SERVERS" \
    --create --if-not-exists --topic "$FORECAST_TOPIC" --partitions 1 --replication-factor 1

echo "Apache Kafka is ready; starting the Streamlit application."
python -m streamlit run app.py --server.port "${PORT:-8501}" --server.address 0.0.0.0 &
APP_PID=$!

if [ "${KAFKA_DEMO_REPLAY:-true}" = "true" ]; then
    python kafka_stream.py produce --limit "${KAFKA_DEMO_RECORDS:-200}" --interval-seconds 0.05
fi

wait "$APP_PID"
