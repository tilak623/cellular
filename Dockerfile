FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

ARG KAFKA_VERSION=3.9.1
RUN curl --fail --location --silent --show-error \
        "https://archive.apache.org/dist/kafka/${KAFKA_VERSION}/kafka_2.13-${KAFKA_VERSION}.tgz" \
        --output /tmp/kafka.tgz \
    && mkdir -p /opt/kafka \
    && tar -xzf /tmp/kafka.tgz --strip-components=1 -C /opt/kafka \
    && rm /tmp/kafka.tgz

WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt
COPY . .
RUN chmod +x /app/start.sh

ENV KAFKA_HOME=/opt/kafka \
    KAFKA_HEAP_OPTS="-Xms32m -Xmx128m" \
    KAFKA_JVM_PERFORMANCE_OPTS="-server -XX:+UseSerialGC -Djava.awt.headless=true" \
    JAVA_TOOL_OPTIONS="-XX:MaxMetaspaceSize=80m -XX:ReservedCodeCacheSize=32m -XX:ActiveProcessorCount=1 -Xss512k" \
    KAFKA_BOOTSTRAP_SERVERS=127.0.0.1:9092 \
    KAFKA_SECURITY_PROTOCOL=PLAINTEXT \
    KAFKA_CONSUMER_ENABLED=true \
    KAFKA_DEMO_REPLAY=true

CMD ["/app/start.sh"]
