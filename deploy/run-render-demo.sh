#!/usr/bin/env bash
set -euo pipefail

runtime_dir=$(mktemp -d)
export MODEL_DIR="$runtime_dir/models"
export DATABASE_URL=postgresql://postgres@127.0.0.1:5432/fraud_db
export REDIS_URL=redis://127.0.0.1:6379/0
export SCORING_URL=http://127.0.0.1:8000/score
pg_bin=/usr/lib/postgresql/15/bin
api_pid=
dashboard_pid=
redis_pid=

stop_children() {
    for pid in "$api_pid" "$dashboard_pid" "$redis_pid"; do
        if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
    done
    runuser -u postgres -- "$pg_bin/pg_ctl" -D "$runtime_dir/postgres" -m fast stop >/dev/null 2>&1 || true
    wait || true
}
trap stop_children EXIT
trap 'exit 0' TERM INT

mkdir -p "$MODEL_DIR"
cat /etc/secrets/model-part-{1,2}.b64 | base64 --decode | gzip -d >"$MODEL_DIR/fraud_lgbm_pipeline.joblib"
cp /etc/secrets/model_metadata.json "$MODEL_DIR/model_metadata.json"
chmod 711 "$runtime_dir"
install -d -o postgres -g postgres -m 700 "$runtime_dir/postgres"
runuser -u postgres -- "$pg_bin/initdb" -D "$runtime_dir/postgres" --auth=trust --no-locale >/dev/null
runuser -u postgres -- "$pg_bin/pg_ctl" -D "$runtime_dir/postgres" \
    -o "-h 127.0.0.1 -k $runtime_dir/postgres -c shared_buffers=16MB -c max_connections=20" -w start >/dev/null
runuser -u postgres -- "$pg_bin/createdb" -h 127.0.0.1 fraud_db
redis-server --bind 127.0.0.1 --save "" --appendonly no --maxmemory 32mb --maxmemory-policy allkeys-lru &
redis_pid=$!

uvicorn src.serving.main:app --host 127.0.0.1 --port 8000 &
api_pid=$!
streamlit run dashboard/app.py --server.headless=true \
    --server.address=0.0.0.0 --server.port="${PORT:-10000}" &
dashboard_pid=$!

wait -n "$api_pid" "$dashboard_pid" "$redis_pid"
