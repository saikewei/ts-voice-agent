#!/bin/sh
# Execute only through the release workflow; never source an environment file as shell code.
set -eu

release_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
project_dir=${TS_VOICE_AGENT_DEPLOY_PROJECT_DIR:-/volume1/docker/ts-voice-agent}

: "${DEPLOY_SHA:?DEPLOY_SHA is required}"
case "$DEPLOY_SHA" in
  *[!0-9a-f]*|"") echo "Invalid release revision" >&2; exit 1 ;;
esac
[ "${#DEPLOY_SHA}" -eq 40 ] || { echo "Invalid release revision" >&2; exit 1; }

[ -f "$project_dir/.env" ] || { echo "Missing production env file: $project_dir/.env" >&2; exit 1; }
[ -s "$project_dir/models/silero_vad.onnx" ] || {
  echo "Missing Silero VAD model in $project_dir/models" >&2; exit 1;
}
[ -s "$project_dir/models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01/tokens.txt" ] || {
  echo "Missing KWS model files in $project_dir/models" >&2; exit 1
}

export IMAGE_TAG="$DEPLOY_SHA"
export TS_HOST_DATA_DIR="$project_dir/data"
export TS_HOST_MODELS_DIR="$project_dir/models"

compose() {
  docker compose \
    --project-name ts-voice-agent \
    --project-directory "$project_dir" \
    --env-file "$project_dir/.env" \
    --file "$release_dir/docker-compose.yml" \
    --file "$release_dir/docker-compose.nas.yml" \
    "$@"
}

docker compose up --help | grep -q -- --wait-timeout || {
  echo "Docker Compose with health waiting is required" >&2
  exit 1
}

# Validate required non-secret fields without printing rendered config or secrets.
configuration=$(compose config)
server_configured=$(printf '%s\n' "$configuration" | awk '$1=="TS_SERVER_ADDRESS:" {value=$0; sub(/^[^:]*:[[:space:]]*/,"",value); gsub(/["\047]/,"",value); if (length(value)>0 && value!="null") print "yes"; exit}')
[ "$server_configured" = yes ] || {
  echo "TS_SERVER_ADDRESS is missing in $project_dir/.env" >&2
  exit 1
}
unset configuration

compose config --quiet
compose pull ts-voice-agent
compose up --detach --wait --wait-timeout 120 --remove-orphans ts-voice-agent
compose ps

connected_ok=false
for _attempt in 1 2 3 4 5; do
  if compose logs --no-color --since 5m ts-voice-agent | grep -q 'event=ts_connected'; then
    connected_ok=true
    break
  fi
  sleep 3
done

if [ "$connected_ok" != true ]; then
  echo "ts-voice-agent did not log event=ts_connected within wait window" >&2
  exit 1
fi

# Print only the non-secret connection confirmation line(s).
compose logs --no-color --since 5m ts-voice-agent | grep 'event=ts_connected' | tail -n 3

printf '%s\n' "$DEPLOY_SHA" > "$release_dir/deployed-revision"
docker image prune -f
docker stats --no-stream --format '{{.Name}} mem={{.MemUsage}} cpu={{.CPUPerc}}' ts-voice-agent || true
echo "Release $DEPLOY_SHA healthy"
