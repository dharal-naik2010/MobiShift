#!/usr/bin/env bash
# deploy.sh TAG: pull ghcr.io/dharal-naik2010/mobishift:TAG, replace the running
# container, wait for the health check, and roll back to the previous image if it fails.
set -euo pipefail

IMAGE="ghcr.io/dharal-naik2010/mobishift"
TAG="${1:-latest}"
NAME="mobishift"
RUN_OPTS=(-d --name "$NAME" --restart unless-stopped -p 127.0.0.1:8501:8501)

echo "==> Pulling $IMAGE:$TAG"
docker pull "$IMAGE:$TAG"

PREVIOUS=$(docker inspect --format '{{.Config.Image}}' "$NAME" 2>/dev/null || true)
echo "==> Replacing container (previous: ${PREVIOUS:-none})"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run "${RUN_OPTS[@]}" "$IMAGE:$TAG"

echo "==> Waiting for health check"
for i in $(seq 1 45); do
  if curl -fsS http://127.0.0.1:8501/_stcore/health >/dev/null 2>&1; then
    echo "==> Deploy OK: $IMAGE:$TAG (healthy after $((i * 2))s)"
    docker image prune -f >/dev/null
    exit 0
  fi
  sleep 2
done

echo "==> Deploy FAILED: rolling back to ${PREVIOUS:-nothing}" >&2
docker logs --tail 30 "$NAME" >&2 || true
if [[ -n "$PREVIOUS" ]]; then
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run "${RUN_OPTS[@]}" "$PREVIOUS"
fi
exit 1
