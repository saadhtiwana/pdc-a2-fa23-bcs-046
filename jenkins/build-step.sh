#!/bin/bash
set -euo pipefail
USER_K=saadhtiwana
IMAGE=saadhtiwana/fa23-bcs-046-food101
KERNEL=$USER_K/pdc-a2-train
SECRETS=$(mktemp -d)                                    # private folder, removed when the build ends
trap 'rm -rf "$SECRETS"; docker rm -f food101-check >/dev/null 2>&1 || true' EXIT
install -m 600 "$KAGGLE_JSON" "$SECRETS/kaggle.json"    # secret file from Jenkins Credentials
export KAGGLE_CONFIG_DIR=$SECRETS DOCKER_CONFIG=$SECRETS

phase() { echo "=== $(date +%T) (+$((SECONDS / 60))m$((SECONDS % 60))s) $*"; }
retry() { local n; for n in 1 2 3; do "$@" && return 0; echo "attempt $n failed: $1 $2"; sleep 20; done; return 1; }
new_version() {                                         # the CLI exits 0 even on errors, so check its message
  local out; out=$(kaggle datasets version -q -p "$1" -m "$2" 2>&1) || true
  tail -1 <<< "$out"; [[ "$out" == *"is being created"* ]]
}
wait_for_app() {                                        # wait_for_app <port>: until it serves this build's model
  local i; for i in $(seq 1 40); do
    [ "$(curl -s --max-time 5 "http://localhost:$1/accuracy" | jq -r .model_version 2>/dev/null)" = "build-$BUILD_NUMBER" ] && return 0
    sleep 3
  done; return 1
}

phase "1. find the new batch"
# Every commit since the last build (newest first), so a batch is not lost when two pushes share one build.
PREV=${GIT_PREVIOUS_COMMIT:-}
if [ -z "$PREV" ] || [ "$PREV" = "$(git rev-parse HEAD)" ] || ! git merge-base --is-ancestor "$PREV" HEAD 2>/dev/null; then
  PREV=$(git rev-parse -q --verify HEAD~1 || true)
fi
FILE=""
for C in $(git rev-list --first-parent ${PREV:+$PREV..}HEAD); do
  PARENT=$(git rev-parse -q --verify "$C~1" || git hash-object -t tree /dev/null)
  for KIND in A M; do                                   # an added batch wins over a modified one
    F=$(git diff --name-only --no-renames --diff-filter=$KIND "$PARENT" "$C" -- data/ | grep '\.csv$' | sort -V | tail -1 || true)
    if [ -n "$F" ] && [ -f "$F" ]; then FILE=$F; break 2; fi
  done
done
if [ -z "$FILE" ]; then echo "no new batch"; exit 0; fi
BATCH=$(basename "$FILE" .csv)
RUN_ID="$BUILD_NUMBER-$(date +%s)"
echo "new batch: $BATCH ($(wc -l < "$FILE") lines)"

phase "upload the batch to the Kaggle dataset"
rm -rf ds ckpt out model.pt metrics.json; mkdir ds ckpt out
cp train.txt test.txt data/*.csv ds/
echo "$BATCH" > ds/latest_batch.txt
echo "$RUN_ID" > ds/run_id.txt
echo "{\"title\":\"pdc-a2-data\",\"id\":\"$USER_K/pdc-a2-data\",\"licenses\":[{\"name\":\"other\"}]}" > ds/dataset-metadata.json
retry new_version ds "$BATCH (Jenkins build $BUILD_NUMBER)" || { echo "dataset upload failed"; exit 1; }
LIVE=""
for i in $(seq 1 30); do                                # ready AND our version is the live one
  sleep 10
  STATUS=$(kaggle datasets status $USER_K/pdc-a2-data 2>&1 || true)
  rm -rf out/check
  kaggle datasets download $USER_K/pdc-a2-data -f run_id.txt -p out/check --force >/dev/null 2>&1 || true
  LIVE=$(cat out/check/run_id.txt 2>/dev/null || true)
  [[ "$STATUS" == *ready* && "$LIVE" == "$RUN_ID" ]] && break
done
[ "$LIVE" = "$RUN_ID" ] || { echo "dataset was not ready in time"; exit 1; }
echo "dataset status: ready"

phase "2. start the retraining on Kaggle (GPU T4 x2)"
for i in $(seq 1 10); do                                # only 2 GPU sessions are allowed: wait if both are busy
  PUSH=$(kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4 -t 2400 2>&1) || true
  echo "$PUSH"
  [[ "$PUSH" == *"successfully pushed"* ]] && break
  sleep 60
done
[[ "$PUSH" == *"successfully pushed"* ]] || { echo "kernel push failed"; exit 1; }

phase "3. wait for the run (40 minutes of running at most)"
DONE=no; LAST=""; RAN=0                                 # queue time does not count as running,
while [ $RAN -lt 80 ] && [ $SECONDS -lt 3300 ]; do      # but Kaggle must finish 55 min after the build started
  sleep 30
  STATUS=$(kaggle kernels status $KERNEL 2>&1 || true)
  [ "$STATUS" = "$LAST" ] || echo "$(date +%T) $STATUS"
  LAST=$STATUS
  case "$STATUS" in
    *Status.COMPLETE*) DONE=yes; break ;;
    *Status.RUNNING*) RAN=$((RAN + 1)) ;;
    *Status.ERROR*|*Status.CANCEL*) echo "Kaggle run failed"; kaggle kernels logs $KERNEL 2>&1 | tail -40 || true; exit 1 ;;
  esac
done
[ $DONE = yes ] || { echo "Kaggle run timed out ($((RAN / 2)) min running, $((SECONDS / 60)) min in total)"; exit 1; }

phase "4. download model.pt and metrics.json"
for i in $(seq 1 10); do                                # the output can appear a little after COMPLETE
  kaggle kernels output $KERNEL -p out --force >/dev/null 2>&1 || true
  [ "$(cat out/run_id.txt 2>/dev/null)" = "$RUN_ID" ] && [ -s out/model.pt ] && [ -s out/metrics.json ] && break
  echo "output not ready yet"; sleep 20
done
[ "$(cat out/run_id.txt 2>/dev/null)" = "$RUN_ID" ] && [ "$(jq -r .trained_on_batch out/metrics.json)" = "$BATCH" ] \
  || { echo "output is not from this run"; exit 1; }
jq -r '.[] | select(.stream_name=="stdout") | .data' out/*.log | grep -E "GPU|MODE|RETRAIN|epoch|took|METRICS" || true
cp out/model.pt model.pt
jq --arg v "build-$BUILD_NUMBER" '.model_version=$v' out/metrics.json > metrics.json

phase "5. gate"
OLD=$( (curl -s --max-time 10 --retry 5 --retry-delay 5 --retry-all-errors http://localhost:8000/accuracy || true) | jq -r '.accuracy // 0' 2>/dev/null || true)
OLD=${OLD:-0}                                           # app down = 0
NEW=$(jq -r .accuracy metrics.json)
echo "old accuracy=$OLD new accuracy=$NEW"
if jq -en --argjson n "$NEW" --argjson o "$OLD" '$n > $o' >/dev/null; then
  phase "6. build, test and push the image"
  docker build -q -t $IMAGE:build-$BUILD_NUMBER .
  docker rm -f food101-check >/dev/null 2>&1 || true    # try the new image on a private port first
  docker run -d --name food101-check -p 127.0.0.1:8001:8000 $IMAGE:build-$BUILD_NUMBER
  wait_for_app 8001 || { echo "the new image does not work, keeping the old model"; exit 1; }
  docker rm -f food101-check
  echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin 2>/dev/null \
    || { echo "docker login failed, keeping the old model"; exit 1; }
  retry docker push -q $IMAGE:build-$BUILD_NUMBER || { echo "docker push failed, keeping the old model"; exit 1; }
  cp model.pt metrics.json ckpt/
  echo "{\"title\":\"pdc-a2-checkpoint\",\"id\":\"$USER_K/pdc-a2-checkpoint\",\"licenses\":[{\"name\":\"other\"}]}" > ckpt/dataset-metadata.json
  retry new_version ckpt "build-$BUILD_NUMBER accuracy $NEW" || { echo "checkpoint upload failed, keeping the old model"; exit 1; }
  docker tag $IMAGE:build-$BUILD_NUMBER $IMAGE:latest
  retry docker push -q $IMAGE:latest || { echo "docker push failed, keeping the old model"; exit 1; }

  phase "7. replace the running container"
  docker rm -f food101 || true
  docker run -d --restart always --name food101 -p 8000:8000 $IMAGE:latest
  wait_for_app 8000 || { echo "the new container did not start"; exit 1; }
  curl -s http://localhost:8000/accuracy; echo
  echo "model deployed"
else
  echo "model rejected"
fi
# clean up: keep the images of the last two versions
docker images $IMAGE --format '{{.Tag}}' | grep '^build-' | sort -V | head -n -2 | xargs -r -I{} docker rmi $IMAGE:{} >/dev/null || true
docker image prune -f >/dev/null || true
rm -rf ds ckpt out model.pt
phase "finished"
