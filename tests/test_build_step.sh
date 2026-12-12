#!/bin/bash
# Runs the real Jenkins build step against fake kaggle/docker/curl commands (Linux, needs git + jq).
HERE=$(cd "$(dirname "$0")/.." && pwd); T=$(mktemp -d); PASS=0; FAIL=0
export ST=$T/state PATH=$T/bin:$PATH; mkdir -p "$T/bin"
cat > "$T/bin/sleep" <<'S'
#!/bin/bash
[ -z "$START" ] || /bin/sleep 1  # only the total-limit test needs real time
S
cat > "$T/bin/kaggle" <<'S'
#!/bin/bash
later() { local n; n=$(cat $ST/$1 2>/dev/null || echo 0); echo $((n + 1)) > $ST/$1; [ $n -ge ${2:-0} ]; }  # true after N calls
dir() { while [ $# -gt 0 ]; do [ "$1" = -p ] && { echo "$2"; return; }; shift; done; }
D=$(dir "$@"); echo "kaggle $*" >> $ST/calls
[ -s "$KAGGLE_CONFIG_DIR/kaggle.json" ] || { echo "Authentication required"; exit 1; }
case "$1 $2" in
  "datasets version") [ $D = ds ] && cp ds/run_id.txt ds/latest_batch.txt $ST/
     [ $D = ckpt ] && [ -n "$CKPT_FAIL" ] && { echo "500 error"; exit 0; }
     echo "Dataset version is being created. Please check progress" ;;
  "datasets status") echo ready ;;
  "datasets download") mkdir -p $D; later ds "$DS_SLOW" && cp $ST/run_id.txt $D/ || echo old > $D/run_id.txt ;;
  "kernels push") later push "$SLOT_BUSY" && echo "Kernel version 9 successfully pushed." || echo "Kernel push error: Maximum batch GPU session count of 2 reached." ;;
  "kernels status") later q "$QUEUED" || { echo 'has status "KernelWorkerStatus.QUEUED"'; exit; }
     later st 2 && echo "has status \"KernelWorkerStatus.${KSTATUS:-COMPLETE}\"" || echo 'has status "KernelWorkerStatus.RUNNING"' ;;
  "kernels logs") echo "some kaggle log" ;;
  "kernels output") later out "$OUT_LATE" || exit 0
     echo m > $D/model.pt; cp $ST/run_id.txt $D/; [ -n "$STALE" ] && echo old-run > $D/run_id.txt
     echo "{\"accuracy\":$NEW,\"trained_on_batch\":\"$(cat $ST/latest_batch.txt)\"}" > $D/metrics.json
     echo '[{"stream_name":"stdout","data":"GPU count: 2"}]' > $D/k.log ;;
esac
S
cat > "$T/bin/docker" <<'S'
#!/bin/bash
echo "docker $*" >> $ST/calls
case "$1" in
  push) [ -n "$PUSH_FAIL" ] && { echo denied; exit 1; }; exit 0 ;;
  login) cat >/dev/null ;;
  run) [[ "$*" == *"--name food101-check"* ]] && { [ -n "$BAD_IMAGE" ] || echo build-$BUILD_NUMBER > $ST/check; exit 0; }
       echo build-$BUILD_NUMBER > $ST/app ;;
esac
S
cat > "$T/bin/curl" <<'S'
#!/bin/bash
[[ "$*" == *:8001* ]] && F=check || F=app
[ -f $ST/$F ] || exit 7
echo "{\"accuracy\":0.84,\"model_version\":\"$(cat $ST/$F)\"}"
S
chmod +x "$T"/bin/*; echo '{"username":"u","key":"KEY-SECRET"}' > "$T/kaggle.json"

repo() {  # fresh repo with one finished commit
  rm -rf "$T/repo" "$ST"; mkdir -p "$T/repo/data" "$ST"; cd "$T/repo"; git init -q -b main
  git config user.email t@t; git config user.name t
  echo a > train.txt; echo b > test.txt; echo readme > README.md; commit base; echo build-0 > $ST/app
}
commit() { git add -A; git commit -qm "$1"; }
csv() { for f in "$@"; do echo "image_id,label$RANDOM" > data/$f.csv; done; }
run() {  # run "<name>" <exit code> "<text in log>" <app version after> [VAR=value...]
  local name=$1 code=$2 text=$3 app=$4; shift 4
  env KAGGLE_JSON="$T/kaggle.json" DOCKERHUB_USER=u DOCKERHUB_TOKEN=TOK-SECRET BUILD_NUMBER=7 NEW=0.85 "$@" \
    bash -c 'SECONDS=${START:-0}; . "$0"' "$HERE/jenkins/build-step.sh" > "$T/log" 2>&1; local got=$?
  local now; now=$(cat $ST/app 2>/dev/null || echo none); local why=""
  [ $got = $code ] || why+=" exit=$got"; grep -qF -- "$text" "$T/log" || why+=" missing '$text'"
  [ "$now" = $app ] || why+=" app=$now"; grep -q SECRET "$T/log" && why+=" SECRET IN LOG"
  if [ $app = build-0 ] && grep -qE "docker push.*:latest|docker rm -f food101$" $ST/calls 2>/dev/null; then why+=" touched the deployment"; fi
  if [ -z "$why" ]; then PASS=$((PASS + 1)); echo "PASS  $name"; else FAIL=$((FAIL + 1)); echo "FAIL  $name:$why"; tail -15 "$T/log"; fi
}

repo; csv batch_02; commit b;                         run "new batch, better model" 0 "model deployed" build-7
repo; csv batch_02; commit b;                         run "worse model" 0 "model rejected" build-0 NEW=0.80
repo; csv batch_02; commit b;                         run "equal accuracy" 0 "model rejected" build-0 NEW=0.84
repo; csv batch_02; commit b; rm $ST/app;             run "app down counts as 0" 0 "model deployed" build-7 NEW=0.10
repo; csv batch_02; commit b; csv batch_02; commit m; run "modified batch" 0 "new batch: batch_02" build-7
repo; csv batch_02; commit b; git rm -q data/batch_02.csv; commit d; run "deleted batch" 0 "no new batch" build-0
repo; echo x >> README.md; commit r;                  run "README-only commit" 0 "no new batch" build-0
repo; csv batch_00; commit b; csv batch_00 batch_01; commit two; run "2 CSVs: the added one wins over the modified one" 0 "new batch: batch_01" build-7
repo; csv batch_09 batch_10; commit two;              run "2 added CSVs: the highest number" 0 "new batch: batch_10" build-7
repo; git mv README.md R.md; csv batch_00; commit b; git mv data/batch_00.csv data/batch_03.csv; commit mv; run "renamed batch counts as new" 0 "new batch: batch_03" build-7
repo;                                                 run "first commit, no HEAD~1, no batch" 0 "no new batch" build-0
repo; rm -rf .git; git init -q -b main; git config user.email t@t; git config user.name t; csv batch_02; commit first; run "first commit, no HEAD~1, with a batch" 0 "new batch: batch_02" build-7
repo; P=$(git rev-parse HEAD); csv batch_02; commit b; echo x >> README.md; commit r; run "batch push + README push merged in one build" 0 "new batch: batch_02" build-7 GIT_PREVIOUS_COMMIT=$P
repo; csv batch_02; commit b; P=$(git rev-parse HEAD); echo x >> README.md; commit r; run "README push after the batch was built" 0 "no new batch" build-0 GIT_PREVIOUS_COMMIT=$P
repo; csv batch_02; commit b;                         run "manual rebuild of the same commit" 0 "new batch: batch_02" build-7 GIT_PREVIOUS_COMMIT=$(git rev-parse HEAD)
repo; csv batch_02; commit b;                         run "GPU slots busy, then free" 0 "model deployed" build-7 SLOT_BUSY=4
repo; csv batch_02; commit b;                         run "GPU slots never free" 1 "kernel push failed" build-0 SLOT_BUSY=99
repo; csv batch_02; commit b;                         run "Kaggle run error" 1 "Kaggle run failed" build-0 KSTATUS=ERROR
repo; csv batch_02; commit b;                         run "Kaggle run cancelled" 1 "Kaggle run failed" build-0 KSTATUS=CANCEL_ACKNOWLEDGED
repo; csv batch_02; commit b;                         run "Kaggle run never ends (40-min cap)" 1 "timed out (40 min running" build-0 KSTATUS=RUNNING
repo; csv batch_02; commit b;                         run "long GPU queue (45 min), then a normal run" 0 "model deployed" build-7 QUEUED=90
repo; csv batch_02; commit b;                         run "GPU queue never ends (total limit)" 1 "timed out (0 min running" build-0 QUEUED=99999 START=3298
repo; csv batch_02; commit b;                         run "output appears late" 0 "model deployed" build-7 OUT_LATE=3
repo; csv batch_02; commit b;                         run "output of an older run is refused" 1 "output is not from this run" build-0 STALE=1
repo; csv batch_02; commit b;                         run "dataset still processing, then ready" 0 "model deployed" build-7 DS_SLOW=5
repo; csv batch_02; commit b;                         run "dataset never ready" 1 "dataset was not ready" build-0 DS_SLOW=999
repo; csv batch_02; commit b;                         run "docker push fails" 1 "keeping the old model" build-0 PUSH_FAIL=1
repo; csv batch_02; commit b;                         run "new image does not start" 1 "keeping the old model" build-0 BAD_IMAGE=1
repo; csv batch_02; commit b;                         run "checkpoint upload fails" 1 "keeping the old model" build-0 CKPT_FAIL=1
echo "$PASS passed, $FAIL failed"; rm -rf "$T"; [ $FAIL = 0 ]
