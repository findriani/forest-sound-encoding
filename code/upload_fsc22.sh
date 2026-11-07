#!/usr/bin/env bash
# Upload FSC22.zip from the laptop to the pod's volume in 100 MB parts, without local copies.
# A part already on the pod with the right size is skipped, so rerunning resumes a broken upload.
# At the end the parts are joined on the pod and the zip is checked against the laptop's SHA-256.
# Usage: code/upload_fsc22.sh "<ssh options and user@host, e.g. -p 22042 root@1.2.3.4>" [path to FSC22.zip]
set -euo pipefail
SSH_TARGET="$1"
ZIP="${2:-$(dirname "$0")/../../Dataset/FSC22.zip}"
R=/workspace/suarahutan/raw
WANT=86ca2a53360647d35fbdbb6042a10458ce4afd729131d7a89f87c51573d12955   # results/01_meta/source_zips.txt
PART=$((100 * 1024 * 1024))
SIZE=$(stat -c %s "$ZIP")
N=$(( (SIZE + PART - 1) / PART ))
ssh $SSH_TARGET "mkdir -p $R/fsc22_parts"
for ((i = 0; i < N; i++)); do
  name=$(printf "part_%03d" "$i")
  len=$(( i == N - 1 ? SIZE - i * PART : PART ))
  have=$(ssh $SSH_TARGET "stat -c %s $R/fsc22_parts/$name 2>/dev/null || echo 0")
  if [ "$have" = "$len" ]; then echo "$name already there"; continue; fi
  dd if="$ZIP" bs=1M skip=$((i * 100)) count=100 status=none |
    ssh $SSH_TARGET "cat > $R/fsc22_parts/$name.tmp && mv $R/fsc22_parts/$name.tmp $R/fsc22_parts/$name"
  echo "$name sent ($((i + 1))/$N)"
done
ssh $SSH_TARGET "cat $R/fsc22_parts/part_* > $R/FSC22.zip.tmp && echo '$WANT  $R/FSC22.zip.tmp' | sha256sum -c - \
  && mv $R/FSC22.zip.tmp $R/FSC22.zip && rm -r $R/fsc22_parts && echo 'FSC22.zip complete and checked'"
