# Source only in a disposable directory, before requesting a VM.
set -euo pipefail
[[ -d $TMPDIR && $PWD == "$TMPDIR" && $PWD == */servo-unified-relay.???????? ]]
(cd "$parent/player-final" && sha256sum -c --quiet SHA256SUMS)
(cd "$CONTROL" && sha256sum -c --quiet SHA256SUMS)
mkdir -p payload/{bin,control/assets,control/outcome-v1,model/assets,model/outcome-v1}
install -m755 "$parent/player-final/belief-search" payload/bin/
install -m644 "$CONTROL/bin/libpatchwork_replay_converter.so" payload/bin/
install -m644 "$CONTROL"/{control,evaluation-protocol,family-decks,base-model}.json payload/control/
install -m644 "$CONTROL"/assets/{bank.json,encoder.json,manifest.json,semantics.json,tables.json,weights.f32} payload/control/assets/
install -m644 "$CONTROL"/outcome-v1/{board,protocol,sampled,visible}.json payload/control/outcome-v1/
install -m644 "$out"/imitation/model/outcome-v1/{board,visible}.json payload/model/outcome-v1/
install -m644 "$out"/imitation/model/assets/{encoder,semantics,tables}.json payload/model/assets/
install -m644 "$here"/{shards,repack}.py payload/
(cd payload
 find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
 sha256sum --quiet -c SHA256SUMS
 export LD_LIBRARY_PATH=$PWD/bin
 bin/belief-search verify-engine
 bin/belief-search verify-control "$PWD/control"
 tar --owner=0 --group=0 --numeric-owner --sort=name --mtime=@0 -cf - bin control model shards.py repack.py SHA256SUMS | gzip -1n > ../upload.gz)
sha256sum upload.gz
