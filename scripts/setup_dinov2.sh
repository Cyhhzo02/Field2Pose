#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
destination="$root/third_party/dinov2"
revision=e1277af2ba9496fbadf7aec6eba56e8d882d1e35
if [[ -f "$destination/hubconf.py" ]]; then
    exit 0
fi
mkdir -p "$root/third_party"
temporary="$(mktemp -d "$root/third_party/.dinov2.XXXXXXXX")"
trap 'rm -rf -- "$temporary"' EXIT
curl -fLsS "https://codeload.github.com/facebookresearch/dinov2/tar.gz/$revision" -o "$temporary/source.tar.gz"
tar -xf "$temporary/source.tar.gz" -C "$temporary"
test -f "$temporary/dinov2-$revision/hubconf.py"
mv -T "$temporary/dinov2-$revision" "$destination"
