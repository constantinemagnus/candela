#!/bin/sh
set -eu

# Arch ships the source metadata with HEIC enabled. Local and AppImage
# builds use Cargo's default decoders and must advertise only those types.
source_dir=$(dirname "$0")
app_id=io.github.constantinemagnus.candela
desktop=$1/$app_id.desktop
metainfo=$2/$app_id.metainfo.xml
install -Dm644 "$source_dir/$app_id.desktop" "$desktop"
install -Dm644 "$source_dir/$app_id.metainfo.xml" "$metainfo"
sed -i 's|image/heic;||g; s|image/heif;||g; s|HEIC;||g; s|HEIF;||g' "$desktop"
sed -i '/<mediatype>image\/hei[cf]<\/mediatype>/d; s/AVIF\/AVIS, optional/AVIF\/AVIS,/; s|HEIC/HEIF, ||; s/across 16 image formats/across 15 image formats/' "$metainfo"
