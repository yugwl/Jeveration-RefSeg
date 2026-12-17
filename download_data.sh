#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
hub="${HF_ENDPOINT:-https://huggingface.co}"
sa2va="$hub/datasets/Dense-World/Sa2VA-Training/resolve/f949c9117c71e5f5c2b84c39301125895024a331"
clef="$hub/datasets/JPShi/Refclef/resolve/abd1f982987af77766cb08319f64ba51186ce391"
dest=data/refer_seg
mkdir -p data/archives "$dest/images"

download() {
    local name="$1" url="$2" size="$3"
    local file="data/archives/$name"
    if [[ ! -f "$file" ]]; then
        curl --fail --location --retry 5 --continue-at - --output "$file.part" "$url"
        if [[ "$(wc -c < "$file.part")" -ne "$size" ]]; then
            echo "Incomplete download of $name" >&2
            exit 1
        fi
        mv "$file.part" "$file"
    fi
    if [[ "$(wc -c < "$file")" -ne "$size" ]]; then
        echo "Check the existing archive $file" >&2
        exit 1
    fi
}

extract_coco() {
    local name="$1" zip="$2" partition="$3"
    mkdir -p "$dest/$name"
    unzip -qn -j "data/archives/$zip" "ref_seg/$name/instances.json" \
        "ref_seg/$name/refs($partition).p" -d "$dest/$name"
}

download json_refcoco.zip https://raw.githubusercontent.com/HKUST-LongGroup/STAMP/main/train/json_files/json_refcoco.zip 37867657
download refclef.zip "$clef/refclef.zip" 38826957
download saiapr_tc-12.zip "$clef/saiapr_tc-12.zip" 2751748544
download ref_seg_coco.zip "$sa2va/ref_seg_coco.zip" 13478596888
download ref_seg_coco_plus.zip "$sa2va/ref_seg_coco_plus.zip" 13470381669
download ref_seg_coco_g.zip "$sa2va/ref_seg_coco_g.zip" 13481480740

sha256sum -c <<'SUMS'
eeeea48db3ccb2009f01655e87a6351f2a6697ace3421eef1c8aa7bd6f043ee4  data/archives/json_refcoco.zip
84dcead92d891e84f048801f61aa674e5f55c31c31961ea6e2013e5afcdd8fe7  data/archives/refclef.zip
SUMS

extract_coco refcoco ref_seg_coco.zip unc
extract_coco refcoco+ ref_seg_coco_plus.zip unc
extract_coco refcocog ref_seg_coco_g.zip umd
unzip -qn data/archives/refclef.zip -d "$dest"
unzip -qn data/archives/saiapr_tc-12.zip 'saiapr_tc-12/*/images/*.jpg' -d "$dest/images"
mkdir -p "$dest/images/coco_2014/train2014"
unzip -qn -j data/archives/ref_seg_coco.zip 'ref_seg/refcoco/coco2014/train2014/*.jpg' \
    -d "$dest/images/coco_2014/train2014"
