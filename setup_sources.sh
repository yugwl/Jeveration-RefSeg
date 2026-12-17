#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

checkout_source() {
    local folder="$1" url="$2" revision="$3"
    if [[ -e "$folder" ]]; then
        if [[ -d "$folder/.git" && "$(git -C "$folder" rev-parse HEAD)" == "$revision" ]]; then
            return
        fi
        echo "Existing $folder does not match $revision" >&2
        exit 1
    fi
    local staging
    staging=$(mktemp -d "./.${folder}.XXXXXXXX")
    git -C "$staging" init --quiet
    git -C "$staging" fetch --depth=1 "$url" "$revision"
    git -C "$staging" checkout --quiet --detach "$revision"
    mv -T "$staging" "$folder"
}

checkout_source upstream https://github.com/Carol-lyh/Jeveration.git cf74be36efe522bdf49adc3326fe233190731812
checkout_source tatitok https://github.com/bytedance/1d-tokenizer.git 942a96fbdd873780179d1b78d5462911528bf8c8
