#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
TESTCASE_DIR="$REPO_ROOT/testcase"
FOLDER_URL="https://drive.google.com/drive/folders/1F_RahQIT6tuCRNcDl9DlWDhvaqT2ju2c"
CASES=(01 02 03)
EXPECTED_SIZES=(67108864 134217728 67108864)

if ! command -v gdown >/dev/null 2>&1; then
    echo "gdown is required. Install it with: python3 -m pip install --user gdown" >&2
    exit 1
fi

mkdir -p "$TESTCASE_DIR"

if [[ ! -f "$TESTCASE_DIR/01.DAT" || ! -f "$TESTCASE_DIR/02.DAT" || ! -f "$TESTCASE_DIR/03.DAT" ]]; then
    gdown --folder "$FOLDER_URL" -O "$TESTCASE_DIR/"
fi

for i in "${!CASES[@]}"; do
    case_id="${CASES[$i]}"
    data_file="$TESTCASE_DIR/$case_id.DAT"
    compressed_file="$data_file.bz2"

    if [[ ! -f "$data_file" ]]; then
        if [[ ! -f "$compressed_file" ]]; then
            nested_file="$(find "$TESTCASE_DIR" -mindepth 2 -type f -name "$case_id.DAT.bz2" -print -quit)"
            if [[ -n "$nested_file" ]]; then
                mv -- "$nested_file" "$compressed_file"
            fi
        fi

        if [[ ! -f "$compressed_file" ]]; then
            echo "Missing $case_id.DAT.bz2 in the downloaded files." >&2
            exit 1
        fi

        bunzip2 -k -- "$compressed_file"
    fi

    actual_size="$(stat -c '%s' "$data_file")"
    expected_size="${EXPECTED_SIZES[$i]}"
    if [[ "$actual_size" -ne "$expected_size" ]]; then
        echo "$data_file has $actual_size bytes; expected $expected_size." >&2
        exit 1
    fi

    printf 'Verified %s (%s bytes)\n' "$data_file" "$actual_size"
done

echo "RF data for Cases 01-03 is ready. Parameter and truth files must be obtained separately."
