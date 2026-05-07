#!/bin/bash
# 并发翻译 PDF 脚本
# 用法: ./translate_pdfs.sh "pdf1.pdf" "pdf2.pdf" ...

set -e
cd "$(dirname "$0")/paper"
source ../.pdf2zh_venv/bin/activate

mkdir -p ../paper_logs

PIDS=()
for pdf in "$@"; do
    base="${pdf%.pdf}"
    if [ -f "${base}-zh.pdf" ]; then
        echo "[SKIP] ${base}-zh.pdf 已存在"
        continue
    fi
    echo "[START] $pdf"
    pdf2zh "$pdf" --service google --lang-out zh-CN --thread 4 \
        > "../paper_logs/${base}.log" 2>&1 &
    PIDS+=($!)
done

# 等待所有后台任务
FAIL=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        FAIL=$((FAIL+1))
    fi
done

echo ""
echo "===== 本批次完成 ====="
echo "成功: $((${#PIDS[@]} - FAIL)) / ${#PIDS[@]}"
ls -lah *-zh.pdf 2>/dev/null | tail -20
