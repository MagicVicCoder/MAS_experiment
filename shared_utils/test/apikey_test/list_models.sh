#!/usr/bin/env bash

set -euo pipefail

# 第一个参数可以指定输出文件。
OUTPUT_FILE="${1:-models.txt}"
OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.openai.com/v1}"
# 默认使用服务器 127.0.0.1:7890 上的 HTTP 代理。
# 显式设置 OPENAI_PROXY_URL="" 可以禁用代理。
OPENAI_PROXY_URL="${OPENAI_PROXY_URL-http://127.0.0.1:7890}"
MODELS_URL="${OPENAI_BASE_URL%/}/models"
TEMP_FILE="$(mktemp)"

cleanup() {
    unset OPENAI_API_KEY
    rm -f "$TEMP_FILE"
}
trap cleanup EXIT

for command_name in curl jq; do
    if ! command -v "$command_name" >/dev/null 2>&1; then
        echo "错误：未安装 $command_name" >&2
        exit 1
    fi
done

PROXY_ARGS=()
if [[ -n "$OPENAI_PROXY_URL" ]]; then
    PROXY_ARGS=(--proxy "$OPENAI_PROXY_URL")
    echo "使用代理：$OPENAI_PROXY_URL"
else
    echo "未使用代理"
fi

IFS= read -rsp "请输入 OpenAI API Key: " OPENAI_API_KEY
echo

if [[ -z "$OPENAI_API_KEY" ]]; then
    echo "错误：API Key 不能为空" >&2
    exit 1
fi

echo "正在查询可用模型……"

CURL_STATUS=0
HTTP_CODE="$(
    printf 'header = "Authorization: Bearer %s"\n' "$OPENAI_API_KEY" |
        curl --config - \
            -sS \
            --connect-timeout 10 \
            --max-time 60 \
            --retry 3 \
            --retry-delay 1 \
            --retry-all-errors \
            "${PROXY_ARGS[@]}" \
            -o "$TEMP_FILE" \
            -w "%{http_code}" \
            "$MODELS_URL"
)" || CURL_STATUS=$?

if [[ "$CURL_STATUS" -ne 0 ]]; then
    echo "请求失败：curl 退出码 $CURL_STATUS" >&2
    if [[ -n "$OPENAI_PROXY_URL" ]]; then
        echo "请确认代理 $OPENAI_PROXY_URL 正在监听，并且 SSH RemoteForward 隧道仍然存活。" >&2
    fi
    exit 1
fi

if [[ "$HTTP_CODE" != "200" ]]; then
    echo "请求失败，HTTP 状态码：$HTTP_CODE" >&2
    ERROR_MESSAGE="$(jq -r '.error.message // empty' "$TEMP_FILE" 2>/dev/null || true)"
    if [[ -n "$ERROR_MESSAGE" ]]; then
        echo "错误信息：$ERROR_MESSAGE" >&2
    else
        cat "$TEMP_FILE" >&2
    fi
    exit 1
fi

if ! jq -e '.data | type == "array"' "$TEMP_FILE" >/dev/null 2>&1; then
    echo "错误：响应中缺少模型列表 data。" >&2
    exit 1
fi

jq -r '.data[]?.id // empty' "$TEMP_FILE" | sort -u > "$OUTPUT_FILE"

MODEL_COUNT="$(wc -l < "$OUTPUT_FILE" | tr -d ' ')"
echo "完成：找到 $MODEL_COUNT 个可用模型"
echo "模型名称已保存到：$OUTPUT_FILE"
