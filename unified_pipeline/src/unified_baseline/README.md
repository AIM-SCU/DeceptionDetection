Structured JSON generation and judging now share a runtime extraction path that strips `<think>...</think>` traces, skips non-JSON prefixes, and only accepts complete balanced JSON objects.

For Qwen-family local backends, structured-output chat rendering explicitly requests `enable_thinking=False` when the tokenizer chat template supports that control.

`generation/generated_*_clean.csv` should now contain only extracted review text on successful parses; raw mixed reasoning or JSON blobs remain preserved only in raw/debug fields and explicit parse-failure rows stay blank in the clean `text` field.
