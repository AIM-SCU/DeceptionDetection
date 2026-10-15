# Zero-shot serialization protocol v2

Protocol v2 preserves the complete model-visible inference defined by v1. Prompt bytes, review rendering, messages, model snapshots, chat templates, decoding, EOS behavior, schemas, label semantics, confidence semantics, canary inputs, raw attempts, and scientific `call_id` values are unchanged.

The sole scientific-analysis delta is downstream serialization acceptance. In addition to a complete bare JSON object, v2 accepts a complete response of the exact form `b"```json\n" + INNER_JSON_UTF8 + b"\n```"`. The fixed outer wrapper is removed losslessly, then the unchanged v1 strict schema parser validates the entire inner text. No embedded-object search, repair, normalization, coercion, or semantic transformation is permitted.

The v1 canary exposed this compatibility issue: all 77 invalid Gemma/Phi responses used that one exact wrapper around otherwise schema-valid JSON. The decision used only qualification inputs outside the scored primary population and no classification-performance measurement.

Inference identity remains the original `call_id`, because no model-visible input or generation setting changed. Reprocessing receives a separate parsing-artifact identity bound to the source attempt, raw-output hash, serialization-contract hash, and parser-contract hash.

The v2 reconciler also corrects a reporting defect in the v1 aggregate reconciler. Empty `native_chat_metadata` is legitimate for the four legacy passthrough adapters; their frozen registry/template identity is established before inference. Specialized adapters must still persist and match their expected runtime template interface.
