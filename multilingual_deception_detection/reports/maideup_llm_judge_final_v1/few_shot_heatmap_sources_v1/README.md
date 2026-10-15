# MAIDE-UP Few-Shot Heatmap Sources v1

Status: **PASS**

This is the deterministic, audited source package for the canonical single-judge few-shot heatmaps. It contains standalone FS_BINARY and FS_CONFIDENCE results only. No inference, zero-shot comparison, production-output mutation, scientific interpretation, or slide generation was performed.

`AI GENERATED` is the positive class. Terminal `model_invalid` outcomes are excluded from metric denominators and retained in total/coverage accounting. Seen and LOGO presentation summaries are arithmetic means of exact cell-level F1 values; pooled relationship F1 is reported separately for validation. Cross matrices use canonical Seen cells on the diagonal and canonical Cross cells off the diagonal.

Display order is Chinese, English, French, German, Italian, Korean, Romanian, Russian, Spanish, Turkish and Aya, Cmd-R, Gemma, Llama, Mini, Pangea, Phi-4, Qwen.

F1 bins use these exact boundaries: `F1 < .25`; `.25 <= F1 < .50`; `.50 <= F1 < .70`; `.70 <= F1 < .85`; `.85 <= F1 < .95`; `F1 >= .95`.
