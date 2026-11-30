# Accuracy evaluation (vLLM + evalscope)

Full GSM8K (1319 problems) and MATH-500 against a vLLM server, greedy, thinking off.
Run inside the inference container (see `../README.md`). Requires all 8 NPUs free (TP8).

## Quick start

```bash
# untuned Base-w8a8
bash accuracy_eval/eval_pipeline.sh

# with a QuaRot-rotated LoRA adapter (served as "lora-adapter")
LORA=1 LORA_PATH=$PWD/models_ds/<adapter>_quarot bash accuracy_eval/eval_pipeline.sh
```

`eval_pipeline.sh` starts the server, waits for readiness, runs both benchmarks, and
stops the server. Results: `logs/<model>/{gsm8k,math_500}/`. Server logs: `logs/serve_*.log`.
Env overrides: `PORT`, `BATCH_SIZE`, `MAX_MODEL_LEN`, `READY_TIMEOUT`, `LORA`, `LORA_PATH`.

## Files

- `serve_ds_w8a8.sh` / `serve_ds_w8a8_lora.sh` — vLLM server without/with a LoRA adapter.
- `evalscope_direct.sh` — runs the benchmarks against an already-running server.
- `extract_evalscope_outputs_gsm8k.py` + `get_accuracy.py` — GSM8K answer extraction
  and scoring.
- Test data: `../data/gsm8k/no_reasoning/` (`test_no_system.jsonl` is the evalscope input,
  `test_no_system.json` holds the reference answers). MATH-500 is downloaded by evalscope.

## Notes

- Adapters must be QuaRot-rotated before serving on Base-w8a8
  (`../scripts_qlora/rotate_adapter.sh`).
- If `get_accuracy.py` crashes on a malformed numeric answer, rescore with
  `../utils/score_gsm8k_results.py <results.json>`.
