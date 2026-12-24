# Convert a small language model for the RK3588 NPU

Runs Rockchip's RKLLM-Toolkit 2.0.0 on a GitHub runner and stores the result as a short-lived workflow artifact.
Only scripts live here. The model ([XHToken/Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B), Apache-2.0)
and the toolkit ([airockchip/rknn-llm](https://github.com/airockchip/rknn-llm)) are downloaded during the run.
The calibration dialogues in `calib.py` are invented.
