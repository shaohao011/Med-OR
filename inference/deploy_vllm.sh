conda init
conda activate verl
source activate verl

ray stop --force || true
MODEL_PATH="./llms/Qwen2.5-VL-3B-Instruct"
python -m vllm.entrypoints.openai.api_server --model $MODEL_PATH --served-model-name model_name --dtype bfloat16 --port 8000 --tensor-parallel-size 4