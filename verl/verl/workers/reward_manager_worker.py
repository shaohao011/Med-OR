import torch
from verl.trainer.ppo.reward import load_reward_manager

class RewardManagerWorker:
    def __init__(self, config, tokenizer):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.reward_fn = load_reward_manager(
            config,
            tokenizer,
            num_examine=1,
            **config.reward_model.get("reward_kwargs", {})
        )

    def compute_reward(self, *args, **kwargs):
        return self.reward_fn(*args, **kwargs)