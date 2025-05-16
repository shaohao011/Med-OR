# 文件路径：your_project/reward_functions/accuracy_reward.py

import re
from datetime import datetime
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu
# from math_verify import parse, verify  # 假设你有一个符号验证模块
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

def format_reward(predict_str):
    """Reward function that checks if the completion has a specific format."""
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    match = re.fullmatch(pattern, predict_str, re.DOTALL) 
    return 1.0 if match else 0.0 

def preprocess(text: str):
    return str(text).lower().replace(".", " .").split(" ")


def compute_metrics(pred, gt):
    pred_tokens = preprocess(pred)
    gt_tokens = preprocess(gt)

    # BLEU-1（unigram precision）
    bleu1 = sentence_bleu(
        [gt_tokens], pred_tokens, weights=(1, 0, 0, 0)
    )

    # ROUGE-1 和 ROUGE-L
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    scores = scorer.score(gt, pred)

    rouge1_f = scores["rouge1"].fmeasure
    rougeL_f = scores["rougeL"].fmeasure

    return {
        "BLEU-1": round(bleu1, 4),
        "ROUGE-1": round(rouge1_f, 4),
        "ROUGE-L": round(rougeL_f, 4),
    }


def accuracy_reward_close(solution_str, ground_truth):

    content = solution_str
    reward = 0.0

    if reward == 0.0:
        try:
            # 提取 <answer> 标签内的答案
            gt = ground_truth.replace(" ", "").replace("_", "").lower()

            pred = re.search(r"<answer>(.*?)</answer>", content)
            pred = pred.group(1).strip()
            pred = pred.replace(" ", "").replace("_", "").lower()

            if gt == pred:
                reward = 1.0
        except Exception:
            pass
    return reward


def accuracy_reward_open(bert_model, solution_str, ground_truth):
    # 解包
    alpha = 0.3
    beta = 0.5
    
    gt = ground_truth.strip()

    pred = re.search(r"<answer>(.*?)</answer>", solution_str)
    pred = pred.group(1).strip() if pred else solution_str.strip()

    # 1) BERTScore
    pred_list = [pred]
    gt_list = [gt]
    pred_list = [re.sub(r' +', ' ', str(test)) for test in pred_list]
    gt_list = [re.sub(r' +', ' ', str(test)) for test in gt_list]
    
    # bert_f1 = bert_model.score(pred_list, gt_list)[2]
    # bert_f1 = [x.item() for x in bert_f1][0]
    bert_f1 = 0.0

    # 2) NLP 传统指标
    metrics = compute_metrics(pred_list[0], gt_list[0])
    bleu1 = metrics["BLEU-1"]
    rouge1 = metrics["ROUGE-1"]
    rougeL = metrics["ROUGE-L"]

    # 加权组合
    # combined = alpha * bert_f1 + (1-alpha) * (bleu1 + rouge1)
    combined = alpha * float(bert_f1) + (1 - alpha) * (float(bleu1) + float(rouge1))

    # 缩放到 [0, 2]
    return combined


# 为 RewardManager 提供统一接口
def my_compute_score(bert_model,data_source, solution_str, ground_truth, extra_info=None):
    """
    根据 extra_info 中的 answer_type 决定调用 open/close
    """
    atype = extra_info.get("answer_type", ["CLOSED"]).upper()
    # print(atype)
    if atype == "CLOSED":
        acc_reward =  accuracy_reward_close(solution_str, ground_truth)
    else:
        acc_reward = accuracy_reward_open(bert_model, solution_str, ground_truth)

    return 0.8 * acc_reward + 0.2 * format_reward(solution_str)