import os
import json
import ast
import re
import base64
import argparse
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

from transformers import set_seed
from openai import OpenAI
from scorer import score_mix_llava
import random
# === API client ===
client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

def load_dataset(data_path):
    with open(data_path, 'r') as f:
        data = json.load(f)
    return data


def get_med_xpert_data():
    MedXpert_json = "../verl/MedicalDataset/MedXpertQA/MM/test.jsonl"
    med_xpert_data = []
    with open(MedXpert_json, 'r', encoding='utf-8') as f:
        for line in f:
            med_xpert_data.append(json.loads(line))
    med_xpert_data_new = []
    for item in med_xpert_data:
        options = []
        for la in ["A","B","C","D","E"]:
            options.append(item['options'][la])
        answer = item['options'][item["label"]]
        # if len(item['images'])>1:
        #     continue
        new_item = {
            "question": item['question'],
            "image": ["images/"+i for i in item['images']],
            "options": options,
            "answer": answer,
            "dataset": "MedXpertMM",
            "subset": item['question_type']
        }
        med_xpert_data_new.append(new_item)
    return med_xpert_data_new

def get_quilt_vqa_data():
    quilt_data = load_dataset("../Visual-RFT/MedicalDataset/Quilt_VQA/quiltvqa_test_w_ans.json")
    options = ['yes','no']
    new_data = []
    for item in quilt_data:
        if item["answer_type"]== "OPEN":
            continue
        answer = item['yes_no_answer']
        new_item = {
            "question": item['question'],
            "image": ["images/"+item['image']],
            "options": options,
            "answer": answer,
            "dataset": "Quilt_VQA",
            "subset": ""
        }
        new_data.append(new_item)
    return new_data


def image_to_base64(image_path):
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

def call_vllm_api(prompt, image_paths):
    QUESTION_TEMPLATE = "{Question}\nOutput the thinking process in <think> </think> and final answer in <answer> </answer> tags. The output answer format should be as follows:\n<think> reasoning process here </think><answer> answer here (just the letter corresponding to the option, do not provide any explanation) </answer>\nPlease strictly follow the format."
    
    image_tag = "<image>" * len(image_paths)
    prompt = QUESTION_TEMPLATE.format(Question=image_tag + re.sub(r"<image>\s*", "", prompt))
    
    image_contents = [
        {
            "type": "image_url",
            "image_url": {"url": image_to_base64(img)},
            "max_pixels": 401408,
        }
        for img in image_paths
    ]
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": image_contents + [{"type": "text", "text": prompt}]}
    ]
    try:
        response = client.chat.completions.create(
            model=client_name,
            messages=messages,
            temperature=0.1,
            top_p=0.001,
            max_tokens=1024
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"<ERROR> {e}"

def build_prompt(da):
    if da['dataset'] == "MedXpertMM":
        return f"{da['question']}"
    
    opt_title = ['A','B','C','D','E','F','G','H','I','J','K']
    if isinstance(da['options'], str):
        da['options'] = ast.literal_eval(da['options'])
        # print(da['options'])
    option_str = '\n'.join(f'{opt}. {ops}' for opt, ops in zip(opt_title, da['options']))
    ##A. Shin splints
    # B. Tennis elbow
    # C. Plantar fascia pathology
    # D. Meniscal tear
    # return f"{da['question']}\n{option_str}\nAnswer with the option's letter from the given choices directly."
    return f"{da['question']}\n{option_str}"

def evaluate_with_api(args):
    with open(args.data_path) as f:
        dataset = json.load(f)
    med_xpert_dst = get_med_xpert_data()  
    quilt_data = get_quilt_vqa_data()  
    dataset +=med_xpert_dst
    dataset+=quilt_data
    print(f"[!] total huatuogptvision eval data: {len(dataset)}")
    new_dataset = []
    skip_item=True
    if args.eval_dataset[0]=="all":
        skip_item=False
    for item in dataset:
        # VQA-RAD_test "SLAKE_test","PMC-VQA_test","MedXpertMM",PathVQA_test","OmniMedVQA","MMMU_Medical_Validation"
        # if item['dataset'] in ["SLAKE_test","VQA-RAD_test","PathVQA_test"]:
        if skip_item and item['dataset'] not in args.eval_dataset:
            continue
        #     pass
        new_dataset.append(item)
    print(f"[!!!] length for eval: {len(new_dataset)}")
    dataset = new_dataset
    ## we will append MedXpert dataset here
    
    image_root = "../verl/MedicalDataset/Medical_Multimodal_Evaluation_Data"
    for i, da in enumerate(dataset):
        da['query'] = build_prompt(da)
        da['test_id'] = i + 1

    def process_single(da):
        image_full_paths = [os.path.join(image_root, img) for img in da['image']]
        for img in image_full_paths:
            assert os.path.exists(img), f"{img} not found"
        response = call_vllm_api(da['query'], image_full_paths)
        if random.random()<0.05:
            print("[!!!]",response)
        ## should match here
        da['ori_output'] = response
        ## for our RL models [while for SFT model it remains concern about instructon following ability]
        match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
        pred_answer = match.group(1).strip() if match else response.strip()
        
        da['model_output'] = pred_answer
        return da

    with ThreadPoolExecutor(max_workers=args.num_threads) as executor:
        results = list(tqdm(executor.map(process_single, dataset), total=len(dataset)))


    # === Evaluate ===
    ## check here
    val_res,results = score_mix_llava(results)
   
   
    # === Save raw outputs ===
    task_name = args.model_name
    out_file = f'./infer_out/{task_name}.json'
    with open(out_file, 'w') as fw:
        json.dump(results, fw, ensure_ascii=False, indent=2)

    print(f'\n✅ Inference completed.\nSaved: {out_file}\nTotal questions: {len(results)}')
   
   
    outstr = json.dumps(val_res, ensure_ascii=False, indent=2)
    print(outstr)

    with open(f'./infer_out/{task_name}_result.json', 'w') as fw:
        json.dump(val_res, fw, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='API-based inference script (no accelerator)')
    parser.add_argument('--data_path', default='../verl/MedicalDataset/Medical_Multimodal_Evaluation_Data/medical_multimodel_evaluation_data.json', type=str)
    parser.add_argument('--client_name', default='qwen2vl', type=str)
    parser.add_argument('--num_threads', default=128, type=int)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--model_name', default='debug', type=str)
    parser.add_argument('--eval_dataset', default=[""], type=str,nargs="+")

    args = parser.parse_args()
    set_seed(args.seed)
    global client_name
    global cur_model_name
    client_name = args.client_name
    cur_model_name = args.model_name
    evaluate_with_api(args)
