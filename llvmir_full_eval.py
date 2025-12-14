from tqdm import tqdm
import argparse
import requests
import multiprocessing as mp
from functools import partial
import json
import pandas as pd
from datasets import Dataset

API = "http://localhost:8003/v1/chat/completions"

dataset = Dataset.from_pandas(pd.read_parquet("HumanEval-armv8-O0-clang-native.parquet"))

def inference(asm_x86: str) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful coding assistant specialized in converting from x86 assembly to LLVM IR."},
        {"role": "user", "content": f"Convert the following x86 assembly code to LLVM IR:\n```x86asm\n{asm_x86}\n```"},
    ]
    response = requests.post(
        API,
        json={
            "model": "adpretko/x86-to-llvm-o0_epoch3-AMD",
            "messages": messages,
            "max_tokens": 16000,
            "do_sample": False,
        },
        headers={"Content-Type": "application/json"},
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    print(content)
    return content.split("```llvm\n")[-1].split("```")[0]


def process_example(i, manager_dict):
    try:
        example = dataset[i]
        pred = inference(example["x86_content"])
        manager_dict["pred"].append(pred)
        manager_dict["gt"].append(None)              # no ground truth, just placeholder
        manager_dict["input"].append(example["x86_content"])
        manager_dict["ed"].append(None)              # no edit distance
        manager_dict["file"].append(example["filename"]) # change this from bringupbench parquet to filename instead of file_name
        return None
    except KeyboardInterrupt:
        return None
    except Exception as e:
        print(f"Error in file {example['file_name']}: {e}")
        return None


def main():
    print("Running")
    manager = mp.Manager()
    data = manager.dict({
        "pred": manager.list(),
        "gt": manager.list(),
        "input": manager.list(),
        "ed": manager.list(),
        "file": manager.list()
    })

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="Output JSON filename")
    args = parser.parse_args()

    num_processes = 48
    print(f"Using {num_processes} processes")
    pool = mp.Pool(processes=num_processes)

    func = partial(process_example, manager_dict=data)
    for _ in tqdm(pool.imap_unordered(func, range(len(dataset))), total=len(dataset)):
        pass

    pool.close()
    pool.join()

    final_data = {k: list(v) for k, v in data.items()}
    with open(args.out, "w") as f:
        json.dump(final_data, f, indent=4)


if __name__ == "__main__":
    main()

