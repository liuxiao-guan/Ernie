import os
import json
from tqdm import tqdm
import openai  
import base64
import logging
import time

# 日志设置（可选）
logging.basicConfig(level=logging.INFO)
TEMP_FILE = "/root/paddlejob/workspace/env_run/gxl/Ernie/MultimodalOCR/OCRBench_v2/pred_folder/temp_result.json"
FINAL_FILE = "/root/paddlejob/workspace/env_run/gxl/Ernie/MultimodalOCR/OCRBench_v2/pred_folder/Ernie_ocrbench.json"

# 构建本地图像的 base64 编码
def encode_image(image_path):
    with open(image_path, "rb") as f:
        image_bytes = f.read()
        base64_bytes = base64.b64encode(image_bytes)
        base64_string = base64_bytes.decode("utf-8")
        return f"data:image/jpeg;base64,{base64_string}"  # 或 image/png 取决于图像类型
# 模型推理函数
def call_model(client, image_path, question, max_retries):
    full_path = f"/root/paddlejob/workspace/env_run/jll/baidu/datas/OCRBench_v2/{image_path}"
    image_data = encode_image(full_path)
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="null",
                messages=[
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": image_data}},
                        {"type": "text", "text": f"{question}"},
                    ]},
                ],
                stream=True,
            )
            answer = ""
            for chunk in response:
                if (
                    chunk and
                    getattr(chunk, "choices", None) and
                    getattr(chunk.choices[0], "delta", None) and
                    getattr(chunk.choices[0].delta, "content", None)
                ):
                    answer += chunk.choices[0].delta.content

            if answer:
                return answer
            else:
                raise ValueError("Empty answer received.")

        except Exception as e:
            logging.warning(f"[{attempt+1}/{max_retries}] Failed on {image_path} | Q: {question} | Error: {e}")
            time.sleep(1)  # 等待1秒再重试
    return answer

if __name__ == "__main__":
    # 初始化 client
    host = "0.0.0.0"
    port = "8180"
    client = openai.Client(base_url=f"http://{host}:{port}/v1", api_key="null")

    # 读取原始数据
    with open("/root/paddlejob/workspace/env_run/jll/baidu/datas/OCRBench_v2/OCRBench_v2.json", "r") as f:
        data = json.load(f)

    # 尝试读取已有的临时结果
    if os.path.exists(TEMP_FILE):
        with open(TEMP_FILE, "r") as f:
            cached_data = json.load(f)
        done_set = set((item["image_path"], item["question"]) for item in cached_data)
    else:
        cached_data = []
        done_set = set()

    # 遍历数据
    for idx, item in tqdm(enumerate(data), total=len(data), unit="items"):
        key = (item["image_path"], item["question"])
        if key in done_set:
            continue  # 已处理，跳过

        prediction = call_model(client, item["image_path"], item["question"],3)
        item["predict"] = prediction

        cached_data.append(item)
        done_set.add(key)

        # 每处理一个就存一次
        with open(TEMP_FILE, "w") as f:
            json.dump(cached_data, f, indent=4, ensure_ascii=False)

    # 最后保存为正式结果
    with open(FINAL_FILE, "w") as f:
        json.dump(cached_data, f, indent=4, ensure_ascii=False)
