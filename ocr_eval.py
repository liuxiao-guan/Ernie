import enum
import json
from multiprocessing.connection import answer_challenge
import os
from click import progressbar
import openai
import base64

from tqdm import tqdm

# 构建本地图像的 base64 编码
def encode_image(image_path):
    with open(image_path, "rb") as f:
        image_bytes = f.read()
        base64_bytes = base64.b64encode(image_bytes)
        base64_string = base64_bytes.decode("utf-8")
        return f"data:image/jpeg;base64,{base64_string}"  # 或 image/png 取决于图像类型
# 模型推理函数
def call_model(image_path, question):
    host = "0.0.0.0"
    port = "8180"
    client = openai.Client(base_url=f"http://{host}:{port}/v1", api_key="null")
    full_path = f"/root/paddlejob/workspace/env_run/jll/baidu/datas/OCRBench_v2/{image_path}"
    image_data = encode_image(full_path)
    
    response = client.chat.completions.create(
        model="null",
        messages=[
            {"role": "user", "content": [
                # {"type": "image_url", "image_url": {"url": f"/root/paddlejob/workspace/env_run/jll/baidu/datas/OCRBench_v2/{image_path}"}},
                {"type": "image_url", "image_url": {"url": image_data}},
                {"type": "text", "text": f"{question}"},
            ]},
        ],
        stream=True,
    )
    answer =""
    i =0
    for chunk in response:
        if chunk.choices[0].delta:
            answer += chunk.choices[0].delta.content
            # print(chunk.choices[0].delta.content, end='')
    # print(answer)
    print('\n')
    return answer
if __name__ == "__main__":
    
    # 1. 读取原始 JSON 文件
    with open("/root/paddlejob/workspace/env_run/jll/baidu/datas/OCRBench_v2/OCRBench_v2.json", "r") as f:
        data = json.load(f)

    # 2. 遍历每一项，添加 "predict" 字段
    for idx, item in tqdm(enumerate(data), total=len(data), unit="items"):
        # if idx >2:
        #     break
        image_path = item["image_path"]
        question = item["question"]
        
        # 模型推理
        prediction = call_model(image_path, question)
        # print(prediction)
        # 加入预测结果
        item["predict"] = prediction

    # 3. 保存新的 JSON 文件
    with open(os.path.join("/root/paddlejob/workspace/env_run/gxl/Ernie/MultimodalOCR/OCRBench_v2/pred_folder","Ernie_ocrbench.json"), "w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)