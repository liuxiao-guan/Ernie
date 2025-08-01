import os
import openai
from tqdm import tqdm
import base64
host = "0.0.0.0"
port = "8180"
client = openai.Client(base_url=f"http://{host}:{port}/v1", api_key="null")
# 构建本地图像的 base64 编码
def encode_image(image_path):
    with open(image_path, "rb") as f:
        image_bytes = f.read()
        base64_bytes = base64.b64encode(image_bytes)
        base64_string = base64_bytes.decode("utf-8")
        return f"data:image/jpeg;base64,{base64_string}"  # 或 image/png 取决于图像类型


# 提取所有 .jpg 文件，并按照数字排序
# jpg_files = sorted(
#     [f for f in os.listdir(base_file) if f.endswith(".jpg")],
#     key=lambda x: int(os.path.splitext(x)[0])  # 提取数字部分用于排序
# )
# image_path = [""]

    
base_file = "/root/paddlejob/workspace/env_run/jll/baidu/datas/OCRBench_v2/"
full_path = base_file + "EN_part/MathVision/1211.jpg"
text = "Please use the information from the provided image to directly answer the mathematical question described in the image."
image_data = encode_image(full_path)
# # "EN_part/kie_poie/UK_439.jpg"
# image_path = "EN_part/kie_sroie/X51007579714.jpg"
# full_path = f"/root/paddlejob/workspace/env_run/gxl/dataset/36.jpg"
# text = "For the current plot, what is the spatially highest labeled tick on the y-axis?\n    * Your final answer should be the tick value on the y-axis that is explicitly written, including the case when y-axis is shared across multiple subplots. When the y-axis is present on both the left and right of the plot, based on the axis at the left. Ignore units or scales that are written separately from the tick, such as units and scales from the axis label or the corner of the plot."
response = client.chat.completions.create(
    model="null",
    messages=[
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_data}},
            {"type": "text", "text": f"{text}"},
        ]},
    ],
    stream=True,
)
print(10*"*"+"answer"+10*"*")
for chunk in response:
    if chunk.choices[0].delta:
        print(chunk.choices[0].delta.content, end='')
print('\n')