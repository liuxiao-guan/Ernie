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
base_file = "/root/paddlejob/workspace/env_run/gxl/dataset/"
text_list =[
    "For the current plot, what is the spatially highest labeled tick on the y-axis?\n    * Your final answer should be the tick value on the y-axis that is explicitly written, including the case when y-axis is shared across multiple subplots. When the y-axis is present on both the left and right of the plot, based on the axis at the left. Ignore units or scales that are written separately from the tick, such as units and scales from the axis label or the corner of the plot.",
    "What algorithm shows the highest average caching reward at epoch 0?\n    * Your final answer must be grounded to some text that is explicitly written and relevant to the question in the chart.\n    * If you need to answer multiple terms, separate them with commas.\n    * Unless specified in the question (such as answering with a letter), you are required to answer the full names of subplots and/or labels by default.\n",
    "What is the highest q value where cooperation level is consistently near 0 across the entire p range in subplot (a)?\n    * Your final answer must be grounded to a number that is exlicitly written and relevant to the question in the chart, even if it's an approximate value.\n    * You are allowed to extract numbers within some text when needed.\n    ",
    "How many times does the \"photoreceptor Vp or Lp\" peak before entering the \"very dark\" phase?\n    * Your final answer must be an exact intege",
    "For the current plot, what are the names of the labels in the legend?\n    * You should write down the labels from top to bottom, then from left to right and separate the labels with commas. Your final answer should account for only labels relevant to the plot in the legend, even if the legend is located outside the plot.\n    * If the plot does not have a legend or no legend is not considered relevant to this plot, answer \"Not Applicable\".",
    "How many outliers that are >300 away from the fitted line are there for the subplot related to ISM and C2SX?\n    * Your final answer must be an exact integer.",
    "For the current plot, what is its title?\n    * Your final answer should be the most relevant title of the plot that is explicitly written.\n    * If the plot does not have an explicit title or contains only a letter, answer 'Not Applicable'.\n",
    "For the subplot at row 2 and column 5, how many lines are there?\n    * Your final answer should be the number of lines in the plot. Ignore grid lines, tick marks, and any vertical or horizontal auxiliary lines.\n    * If the plot does not contain any lines or is not considered a line plot, answer \"Not Applicable\".",
    "What is the layout of the subplots?\n    * Your final answer should follow \"n by m\" format, where n is the number of rows and m is the number of columns.\n    * If the plot does not contain subplots, answer \"1 by 1\".",
    "For the subplot at row 3 and column 1, what is the rightmost labeled tick on the x-axis?\n    * Your final answer should be the tick value on the x-axis that is explicitly written, including the case when x-axis is shared across multiple subplots. When the x-axis is present on both the top and bottom of the plot, answer based on the axis at the bottom. Ignore units or scales that are written separately from the tick, such as units and scales from the axis label or the corner of the plot.",
    "For the subplot at row 1 and column 2, do any lines intersect?\n    * Your final answer should be \"Yes\" if any lines intersect, and \"No\" otherwise. Ignore grid lines, tick marks, and any vertical or horizontal auxiliary lines.\n    * If the plot does not contain any lines or is not considered a line plot, answer \"Not Applicable\".",
    "For the subplot at row 3 and column 3, what is the spatially lowest labeled tick on the y-axis?\n    * Your final answer should be the tick value on the y-axis that is explicitly written, including the case when y-axis is shared across multiple subplots. When the y-axis is present on both the left and right of the plot, based on the axis at the left. Ignore units or scales that are written separately from the tick, such as units and scales from the axis label or the corner of the plot.",
    "For the subplot at row 5 and column 2, what is the general trend of data from left to right?\n    * Your final answer should be within a few words, such as \"increases\", \"increases then stabilizes\".",
]
# 提取所有 .jpg 文件，并按照数字排序
jpg_files = sorted(
    [f for f in os.listdir(base_file) if f.endswith(".jpg")],
    key=lambda x: int(os.path.splitext(x)[0])  # 提取数字部分用于排序
)
# image_path = [""]
for index, image in tqdm(enumerate(jpg_files), total=len(jpg_files), unit="items"):
    if image != "1261.jpg":
        continue
    print(image)
    print(text_list[index])
    full_path = base_file + image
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
                {"type": "text", "text": f"{text_list[index]}"},
            ]},
        ],
        stream=True,
    )
    print(10*"*"+"answer"+10*"*")
    for chunk in response:
        if chunk.choices[0].delta:
            print(chunk.choices[0].delta.content, end='')
    print('\n')