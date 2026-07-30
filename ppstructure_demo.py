from inference import PPStructureV3

pipeline = PPStructureV3(
    use_formula_recognition=False,
)

# pipeline = PPStructureV3(device="gpu") # 通过 device 指定模型推理时使用 GPU
output = pipeline.predict("./ScreenShot_2026-06-24_075259_996.png")
for res in output:
    res.print() ## 打印预测的结构化输出
    res.save_to_json(save_path="output") ## 保存当前图像的结构化json结果
    res.save_to_markdown(save_path="output") ## 保存当前图像的markdown格式的结果
    res.save_to_word(save_path="output") ## 保存当前图像的Word格式的结果
