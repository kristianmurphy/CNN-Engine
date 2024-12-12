import onnx
onnx_model = onnx.load('C:\\Users\\krist\\Documents\\GitHub\\CNN-Engine\\TrainedModels\\transformer_video_predictor2.onnx')
onnx.checker.check_model(onnx_model)  # This will raise an error if the model is invalid
print("ONNX model is valid")

with open("C:\\Users\\krist\\Documents\\GitHub\\CNN-Engine\\TrainedModels\\transformer_video_predictor2.trt", "rb") as f:
    engine_data = f.read()