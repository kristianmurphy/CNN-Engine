import torch
import torch.onnx
from ModelArchitecture import TransformerVideoPredictor  # Import your model class

# Initialize your trained model (make sure it's in eval mode)
model = TransformerVideoPredictor().cuda()
model.load_state_dict(torch.load("C:\\Users\\krist\\Documents\\GitHub\\CNN-Engine\\TrainedModels\\transformer_video_predictor2.pth"))
model.eval()

# Create dummy inputs for tracing (use the same input shape as your training data)
video_seq = torch.randn(1, 30, 3, 640, 360).cuda()  # 30 frames in sequence
wasd_seq = torch.randn(1, 30, 4).cuda()  # WASD inputs for each frame

# Export the model to ONNX format
onnx_path = "C:\\Users\\krist\\Documents\\GitHub\\CNN-Engine\\TrainedModels\\transformer_video_predictor2.onnx"
torch.onnx.export(model, (video_seq, wasd_seq), onnx_path, 
                  input_names=["video_input", "wasd_input"], 
                  output_names=["output"], 
                  opset_version=14,
                  do_constant_folding=True,
                  export_params=True,
                  convert_attribute=True,
                  dynamic_axes={
                    "video_seq": {0: "batch_size", 1: "sequence_length"},  # Dynamic batch size
                    "wasd_seq": {0: "batch_size", 1: "sequence_length"},  # Dynamic batch size
                    "output": {0: "batch_size", 1: "sequence_length"}  # Dynamic batch size for output
                  },
                  use_external_data_format=True
                  )  # Ensure the ONNX opset is compatible with TensorRT

# To convert ONNX model to TensorRT, use the following in cmd line:
# cd C:\Users\krist\Documents\GitHub\CNN-Engine\TrainedModels
# trtexec --onnx=transformer_video_predictor2.onnx --saveEngine=transformer_video_predictor2.trt --fp16
