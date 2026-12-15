# Run from the Employee Attrition project directory after copying auth.py and requirements_arcface.txt
# Use Python 3.11 (64-bit).
py -3.11 -m venv .venv_arcface
.\.venv_arcface\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements_arcface.txt
python -c "import cv2, mediapipe, insightface, onnxruntime; print('OpenCV',cv2.__version__); print('MediaPipe',mediapipe.__version__); print('ONNX Runtime',onnxruntime.__version__); print('ArcFace dependencies OK')"
