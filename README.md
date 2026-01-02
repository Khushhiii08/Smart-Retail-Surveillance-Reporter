# Smart Retail Surveillance Reporter (SRSR)

SRSR is an AI-powered system designed to monitor retail stores in real-time, providing insights into customer behavior and product interactions. Using computer vision and deep learning, the system tracks actions like "picked up", "replaced", and "ignored" for better merchandising and sales strategies.

## Features
- Real-time detection of customer-product interactions using YOLOv8
- Supports webcam, video files, and live CCTV streams
- Action classification (picked up, put back, selected)
- Stores product-customer interaction in csv file
- Analysizes the interaction and provides insight using KNN and Association

## Technologies Used
- Python, OpenCV
- YOLO11 (Object Detection)
- BoT-SORT (tracking)
- Streamlit (Web Interface and UI)

## Installation
```bash
git clone https://github.com/khushhiii08/Smart-Retail-Surveillance-Reporter.git
```
#Usage
```bash
python app.py
```
## Contribution
Contributions are welcome! Please follow the standard GitHub PR workflow.

## License
MIT License
