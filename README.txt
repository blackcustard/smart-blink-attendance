Smart Blink-Based Attendance System
Author: Karman Singh
Class: D2411 G1

---------------------------------------------------------
PROJECT OVERVIEW
---------------------------------------------------------
This project is a lightweight computer vision system that
marks attendance when the user intentionally performs a
blink in front of the webcam. Instead of using simple
thresholding, the system uses a trained Convolutional
Neural Network (CNN) to classify eye states (open or
closed), giving it a more “AI-driven” and professional edge.

The project demonstrates:
• Computer Vision using MediaPipe (Face Mesh)
• Real-time eye detection and cropping
• A custom-trained CNN for eye-state prediction
• Blink detection logic
• Automatic attendance logging into CSV
• Optional model optimization (pruned + quantized model)

This keeps the system small, simple, and presentation-ready
for a corporate-style environment while still being fun to
use.

---------------------------------------------------------
FILES INCLUDED
---------------------------------------------------------
main.py               – Attendance system using trained CNN
train_cnn.py          – Script to train the baseline CNN model
collect_data.py       – Script to collect eye images (open/closed)
optimize.py           – Prune & quantize the trained model (optional)
baseline.pth          – CNN model weights (saved after training)
pruned.pth            – Optimized pruned model (optional)
quantized.pth         – INT8 quantized model (optional)
requirements.txt      – Python dependencies
attendance.csv        – Automatically generated attendance log
README.txt            – This file

---------------------------------------------------------
HOW THE SYSTEM WORKS
---------------------------------------------------------
1. MediaPipe detects facial landmarks in real time.
2. The eye region is cropped out from each frame.
3. The CNN model classifies each eye as:
   • OPEN
   • CLOSED
4. A blink is detected when:
   closed → closed → open  (within a short time window)
5. Once a blink is detected, attendance is marked into:
   attendance.csv
   with columns:
   Name | Class | Timestamp

A cooldown prevents duplicate marks.

---------------------------------------------------------
HOW TO RUN THE PROJECT
---------------------------------------------------------

STEP 1: Install Requirements
    pip install -r requirements.txt

STEP 2: Train the Model (if baseline.pth not present)
    python train_cnn.py

STEP 3: Run the Attendance System
    python main.py

Press 'q' to quit the webcam window.

---------------------------------------------------------
OPTIONAL: MODEL OPTIMIZATION
---------------------------------------------------------
You can run:
    python optimize.py

This will generate:
• pruned.pth     – weights after 40% global pruning
• quantized.pth  – INT8 quantized version

These can replace baseline.pth if needed (edit main.py).

---------------------------------------------------------
DATA COLLECTION (OPTIONAL)
---------------------------------------------------------
Use this command to collect open/closed eye samples:
    python collect_data.py

Press:
    'o' – save OPEN eye images
    'c' – save CLOSED eye images
    'q' – quit

Images are saved inside:
    ./eye_dataset/open/
    ./eye_dataset/closed/

---------------------------------------------------------
NOTES & BEST PRACTICES
---------------------------------------------------------
• Good lighting improves detection accuracy.
• Sit centered in the webcam frame.
• If classification is weak, collect more training images.
• You can adjust blink sensitivity in main.py:
  - CONSEC_FRAMES
  - prediction threshold (avg_open >= 0.5)

---------------------------------------------------------
END OF DOCUMENT
---------------------------------------------------------
