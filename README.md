✋ Hand Sign Recognition using MediaPipe + OpenCV

A real-time hand gesture recognition system that detects hand signs using a webcam and converts them into spoken output using offline text-to-speech.

Built using MediaPipe + OpenCV + Python, this project demonstrates practical computer vision, human-computer interaction, and assistive AI applications.

📌 Features
🎥 Real-time hand tracking via webcam
🧠 MediaPipe-based 21 landmark detection
✋ Multiple gesture recognition (static gestures + ASL letters)
🔊 Offline text-to-speech (no internet required after setup)
⏱️ Hold-to-detect mechanism (reduces false positives)
🔁 Cooldown system to prevent repeated triggers
💻 Cross-platform support (Windows / Mac / Linux)
🎯 Supported Gestures

Gesture	Symbol	Output

Thumbs Up	👍	Good! Thumbs up!
Thumbs Down	👎	No. Thumbs down.
Peace / Victory	✌️	Peace! Victory!
Open Palm	✋	Stop! Open palm.
Fist	👊	Fist bump! Power!
Call Me	🤙	Call me!
OK Sign	👌	OK! Perfect!
Power Fist	✊	Strength! Solidarity!
Middle Finger	🖕	That is very rude!
ASL Letters	A–W	Spelled letters

🧠 How It Works
Webcam → MediaPipe → Landmark Detection → Finger State Logic → Gesture Mapping → TTS Output

Step-by-step:
Capture Input
Webcam captures live video frames using OpenCV
Hand Detection
MediaPipe detects 21 hand landmarks (x, y, z coordinates)
Feature Extraction
Finger states (up/down) are calculated using landmark geometry
Gesture Classification
A rule-based system maps finger states → gesture labels
Stability Check
Gesture must be held for a fixed duration before triggering
Speech Output
pyttsx3 converts text → speech (offline)
🛠️ Tech Stack
Language: Python 3.9+
Libraries:
OpenCV
MediaPipe
pyttsx3
Pillow (optional)
🚀 Installation & Setup
1️⃣ Clone Repository
git clone https://github.com/YOUR_USERNAME/hand-sign-recognition.git
cd hand-sign-recognition
2️⃣ Install Dependencies
pip install -r requirements.txt
3️⃣ Run the Project
python project.py

📌 Note:
On first run, MediaPipe downloads a model (~9MB). Internet required only once.

⌨️ Controls
Key	Function
ESC	Exit application
SPACE	Pause / Resume detection
C	Clear word buffer
S	Speak current buffer
📁 Project Structure
hand-sign-recognition/
│
├── project.py              # Main application logic
├── requirements.txt        # Dependencies
├── README.md               # Documentation
├── .gitignore              # Ignore rules
└── hand_landmarker.task    # Auto-downloaded model
⚙️ Configuration

Modify parameters inside project.py:

CAMERA_INDEX = 0      # Webcam index
HOLD_SECONDS = 1.0    # Gesture hold time
COOLDOWN     = 2.5    # Delay before repeat trigger
TTS_RATE     = 145    # Speech speed
📊 Use Cases
🧏 Assistive technology for speech-impaired users
🤖 Human-computer interaction systems
🎮 Gesture-based control systems
📚 Educational AI projects
🌱 Future Improvements
 Deep Learning (CNN/LSTM) based gesture classifier
 Full ASL alphabet (A–Z + dynamic gestures)
 Custom gesture training module
 GUI interface (Tkinter / Streamlit)
 Sentence formation using gestures
 Mobile deployment

 
👨‍💻 Author
Er.Gourav Lande
Aspiring Machine Learning Engineer | AI Developer

🙏 Acknowledgements

Based on the original 2018 project by:
Shreya Vishwanath Rao, Shreya Sudip, Vishnu Raghunath, Siddharth Bapat

Rebuilt with:

MediaPipe ML-based tracking
Real-time optimization
Cross-platform TTS
