# CampusMate: an AI study and student-support agent

AIML major project. One chat screen that understands a request, picks a tool, runs it and explains what it did. Everything runs on the laptop, with no API key.

## How it works
```
message / image / live video
      |
 text processing (cleaning, values, mood)          campusmate/nlp.py
      |
 neural network chooses the intent                 campusmate/neuralnet.py
      |
      +-- predict     -> GradeGuard Random Forest   campusmate/risk.py
      +-- documents   -> retrieval + LLM            campusmate/rag.py
      +-- vision      -> YOLOv4-tiny with OpenCV    campusmate/vision.py
      +-- calculate   -> safe calculator            campusmate/calculator.py
      +-- study_plan  -> risk check, then LLM       campusmate/agent.py
      +-- chat        -> LLM (llama3.2:3b, Ollama)  campusmate/llm.py
```

## Multi-step requests
"Read the attendance rule, check my 60% against it and make me a study plan"
1. Simple rules split the sentence into tasks (`planner.py`).
2. The language model picks one tool for each task. It cannot add, drop or reorder tasks. If its answer is unusable, the intent network picks instead.
3. The tools run in order. Later steps can use earlier results, and the run stops if a step fails.

The percentage comparison is done in code, not by the model. It only handles "at least / minimum" rules with one clear figure, and refuses otherwise.

## Live video
Turn on **Live camera** to see boxes on the moving picture, with a log of objects appearing and leaving. It uses the camera of the computer running the app. To show it with a video file instead: `CAMPUSMATE_VIDEO=clip.mp4 streamlit run app.py`.

## Run it
This folder needs its two sister folders, `mini-project` and `object-detection-opencv`.

```bash
ollama pull llama3.2:3b
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
(cd ../mini-project && python train.py)
(cd ../object-detection-opencv && python detect.py fetch)
python train_intent.py
streamlit run app.py
python -m pytest
```
The first run also downloads a small embedding model for document search.

## Where each requirement is met
| Requirement | Where |
|---|---|
| Python, NumPy, Pandas | whole project; NumPy network and search; Pandas in the prediction tool |
| OpenCV, YOLO | `vision.py` (YOLOv4-tiny) |
| Generative AI, LLM | `llm.py` |
| Chatbot | `app.py` |
| NLP | `nlp.py` |
| Real-time computer vision | Live camera in the app (`live.py`) |
| Custom-trained model | intent network (`train_intent.py`) and GradeGuard (`mini-project/train.py`) |
| Deep learning | `neuralnet.py`: two hidden layers, backpropagation, dropout, Adam |
| RAG | `rag.py` |
| Agent with tools | `agent.py`, `planner.py` |

## The models
**Intent network.** Input: 2,048 hashed word, word-pair and 3-letter features. Layers: 128, 64, 6 outputs. Trained on 96 hand-written sentences; 22 of 24 differently worded test sentences were classified correctly. Both sets were written by the same author and are small, so this is not a real-world accuracy figure. A test checks backpropagation against numerical gradients.

**GradeGuard.** Random Forest on the UCI Student Performance data. See `../mini-project/README.md` for results. When a message gives only some details, the rest are filled with typical passing-student values and listed in the answer, which can make the estimate optimistic.

**YOLOv4-tiny** is pretrained on COCO (80 object types). It was not trained by me.

## Safety choices
- The calculator reads the syntax tree and never uses `eval()`.
- Document text is passed to the model as data, with an instruction to ignore commands inside it. This lowers the risk of prompt injection but does not remove it.
- Questions unrelated to the documents are refused before the model is called (similarity below 0.6). The limit was taken from an earlier project and not tuned on this app.

## Limitations
- A 3B model can be wrong, especially in free chat and study plans.
- Live video runs at a few frames per second, and objects near the confidence limit can flicker.
- Tasks are only split where a new one starts with a verb such as "read", "check" or "make". There is no re-planning after a failed step.
- Documents and chat are forgotten when the page is closed.
- No sign-in. Do not enter real student data.
