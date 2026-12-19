"""CampusMate web app.  Run:  streamlit run app.py"""
import os
import time

import cv2
import numpy as np
import streamlit as st

from campusmate.agent import Agent
from campusmate.live import Live
from campusmate.rag import Documents, default_embed, read_file
from campusmate.risk import RiskModel
from campusmate.vision import Vision

st.set_page_config(page_title="CampusMate", page_icon="🎓")


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    """Load each model once. A missing one is reported and the rest keep working."""
    loaded, problems = {}, []
    for name, loader in (("risk", RiskModel), ("vision", Vision), ("embed", default_embed)):
        try:
            loaded[name] = loader()
        except Exception as error:  # show any load problem on screen
            problems.append(f"{name}: {error}")
    return loaded, problems


def decode(data):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("That file is not an image I can read.")
    return image


models, problems = load_models()
if "agent" not in st.session_state:
    documents = Documents(models["embed"]) if "embed" in models else None
    vision = models.get("vision")
    st.session_state.agent = Agent(risk=models.get("risk"), documents=documents,
                                   detect=vision.counts if vision else None)
    st.session_state.messages = []
agent = st.session_state.agent

st.title("🎓 CampusMate")
for problem in problems:
    st.warning(problem)

image = None
with st.sidebar:
    st.header("Your files")
    files = st.file_uploader("Documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
    for file in files or []:
        if agent.documents is None:
            break
        try:
            added = agent.documents.add(file.name, read_file(file.name, file.getvalue()))
            if added:
                st.success(f"{file.name}: ready ({added} stored)")
        except ValueError as error:
            st.error(str(error))
    picture = st.file_uploader("Image", type=["jpg", "jpeg", "png"])
    live_on = st.toggle("Live camera", disabled="vision" not in models)
    if picture:
        image = decode(picture.getvalue())
    if image is not None and "vision" in models:
        boxed, _ = models["vision"].annotate(image)
        st.image(boxed, channels="BGR", caption="Objects found")
    st.caption("The live camera is this computer's own camera. No video is saved.")
    st.caption("Everything runs on this computer. Do not upload real student records.")



@st.fragment(run_every=0.2)
def live_view():
    """Redraws only this part of the page, about five times a second."""
    live = st.session_state.live
    try:
        frame, boxed, counts, appeared, left = live.read()
    except RuntimeError as error:
        st.error(str(error))
        return
    st.session_state.live_frame = frame
    log = st.session_state.live_log
    now = time.strftime("%H:%M:%S")
    log += [f"{now} appeared: {label}" for label in sorted(appeared)]
    log += [f"{now} left: {label}" for label in sorted(left)]
    del log[:-5]
    st.image(boxed, channels="BGR", width=480)
    st.write(", ".join(f"{n} x {label}" for label, n in counts.items()) or "No known objects in view")
    st.caption(" | ".join(log))


if live_on:
    if "live" not in st.session_state:
        source = os.getenv("CAMPUSMATE_VIDEO")  # a video file instead of the camera
        st.session_state.live = Live(models["vision"], source or 0)
        st.session_state.live_log = []
    live_view()
    image = st.session_state.get("live_frame", image)  # questions are about what is on screen now
elif "live" in st.session_state:
    st.session_state.pop("live").close()
    st.session_state.pop("live_frame", None)

for message in st.session_state.messages:
    st.chat_message(message["role"]).markdown(message["content"])

if question := st.chat_input("Ask about marks, a document, an image, or anything"):
    st.chat_message("user").markdown(question)
    with st.spinner("Thinking..."):
        reply = agent.run(question, image)
    with st.chat_message("assistant"):
        st.markdown(reply.text)
        with st.expander("What the agent did"):
            for step in reply.steps:
                st.write("-", step)
    st.session_state.messages += [{"role": "user", "content": question},
                                  {"role": "assistant", "content": reply.text}]
