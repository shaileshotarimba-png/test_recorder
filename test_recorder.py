import streamlit as st
import numpy as np
import wave
import tempfile
import os
import av
import queue
from streamlit_webrtc import webrtc_streamer, WebRtcMode

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Record Test", page_icon="🎙️", layout="centered")

st.title("🎙️ Recording Test")
st.caption("Test mic recording and playback before using the Speech Trainer.")

st.divider()

# ── Session state ─────────────────────────────────────────────────────────────
if "audio_buffer" not in st.session_state:
    st.session_state.audio_buffer = []
if "waveform_data" not in st.session_state:
    st.session_state.waveform_data = []

# ── Shared queue ──────────────────────────────────────────────────────────────
audio_queue = queue.Queue()

def audio_callback(frame: av.AudioFrame) -> av.AudioFrame:
    pcm = frame.to_ndarray()
    audio_queue.put(pcm)
    return frame

# ── Record ────────────────────────────────────────────────────────────────────
st.subheader("Step 1 — Record")
st.write("Press **START** → speak → press **STOP**.")

ctx = webrtc_streamer(
    key="recorder",
    mode=WebRtcMode.SENDONLY,
    audio_frame_callback=audio_callback,
    media_stream_constraints={"audio": True, "video": False},
    async_processing=True,
)

waveform_placeholder = st.empty()
status_placeholder   = st.empty()

# Collect frames while recording
if ctx.state.playing:
    status_placeholder.info("🔴 Recording… click STOP when done.")
    while not audio_queue.empty():
        pcm = audio_queue.get()
        st.session_state.audio_buffer.append(pcm)
        rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))
        st.session_state.waveform_data.append(rms)
        if len(st.session_state.waveform_data) > 200:
            st.session_state.waveform_data = st.session_state.waveform_data[-200:]
    if st.session_state.waveform_data:
        waveform_placeholder.bar_chart(
            {"amplitude": st.session_state.waveform_data},
            height=150,
            use_container_width=True,
        )

# Drain remaining frames after stop
if not ctx.state.playing:
    while not audio_queue.empty():
        pcm = audio_queue.get()
        st.session_state.audio_buffer.append(pcm)
        rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))
        st.session_state.waveform_data.append(rms)

# Show final waveform + frame count
if not ctx.state.playing and st.session_state.waveform_data:
    waveform_placeholder.bar_chart(
        {"amplitude": st.session_state.waveform_data},
        height=150,
        use_container_width=True,
    )
    status_placeholder.success(f"✅ Recorded {len(st.session_state.audio_buffer)} frames.")

st.divider()

# ── Playback ──────────────────────────────────────────────────────────────────
st.subheader("Step 2 — Playback")

if st.session_state.audio_buffer:
    audio_np   = np.concatenate(st.session_state.audio_buffer, axis=1)
    audio_mono = audio_np.mean(axis=0)
    audio_i16  = (audio_mono * 32767).astype(np.int16)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_path = f.name

    with wave.open(tmp_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(audio_i16.tobytes())

    with open(tmp_path, "rb") as f:
        st.audio(f.read(), format="audio/wav")

    os.unlink(tmp_path)
else:
    st.info("Record something first to enable playback.")

st.divider()

# ── Reset ─────────────────────────────────────────────────────────────────────
if st.button("🔄 Reset — Record Again"):
    st.session_state.audio_buffer = []
    st.session_state.waveform_data = []
    st.rerun()