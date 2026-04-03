import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os
import json
import time

# --- Model ---
model_name = "Qwen/Qwen2.5-1.5B-Instruct"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32
    )
    return tokenizer, model

tokenizer, model = load_model()

# --- Storage ---
CHAT_FILE = "chat_history.json"

def load_chats():
    if os.path.exists(CHAT_FILE):
        with open(CHAT_FILE, "r") as f:
            return json.load(f)
    return {}

def save_chats(data):
    with open(CHAT_FILE, "w") as f:
        json.dump(data, f)

# --- Session ---
if "chats" not in st.session_state:
    st.session_state.chats = load_chats()

if "current_chat" not in st.session_state:
    st.session_state.current_chat = "New Chat"

if "input_key" not in st.session_state:
    st.session_state.input_key = 0

if st.session_state.current_chat not in st.session_state.chats:
    st.session_state.chats[st.session_state.current_chat] = []

# --- Page ---
st.set_page_config(page_title="BOND AI", page_icon="🤖", layout="wide")

# --- CSS ---
st.markdown("""
<style>
body {
    background-color: #0d1117;
    color: #e6edf3;
}

.chat-user {
    background-color: #2f81f7;
    color: white;
    padding: 12px;
    border-radius: 15px;
    margin: 10px 0;
    max-width: 70%;
    margin-left: auto;
}

.chat-ai {
    background-color: #161b22;
    color: #e6edf3;
    padding: 12px;
    border-radius: 15px;
    margin: 10px 0;
    max-width: 70%;
    margin-right: auto;
    border: 1px solid #30363d;
}
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.title("💬 Chats")

if st.sidebar.button("➕ New Chat"):
    new_name = f"Chat {len(st.session_state.chats)+1}"
    st.session_state.chats[new_name] = []
    st.session_state.current_chat = new_name

for chat_name in st.session_state.chats.keys():
    if st.sidebar.button(chat_name):
        st.session_state.current_chat = chat_name

if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.chats[st.session_state.current_chat] = []

# --- Title ---
st.title("🤖 BOND AI")

# --- Chat display ---
for msg in st.session_state.chats[st.session_state.current_chat]:
    if msg["role"] == "user":
        st.markdown(f"<div class='chat-user'>{msg['content']}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='chat-ai'>{msg['content']}</div>", unsafe_allow_html=True)

# --- Input ---
user_input = st.text_input("Type your message...", key=f"input_{st.session_state.input_key}")

# --- Voice Button ---
if st.button("🎤 Use Voice"):
    st.info("Voice input coming soon (browser mic integration needs extra setup)")

# --- Send ---
if user_input:
    # Save user message
    st.session_state.chats[st.session_state.current_chat].append(
        {"role": "user", "content": user_input}
    )

    # Build prompt
    prompt = ""
    for msg in st.session_state.chats[st.session_state.current_chat]:
        prompt += f"{msg['role'].capitalize()}: {msg['content']}\n"

    prompt += "Assistant:"

    inputs = tokenizer(prompt, return_tensors="pt")

    # --- Typing animation placeholder ---
    placeholder = st.empty()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.7,
            top_p=0.9
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = response.split("Assistant:")[-1].strip()

    # --- Typing effect ---
    typed_text = ""
    for char in response:
        typed_text += char
        placeholder.markdown(f"<div class='chat-ai'>{typed_text}</div>", unsafe_allow_html=True)
        time.sleep(0.01)

    # Save response
    st.session_state.chats[st.session_state.current_chat].append(
        {"role": "assistant", "content": response}
    )

    save_chats(st.session_state.chats)

    # --- Clear input ---
    st.session_state.input_key += 1

    st.rerun()