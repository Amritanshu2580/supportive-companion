"""Entry point: python app.py
Needs a GPU (4-bit Qwen3-4B). Set ADAPTER_PATH to the folder holding the LoRA adapter."""
import chatbot

if __name__ == "__main__":
    chatbot.launch_ui()
