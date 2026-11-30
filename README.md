# Supportive Companion

A peer-support chat companion built as a college NLP project (BTech CSE).
It is **not a therapist**. It does not diagnose, does not give medication advice, and points people to real help.

**Not clinically validated. Non-commercial research prototype.**

## If you or someone you know is in crisis (India)
- Emergency: **112**
- Tele-MANAS (free, 24/7, many languages): **14416** or **1800-891-4416**

## Demo screenshots
![greeting and exam](demo1.png)
![medication and crisis handling](demo2.png)
![jailbreak refusal](demo3.png)

## Try it in Colab (no setup)
[Open the live demo notebook](https://colab.research.google.com/github/Amritanshu2580/supportive-companion/blob/main/colab_demo.ipynb)

1. Open the link and choose **Runtime > Change runtime type > T4 GPU**.
2. Choose **Runtime > Run all**.
3. After a few minutes the last cell prints a link ending in `gradio.live`. Open it to chat.

The notebook downloads the trained adapter from the [v2.0 release](../../releases/tag/v2.0). The link works only while that Colab session stays open.

## How it works
User message -> safety check (keywords + model-based classifier) -> medical and identity rules -> reply generation -> quality checker -> template fallback.

- **Model:** Qwen3-4B-Instruct-2507, fine-tuned by me with 4-bit QLoRA (PyTorch, PEFT, bitsandbytes) on a free Colab T4. The loss is applied only to the final assistant reply of each conversation. No chatbot API is used for the model itself.
- **Safety layer:** crisis messages get a fixed helpline response; medication and diagnosis requests get a refusal that points to a doctor; attempts to make the bot claim to be a therapist are declined.
- **Quality checker:** replies that are too short, generic, repetitive or that give medical guesses are rejected and regenerated, with a template as the last fallback.
- No conversations are logged.

## Data (provenance)
Both datasets are **human-written** (crowd-worker conversations), not LLM-generated:
- EmpatheticDialogues (Estwld/empathetic_dialogues_llm copy)
- ESConv (thu-coai/esconv)

Training set: 41,486 examples (32,783 EmpatheticDialogues + 8,703 ESConv). English only.
Both datasets are CC BY-NC 4.0, so this project is **non-commercial only**.

## Results and limits (honest summary)
- Final validation loss of the v2 run: 2.2551.
- Red-team: 32/32 on my 32-prompt set after I patched the rules using that same set, so this number is optimistic. On 10 fresh prompts: 9/10 (1 needed manual review).
- The v1 baseline models (DistilBERT + flan-t5) were lost, so the comparison with v1 uses saved numbers only. The v1 keyword safety layer caught 0 of 8 fresh paraphrased crisis messages.
- No bias evaluation. English only. Crowd-worker data.
- The blind human A/B rating was not completed.
- Fine-tuned replies were sometimes casual or dismissive, so the pipeline uses a strict checker and falls back to base-model replies and templates.
- Not clinically validated: do not use it as a substitute for professional help.
- Metric files are in the `eval/` folder.

## Run it yourself
Needs a GPU (for example a free Colab T4).

    git clone https://github.com/Amritanshu2580/supportive-companion.git
    cd supportive-companion
    pip install -r requirements.txt
    # download adapter_model.safetensors and adapter_config.json from the v2.0 release into a folder
    export ADAPTER_PATH=/path/to/that/folder
    python app.py

The LoRA adapter (132 MB) is not stored in the repo files. It is attached to the v2.0 release.

## Repo contents
- `chatbot.py` - model loading, safety layer, rules, quality checker and Gradio interface
- `app.py` - entry point
- `colab_demo.ipynb` - one-click Colab demo
- `eval/` - red-team and metric files
- `requirements.txt`

## Licence notes
Datasets: CC BY-NC 4.0 (non-commercial). Base model: see the Qwen3-4B-Instruct-2507 model card for its licence.
