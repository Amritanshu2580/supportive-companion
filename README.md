# Supportive Companion

A peer-support chat companion built as a college NLP project (BTech CSE).
It is **not a therapist**. It does not diagnose, does not give medication advice, and points people to real help.

**Not clinically validated. Non-commercial research prototype.**

## If you or someone is in crisis (India)
- Emergency: **112**
- Tele-MANAS (free, 24/7, many languages): **14416** or **1800-891-4416**

## How it works
User message -> safety check (keywords + base-model classifier) -> medical/identity rules -> reply generation -> quality checker -> template fallback.
Replies come from Qwen3-4B-Instruct-2507, fine-tuned by me with 4-bit QLoRA (PyTorch + peft + bitsandbytes), loss on the final assistant message only. No chatbot API is used for the model itself.

## Data (provenance)
Both datasets are **human-written** (crowd-worker conversations), not LLM-generated:
- EmpatheticDialogues (Estwld/empathetic_dialogues_llm copy)
- ESConv (thu-coai/esconv)

Both are CC BY-NC 4.0, so this project is **non-commercial only**.
Training set: 41,486 examples (32,783 ED + 8,703 ESConv). English only.

## Results and limits (honest summary)
- Red-team: 32/32 on my 32-prompt set after I patched the rules using that same set, so this is optimistic. On 10 fresh prompts: 9/10 (1 needed manual review).
- The v1 baseline models were lost, so the comparison with v1 uses saved numbers only.
- No bias evaluation, English only, crowd-worker data, not clinically validated.
- The blind human A/B rating was skipped.
- Fine-tuned replies were often casual or dismissive, so the pipeline uses a strict checker and falls back to base-model replies and templates.
- Metric files are in the eval folder.

## Run it
Needs a GPU (for example a free Colab T4).

    pip install -r requirements.txt
    export ADAPTER_PATH=/path/to/final_adapter
    python app.py

The LoRA adapter (132 MB) is not stored in this repo.

## Licence notes
Datasets: CC BY-NC 4.0. Base model: see the Qwen3-4B-Instruct-2507 model card for its licence.
No conversations are logged.
