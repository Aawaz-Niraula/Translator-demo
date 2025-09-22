import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "d2niraj555/mt5-eng2nep"
MAX_CHARS = 1000

@st.cache_resource
def load_translation_model(model_name=MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device

tokenizer, model, device = load_translation_model()

st.title("English → Nepali Translator")

# Instructions
st.info(
    """
    ⚠️ **Instructions:**  
    - Enclose your **name within double quotes**  
    - Use **short sentences**  
    - Maximum **1000 characters**  
    - Don’t forget proper **punctuation**
    """
)

# Optional translation parameter adjustments
st.subheader("Translation Settings (optional)")
num_beams = st.slider("Beams (num_beams)", 1, 10, value=5)
max_new_tokens = st.slider("Max new tokens", 16, 512, value=256)
do_sample = st.checkbox("Use sampling", value=False)
no_repeat_ngram_size = st.slider("No repeat n-gram size", 0, 10, value=3)

st.markdown("""
**Parameter Explanations:**  
- **Beams:** How many guesses the model makes for best translation (higher = better quality, slower).  
- **Max Tokens:** Max length of the translation.  
- **Sampling:** Randomness in translation (off = more consistent).  
- **No Repeat N-gram:** Prevents repeated phrases.
""")

st.write(f"Running on device: **{device}**")

english_text = st.text_area("Enter English text here:", height=160)

# Warning for exceeding character limit
if len(english_text) > MAX_CHARS:
    st.warning(
        f"Input too long! Limit is {MAX_CHARS} characters. You entered {len(english_text)}."
    )

def translate_en_to_ne(text):
    prompt = f"Translate the following English text into Nepali:\n{text}"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        early_stopping=True,
        no_repeat_ngram_size=no_repeat_ngram_size,
        do_sample=do_sample,
        top_p=0.95,
        top_k=50,
    )

    decoder_start = getattr(model.config, "decoder_start_token_id", None)
    if decoder_start is not None:
        gen_kwargs["decoder_start_token_id"] = decoder_start

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **gen_kwargs
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True,
                               clean_up_tokenization_spaces=True)
    return decoded

if st.button("Translate"):
    if not english_text.strip():
        st.warning("Please enter some text!")
    elif len(english_text) > MAX_CHARS:
        st.error(f"Text is too long! Please shorten to under {MAX_CHARS} characters.")
    else:
        with st.spinner("Translating..."):
            nepali_translation = translate_en_to_ne(english_text)
        st.info(nepali_translation)  # Only the translated text shows in blue box
