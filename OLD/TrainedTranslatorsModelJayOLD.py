import os
import torch
import streamlit as st
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    DataCollatorForSeq2Seq, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer
)

MODEL_CHECKPOINT = "facebook/nllb-200-distilled-600M"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LANG_CONFIG = {
    "English to Korean": {
        "save_path": "./trainedmodel_en_ko",
        "dataset": "nayohan/feedback-collection-ko-full",
        "src_lang": "eng_Latn",
        "tgt_lang": "kor_Hang",
        "max_length": 128,
        "results_dir": "./results_ko"
    },
    "English to Chinese": {
        "save_path": "./trainedmodel_en_zh",
        "dataset": "SynthData/Improved_Chinese_to_English", 
        "src_lang": "eng_Latn",
        "tgt_lang": "zho_Hant",
        "max_length": 128,
        "results_dir": "./results_zh"
    },
    "English to Malay": {
        "save_path": "./trainedmodel_en_ms",
        "dataset": ("Helsinki-NLP/opus-100", "en-ms"),
        "src_lang": "eng_Latn",
        "tgt_lang": "zsm_Latn",
        "max_length": 128,
        "results_dir": "./results_ms"
    }
}

def prepare_and_train(mode, status_container):
    config = LANG_CONFIG[mode]
    status_container.info(f"zooomboom GPU/CPU EXPLODE XD high-quality training for {mode}...")
    
    if isinstance(config["dataset"], tuple):
        ds = load_dataset(config["dataset"][0], config["dataset"][1], split="train")
    else:
        ds = load_dataset(config["dataset"], split="train")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    available_columns = ds.column_names
    
    def preprocess_function(examples):
        if mode == "English to Korean":
            inputs, targets = examples["instruction"], examples["output"]
        elif mode == "English to Chinese":
            inputs = examples["english_translation"]
            targets = examples["original_text"]
        else: # Malay
            inputs = [ex["en"] for ex in examples["translation"]]
            targets = [ex["ms"] for ex in examples["translation"]]
        
        tokenizer.src_lang = config["src_lang"]
        tokenizer.tgt_lang = config["tgt_lang"]
        return tokenizer(inputs, text_target=targets, max_length=config["max_length"], truncation=True)

    # fk need gpu cause 2000 samples
    sample_size = min(2000, len(ds))
    train_ds = ds.shuffle(seed=42).select(range(sample_size))
    tokenized_ds = train_ds.map(preprocess_function, batched=True, remove_columns=available_columns)
    
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT)
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # ACCURACY FIX 2: Optimized Training Hyperparameters
    training_args = Seq2SeqTrainingArguments(
        output_dir=config["results_dir"],
        eval_strategy="no",
        learning_rate=5e-5, # up learning rate for faster adapt like how u learn stuff
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2, #this for stability overall
        num_train_epochs=2, #Up epochs for better pattern rec
        weight_decay=0.01,
        save_total_limit=1,
        fp16=torch.cuda.is_available(), 
        optim="adamw_torch_fused",
        report_to="none"
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=data_collator,
        processing_class=tokenizer,
    )
    
    status_container.warning(f"🛠️ Fine-tuning {mode} model (2,000 samples) on {DEVICE}...")
    trainer.train()
    trainer.save_model(config["save_path"])
    tokenizer.save_pretrained(config["save_path"])
    status_container.success(f"✅ Enhanced Model saved!")


@st.cache_resource(show_spinner=False)
def load_translator(mode):
    msg_placeholder = st.empty() 
    config = LANG_CONFIG[mode]
    
    if not os.path.exists(config["save_path"]):
        prepare_and_train(mode, msg_placeholder)
    
    tokenizer = AutoTokenizer.from_pretrained(config["save_path"])
    model = AutoModelForSeq2SeqLM.from_pretrained(config["save_path"]).to(DEVICE)
    
    msg_placeholder.empty() 
    return model, tokenizer

def translate_text(text, mode, model, tokenizer):
    if not text.strip(): return ""
    config = LANG_CONFIG[mode]
    try:
        #similar to my previous translator code but with some edits
        tokenizer.src_lang = config["src_lang"]
        inputs = tokenizer(text, return_tensors="pt").to(DEVICE)        
        forced_id = tokenizer.convert_tokens_to_ids(config["tgt_lang"])
        generated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=forced_id,
            max_length=config["max_length"],
            num_beams=5,             
            no_repeat_ngram_size=3,  
            length_penalty=1.0,      
            early_stopping=True
        )
        return tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
    except Exception as e:
        return f"Error: {str(e)}"

# streamlit
def main():
    st.set_page_config(page_title="Jay's Professional Translator", layout="wide")
    
    st.sidebar.title("Settings")
    selected_mode = st.sidebar.selectbox("Target Language", list(LANG_CONFIG.keys()))
    
    if st.sidebar.button("Re-train for Accuracy"):
        #kills old models and make retrain if can lah
        import shutil
        save_p = LANG_CONFIG[selected_mode]["save_path"]
        if os.path.exists(save_p):
            shutil.rmtree(save_p)
        st.cache_resource.clear()
        st.rerun()

    st.title(f"Translator Engine: {selected_mode}")

    model, tokenizer = load_translator(selected_mode)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Source (English)")
        input_text = st.text_area("Write something to test pls...", height=250, placeholder="e.g. The quick brown fox jumps over the lazy dog.")
        
    with col2:
        st.subheader("Professional Translation")
        if input_text:
            with st.spinner(f"Beam-searching for best {selected_mode} translation..."):
                result = translate_text(input_text, selected_mode, model, tokenizer)
                st.write("---")
                st.info(result)
        else:
            st.info("The translated text will appear here.")

if __name__ == "__main__":
    main()