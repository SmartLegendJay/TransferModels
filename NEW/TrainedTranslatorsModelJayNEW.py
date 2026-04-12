import os
import torch
import numpy as np
import streamlit as st
import evaluate
import shutil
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

metric = evaluate.load("sacrebleu")


def prepare_and_train(mode, status_container):
    """Fine-tunes the base NLLB model on a specific dataset and saves it locally."""
    config = LANG_CONFIG[mode]
    status_container.info(f"GOPLS WORK Initializing Training & Testing environment for {mode}...")
    
    if isinstance(config["dataset"], tuple):
        ds = load_dataset(config["dataset"][0], config["dataset"][1], split="train")
    else:
        ds = load_dataset(config["dataset"], split="train")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    
    sample_size = min(2000, len(ds))
    raw_ds = ds.shuffle(seed=42).select(range(sample_size))
    split_ds = raw_ds.train_test_split(test_size=0.1) 
    
    def preprocess_function(examples):
        if mode == "English to Korean":
            inputs, targets = examples["instruction"], examples["output"]
        elif mode == "English to Chinese":
            inputs = examples["english_translation"]
            targets = examples["original_text"]
        else: 
            inputs = [ex["en"] for ex in examples["translation"]]
            targets = [ex["ms"] for ex in examples["translation"]]
        
        tokenizer.src_lang = config["src_lang"]
        tokenizer.tgt_lang = config["tgt_lang"]
        return tokenizer(inputs, text_target=targets, max_length=config["max_length"], truncation=True)

    tokenized_train = split_ds["train"].map(preprocess_function, batched=True)
    tokenized_test = split_ds["test"].map(preprocess_function, batched=True)
    
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple): preds = preds[0]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [[label.strip()] for label in decoded_labels]
        result = metric.compute(predictions=decoded_preds, references=decoded_labels)
        return {"bleu": result["score"]}

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT)
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    training_args = Seq2SeqTrainingArguments(
        output_dir=config["results_dir"],
        eval_strategy="epoch",        
        learning_rate=5e-5,# up learning rate for faster adapt like how u learn stuff
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=2,  #this for stability overall
        num_train_epochs=2,#Up epochs for better pattern rec
        weight_decay=0.01,
        save_total_limit=1,
        fp16=torch.cuda.is_available(), 
        predict_with_generate=True,   
        report_to="none"
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,  
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics
    )
    
    status_container.warning(f"🛠️ Training local model for {mode}...")
    trainer.train()
    
    results = trainer.evaluate()
    bleu_score = round(results['eval_bleu'], 2)

    trainer.save_model(config["save_path"])
    tokenizer.save_pretrained(config["save_path"])
    status_container.success(f"✅ Enhanced Model saved! Final BLEU: {bleu_score}")

@st.cache_resource(show_spinner=False)
def load_translator(mode):
    """
    Attempts to load a locally saved fine-tuned model.
    Falls back to NLLB-200 base only if local files are missing.
    """
    msg_placeholder = st.empty() 
    config = LANG_CONFIG[mode]
    local_path = config["save_path"]
    
    if os.path.isdir(local_path) and os.listdir(local_path):
        with st.spinner(f"Loading local fine-tuned model from {local_path}..."):
            tokenizer = AutoTokenizer.from_pretrained(local_path)
            model = AutoModelForSeq2SeqLM.from_pretrained(local_path).to(DEVICE)
            st.sidebar.success(f"Using LOCAL: {mode}")
    else:
        st.sidebar.warning("Local model not found. Training required.")
        prepare_and_train(mode, msg_placeholder)
        tokenizer = AutoTokenizer.from_pretrained(local_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(local_path).to(DEVICE)
    
    model.eval()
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
        
        with torch.no_grad():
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
        return f"Inference Error: {str(e)}"


def main():
    st.set_page_config(page_title="Jay's Professional Translator", layout="wide")
    
    st.sidebar.title("Model Settings")
    selected_mode = st.sidebar.selectbox("Language Pair", list(LANG_CONFIG.keys()))
    
    #kills old models and make retrain if can lah
    if st.sidebar.button("Wipe & Re-train Local Model"):
        save_p = LANG_CONFIG[selected_mode]["save_path"]
        if os.path.exists(save_p):
            shutil.rmtree(save_p)
        st.cache_resource.clear()
        st.rerun()

    st.title(f"Translation Engine: {selected_mode}")

    # Load the local model
    model, tokenizer = load_translator(selected_mode)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Source (English)")
        input_text = st.text_area("Write something to test pls...", height=250, key="input")
        
    with col2:
        st.subheader("Translated Output")
        if input_text:
            with st.spinner("Processing..."):
                result = translate_text(input_text, selected_mode, model, tokenizer)
                st.write("---")
                st.info(result)
        else:
            st.info("The translated text will appear here.")

if __name__ == "__main__":
    main()