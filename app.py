# import streamlit as st
# from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

# st.set_page_config(page_title="NER Demo", layout="centered")

# # Load your fine-tuned model
# MODEL_DIR = "fine_tuned_model"

# @st.cache_resource
# def load_ner_pipeline():
#     tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
#     model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
#     nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
#     return nlp

# ner_pipeline = load_ner_pipeline()

# st.title("🟦 Named Entity Recognition Demo")
# st.write("This app uses your **fine-tuned DistilBERT NER model** trained on the CoNLL-2003 dataset.")

# text = st.text_area("Enter text here:", height=150)

# if st.button("Analyze"):
#     if text.strip():
#         results = ner_pipeline(text)

#         st.subheader("Detected Entities")
#         for ent in results:
#             st.markdown(
#                 f"""
#                 <div style="padding:5px; margin:5px; border-radius:5px; background:#eef;">
#                     <b>{ent['word']}</b> → {ent['entity_group']} (score: {ent['score']:.2f})
#                 </div>
#                 """,
#                 unsafe_allow_html=True
#             )
#     else:
#         st.warning("Please enter some text!")
import streamlit as st
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import pandas as pd

# Directory where the fine-tuned model and tokenizer files are saved
MODEL_DIR = "fine_tuned_model"

@st.cache_resource
def load_ner_pipeline():
    
    try:
        # Loading the tokenizer and model from the local directory
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
        
        # Initialize the NER pipeline
        nlp = pipeline(
            "ner", 
            model=model, 
            tokenizer=tokenizer, 
            aggregation_strategy="simple" 
        )
        return nlp
    except Exception as e:
        st.error(f"Error loading model from '{MODEL_DIR}'. Ensure this directory exists and contains all required files (tokenizer.json, config.json, pytorch_model.bin, etc.).")
        st.exception(e)
        return None

ner_pipeline = load_ner_pipeline()

if ner_pipeline:
    st.title("🟦 Named Entity Recognition Demo")
    st.markdown("This app uses the **fine-tuned DistilBERT NER model** trained on the CoNLL-2003 dataset.")
    
    default_text = "Google's CEO, Sundar Pichai, announced the new Pixel 8 in Mountain View, California, on October 4, 2023."
    text = st.text_area("Enter text here:", value=default_text, height=150)

    if st.button("Analyze"):
        if text.strip():
            with st.spinner("Analyzing text..."):
                results = ner_pipeline(text)

            st.subheader("Detected Entities")
            
            if results:
                df = pd.DataFrame(results)

                df = df[['word', 'entity_group', 'score']]

                df.columns = ["Text", "Entity Type", "Confidence Score"]
                df['Confidence Score'] = df['Confidence Score'].apply(lambda x: f"{x:.4f}")
                
                st.dataframe(df, use_container_width=True)

            else:
                st.info("No named entities were found in the provided text.")

        else:
            st.warning("Please enter some text!")