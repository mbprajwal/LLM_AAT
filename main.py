import streamlit as st
from transformers import pipeline
import pandas as pd

st.title("Named Entity Recognition")

# Caching the model is CRITICAL for performance in Streamlit
@st.cache_resource
def load_ner_pipeline():
    return pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

ner = load_ner_pipeline()

# Default example text
default_text = "Google's CEO, Sundar Pichai, announced the new Pixel 8 in Mountain View, California, on October 4, 2023."
text = st.text_area("Enter text to analyze:", value=default_text, height=150)

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner('Analyzing text for Named Entities...'):
            res = ner(text)
        
        st.subheader("Extracted Entities")
        
        if res:
            # Display results in a clear DataFrame
            df = pd.DataFrame(res)
            
            df = df[['entity_group', 'word', 'score', 'start', 'end']]

            df.columns = ["Entity Type", "Text", "Confidence Score", "Start Index", "End Index"]
            
            st.dataframe(df, use_container_width=True)
            st.markdown("---")
            st.code(res, language="json")
        else:
            st.info("No named entities were found in the text.")