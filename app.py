import streamlit as st
from text_summarizer import summarize

st.title("Text Summarizer")
text = st.text_area("Paste your text", height=250)
n = st.slider("Sentences in summary", 1, 10, 3)

if st.button("Summarize") and text.strip():
    st.subheader("Summary")
    st.write(summarize(text, n))