"""Lanceur autonome du module 2 (développement / démo).

    streamlit run macro_app.py

Dans l'application finale, app.py appelle simplement render_macro_dashboard().
"""
import streamlit as st

from macro.macro_dashboard import render_macro_dashboard

st.set_page_config(page_title="POLARIS — Macro Dashboard", page_icon="🌍", layout="wide")

with st.sidebar:
    st.markdown("### POLARIS")
    st.caption("Module 2 — Macroeconomic Analysis & Sector Scoring")
    st.session_state.setdefault("macro_demo", False)
    st.session_state["macro_demo"] = st.toggle("Mode démo (données synthétiques)",
                                               value=st.session_state["macro_demo"])
    if st.button("🔄 Rafraîchir les données"):
        st.cache_data.clear()

render_macro_dashboard()
