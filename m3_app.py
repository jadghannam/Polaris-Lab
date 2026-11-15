"""Lanceur autonome du membre 3. Exécuter streamlit run m3_app.py."""

import logging
from datetime import date

import streamlit as st

from polaris_lab import m1_data, m1_garp, m3_portfolio
from polaris_lab.m3_page import render_portfolio_page


LOGGER = logging.getLogger(__name__)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _sources_facteurs(univers):
    return m3_portfolio._charger_sources_facteurs(univers)


@st.cache_data(ttl=6 * 3600, show_spinner="Chargement de la table GARP…")
def _charger_facteurs(as_of, convention):
    try:
        univers = m1_data.get_universe()
        if univers.empty:
            return None
        if univers["ticker"].dropna().is_unique:
            return m1_garp.get_factor_table(as_of=as_of, convention=convention)

        # Le chargeur standard redouble la colonne de cours si Yahoo associe
        # le même ticker à deux ISIN. Réutiliser le calcul du membre 1 avec
        # les données chargées une fois par ticker par le membre 3.
        sources = _sources_facteurs(univers)
        return m1_garp.calculer_facteurs(univers, *sources, as_of, convention=convention)
    except Exception:
        LOGGER.exception("Chargement de la table GARP du lanceur autonome")
        return None


st.set_page_config(page_title="POLARIS — Portfolio Builder & Risk Analytics", page_icon="✦", layout="wide")

with st.sidebar:
    st.markdown("### ✦ Polaris Lab")
    convention = st.selectbox(
        "Convention de classement", m1_garp.CONVENTIONS,
        index=m1_garp.CONVENTIONS.index(m1_garp.CONVENTION), key="m3_convention",
    )
    st.session_state["macro_demo"] = st.toggle(
        "Mode démo macro", value=st.session_state.get("macro_demo", False), key="m3_macro_demo",
    )

render_portfolio_page(_charger_facteurs(date.today().isoformat(), convention), convention)
