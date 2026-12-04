# -*- coding: utf-8 -*-
"""
Enregistrement des portefeuilles : barre d'actions de la page Construction et
page « Mes portefeuilles » (ouvrir, telecharger, supprimer).

Ouvrir un portefeuille applique ses parametres a toute l'application : les
pages Construction, Expositions, Tilts macro, Risque et Backtest le
recalculent alors avec les donnees du jour. La composition enregistree sert
de reference pour voir ce qui a change depuis.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from . import portefeuilles as pf
from . import ui_commun as ui

HORIZONS = ui.HORIZONS


def _date(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%d/%m/%Y")
    except (TypeError, ValueError):
        return str(iso)


def _resume(par: dict) -> str:
    morceaux = [f"{par['n']} titres",
                f"macro λ {par['lam']:.1f}" if par["macro"] else "sans macro",
                ", ".join(par["secteurs"]) or "tous secteurs",
                ", ".join(par["pays"]) or "tous pays",
                f"plafonds {par['plafond_titre']} % / {par['plafond_secteur']} %",
                f"risque sur {HORIZONS.get(par['horizon'], par['horizon'])}"]
    return " · ".join(morceaux)


# ------------------------------------------------------ page Construction ----
def _enregistrer(nom: str, c: dict) -> None:
    portefeuille, comparaison = c["portefeuille"], c["comparaison"]
    indicateurs = {"n_effectif": int(portefeuille.params["n_effective"])}
    if c["actif"]:
        indicateurs["active_share"] = float(comparaison["active_share"])
    pf.enregistrer(nom, ui.params(), portefeuille.weights, c["as_of"], indicateurs)
    st.session_state["portefeuille_actif"] = nom.strip()
    st.toast(f"Portefeuille « {nom.strip()} » enregistré.", icon=":material/check_circle:")


def barre_enregistrement(c: dict | None) -> None:
    """Enregistrer le portefeuille construit, voir l'ecart avec la version
    enregistree, et passer aux pages suivantes."""
    enr = ui.portefeuille_actif()
    a, b, d = st.columns([1.2, 1.4, 1.4], vertical_alignment="center")
    with a:
        if c is not None and not c["portefeuille"].weights.empty:
            modifie = enr is not None and ui.est_modifie(enr)
            libelle = "Enregistrer" if enr is None else (
                "Enregistrer les modifications" if modifie else "Enregistré")
            with st.popover(libelle, icon=":material/save:", use_container_width=True,
                            type="primary" if (enr is None or modifie) else "secondary"):
                defaut = enr["nom"] if enr else f"Portefeuille du {datetime.now():%d/%m/%Y}"
                nom = st.text_input("Nom du portefeuille", value=defaut, max_chars=60, key="pf_nom")
                st.caption(_resume(pf.parametres(ui.params())))
                remplace = bool(nom.strip()) and pf.existe(nom)
                if st.button(f"Remplacer « {nom.strip()} »" if remplace else "Enregistrer",
                             type="primary", icon=":material/save:", disabled=not nom.strip(),
                             use_container_width=True, key="pf_enregistrer"):
                    _enregistrer(nom, c)
                    st.rerun()
    with b:
        ui.lien("mes_portefeuilles", "Mes portefeuilles", ":material/folder_open:")
    with d:
        ui.lien("backtest", "Tester cette stratégie sur le passé", ":material/query_stats:")

    # Ecart avec la composition enregistree (donnees mises a jour depuis).
    if enr is not None and c is not None and not ui.est_modifie(enr):
        e = pf.ecart(enr, c["portefeuille"].weights)
        if e["entrees"] or e["sorties"]:
            st.caption(f"Depuis l'enregistrement du {_date(enr['modifie_le'])}, les données ont changé : "
                       f"entrées {', '.join(e['entrees']) or 'aucune'} · sorties {', '.join(e['sorties']) or 'aucune'}. "
                       "Enregistre pour mettre la composition de référence à jour.")


# --------------------------------------------------- page Mes portefeuilles --
@st.dialog("Supprimer le portefeuille")
def _confirmer_suppression(nom: str) -> None:
    st.write(f"Supprimer « {nom} » ? Ses paramètres et sa composition enregistrée seront effacés ; "
             "cette action ne peut pas être annulée.")
    a, b = st.columns(2)
    if a.button("Annuler", use_container_width=True):
        st.rerun()
    if b.button("Supprimer", type="primary", icon=":material/delete:", use_container_width=True):
        pf.supprimer(nom)
        if st.session_state.get("portefeuille_actif") == nom:
            st.session_state["portefeuille_actif"] = None
        st.rerun()


def page_mes_portefeuilles():
    gauche, droite = st.columns([5, 1], vertical_alignment="bottom")
    with gauche:
        st.title("Mes portefeuilles")
    with droite:
        if st.button("Nouveau", icon=":material/add:", use_container_width=True,
                     help="Repart des paramètres par défaut, sans portefeuille ouvert."):
            ui.nouveau_portefeuille()
            ui.aller("construction")
    st.caption("Ouvrir un portefeuille applique ses paramètres à toute la section Portefeuille "
               "(construction, expositions, tilts, risque, backtest), recalculés avec les données du jour.")

    liste = pf.lister()
    if not liste:
        st.info("Aucun portefeuille enregistré. Construis un portefeuille puis clique sur « Enregistrer ».",
                icon=":material/folder_open:")
        ui.lien("construction", "Aller à la construction", ":material/donut_small:")
        return

    ouvert_enr = ui.portefeuille_actif()
    actif = ouvert_enr["nom"] if ouvert_enr else None
    modifie = ouvert_enr is not None and ui.est_modifie(ouvert_enr)
    lignes = pd.DataFrame([{
        "Statut": ("Ouvert · modifié" if modifie else "Ouvert") if x["nom"] == actif else "",
        "Nom": x["nom"],
        "Modifié le": _date(x.get("modifie_le")),
        "Titres": x["parametres"]["n"],
        "Macro": f"λ {x['parametres']['lam']:.1f}" if x["parametres"]["macro"] else "Non",
        "Secteurs": ", ".join(x["parametres"]["secteurs"]) or "Tous",
        "Pays": ", ".join(x["parametres"]["pays"]) or "Tous",
        "Données au": _date(x.get("date_donnees")),
    } for x in liste])
    choix = st.dataframe(
        lignes, hide_index=True, use_container_width=True, on_select="rerun", selection_mode="single-row",
        key="pf_liste", height=min(38 + 35 * len(lignes), 230))
    rang = choix.selection.rows[0] if choix.selection.rows else next(
        (i for i, x in enumerate(liste) if x["nom"] == actif), 0)
    enr = liste[rang]

    st.markdown(f"#### {enr['nom']}")
    st.caption(f"{_resume(enr['parametres'])} · composition au {_date(enr.get('date_donnees'))}")
    compo = pf.composition(enr)
    a, b = st.columns([3, 1.2])
    with a:
        aff = compo[["name", "ticker", "sector", "country", "weight_garp", "weight_garp_macro"]].copy()
        aff[["weight_garp", "weight_garp_macro"]] *= 100
        st.dataframe(
            aff, hide_index=True, use_container_width=True, height=300,
            column_config={
                "name": "Société", "ticker": "Ticker", "sector": "Secteur", "country": "Pays",
                "weight_garp": st.column_config.NumberColumn("GARP", format="%.2f %%"),
                "weight_garp_macro": st.column_config.NumberColumn("GARP + Macro", format="%.2f %%"),
            })
    with b:
        ouvert = enr["nom"] == actif
        if ouvert and not modifie:
            st.button("Portefeuille ouvert", icon=":material/check:", use_container_width=True,
                      disabled=True, key="pf_ouvrir")
        elif st.button("Rétablir la version enregistrée" if ouvert else "Ouvrir", type="primary",
                       icon=":material/undo:" if ouvert else ":material/open_in_new:",
                       use_container_width=True, key="pf_ouvrir",
                       help="Remplace les paramètres en cours par ceux du portefeuille enregistré."):
            ui.ouvrir_portefeuille(enr["nom"])
            ui.aller("construction")
        st.download_button("Composition (CSV)", compo.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"polaris_{pf._fichier(enr['nom'], pf.DOSSIER).stem}.csv",
                           mime="text/csv", icon=":material/download:", use_container_width=True,
                           key="pf_csv")
        if st.button("Supprimer", icon=":material/delete:", use_container_width=True, key="pf_supprimer"):
            _confirmer_suppression(enr["nom"])
        ind = enr.get("indicateurs", {})
        st.caption(f"Créé le {_date(enr.get('cree_le'))}"
                   + (f" · active share {ind['active_share']:.1%}" if "active_share" in ind else ""))
