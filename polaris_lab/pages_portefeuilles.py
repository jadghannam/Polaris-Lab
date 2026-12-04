# -*- coding: utf-8 -*-
"""
Portefeuilles enregistres, cote interface :

- page « Mes portefeuilles » : une carte par portefeuille (ouvrir, telecharger,
  renommer, supprimer), une carte « Nouveau », un guide quand la liste est vide ;
- menu de l'en-tete des pages Portefeuille, pour changer de portefeuille ;
- fenetres « Nouveau portefeuille » et « Enregistrer » ;
- bandeau d'etat de la Vue d'ensemble (non enregistre, modifie, a jour).

Ouvrir un portefeuille applique ses parametres a toute la section : la Vue
d'ensemble, les Expositions, les Tilts macro, le Risque et le Backtest le
recalculent avec les donnees du jour. La composition enregistree sert de
reference pour voir ce qui a change depuis.
"""

from __future__ import annotations

import html
from datetime import datetime

import pandas as pd
import streamlit as st

from . import portefeuilles as pf
from . import theme
from . import ui_commun as ui


def _date(iso) -> str:
    try:
        return datetime.fromisoformat(str(iso)).strftime("%d/%m/%Y")
    except (TypeError, ValueError):
        return str(iso)


def _resume(par: dict) -> str:
    morceaux = [f"{par['n']} titres",
                f"macro λ {par['lam']:.1f}" if par["macro"] else "sans macro",
                ", ".join(par["secteurs"]) or "tous secteurs",
                ", ".join(par["pays"]) or "tous pays"]
    return " · ".join(morceaux)


def _aller_vue() -> None:
    ui.aller("vue")


# ------------------------------------------------------------- fenetres -----
@st.dialog("Nouveau portefeuille", icon=":material/add_circle:", width="medium")
def fenetre_nouveau(secteurs: list | None = None, pays: list | None = None) -> None:
    """Nom et choix principaux ; le portefeuille est construit puis enregistre
    a l'ouverture de la Vue d'ensemble."""
    t = ui.table()
    options_s = sorted(t["secteur"].dropna().unique()) if t is not None else []
    options_p = sorted(t["pays"].dropna().unique()) if t is not None else []
    numero = len(pf.lister()) + 1
    nom = st.text_input("Nom", value=f"Portefeuille {numero}", max_chars=60, key="dlg_nom")
    n = st.slider("Nombre de titres", 10, 30, ui.DEFAUTS["n"], key="dlg_n")
    a, b = st.columns([1, 2], vertical_alignment="bottom")
    macro = a.toggle("Filtre macro", value=True, key="dlg_macro",
                     help="Ajuste les poids selon les préférences sectorielles de la conjoncture.")
    lam = b.slider("Intensité macro λ", 0.0, 1.0, ui.DEFAUTS["lam"], step=0.1, key="dlg_lam",
                   disabled=not macro)
    s = st.multiselect("Secteurs", options_s, default=[x for x in (secteurs or []) if x in options_s],
                       placeholder="Tous les secteurs", key="dlg_secteurs")
    p = st.multiselect("Pays", options_p, default=[x for x in (pays or []) if x in options_p],
                       placeholder="Tous les pays", key="dlg_pays")
    st.caption("Plafonds et horizon de risque gardent leurs valeurs par défaut ; "
               "tu pourras tout ajuster ensuite avec le bouton Paramètres.")
    pris = bool(nom.strip()) and pf.existe(nom)
    if pris:
        st.warning(f"Un portefeuille s'appelle déjà « {nom.strip()} » : choisis un autre nom.",
                   icon=":material/warning:")
    if st.button("Créer le portefeuille", type="primary", icon=":material/arrow_forward:",
                 use_container_width=True, disabled=pris or not nom.strip()):
        ui.nouveau_portefeuille(n=n, macro=macro, lam=lam, secteurs=s, pays=p)
        st.session_state["pf_a_creer"] = nom.strip()
        _aller_vue()


def _enregistrer(nom: str, c: dict) -> None:
    portefeuille, comparaison = c["portefeuille"], c["comparaison"]
    indicateurs = {"n_effectif": int(portefeuille.params["n_effective"])}
    if c["actif"]:
        indicateurs["active_share"] = float(comparaison["active_share"])
    pf.enregistrer(nom, ui.params(), portefeuille.weights, c["as_of"], indicateurs)
    st.session_state["portefeuille_actif"] = nom.strip()


@st.dialog("Enregistrer le portefeuille", icon=":material/save:")
def fenetre_enregistrer(c: dict) -> None:
    enr = ui.portefeuille_actif()
    defaut = f"{enr['nom']} (copie)" if enr else f"Portefeuille {len(pf.lister()) + 1}"
    nom = st.text_input("Nom", value=defaut, max_chars=60, key="dlg_enr_nom")
    st.caption(_resume(pf.parametres(ui.params())))
    remplace = bool(nom.strip()) and pf.existe(nom)
    if remplace:
        st.warning(f"« {nom.strip()} » existe déjà : il sera remplacé.", icon=":material/warning:")
    if st.button("Remplacer" if remplace else "Enregistrer", type="primary", icon=":material/save:",
                 use_container_width=True, disabled=not nom.strip()):
        _enregistrer(nom, c)
        ui.notifier(f"« {nom.strip()} » enregistré.")
        st.rerun()


@st.dialog("Supprimer le portefeuille", icon=":material/delete:")
def fenetre_supprimer(nom: str) -> None:
    st.write(f"Supprimer « {nom} » ? Ses paramètres et sa composition enregistrée seront effacés ; "
             "cette action ne peut pas être annulée.")
    a, b = st.columns(2)
    if a.button("Annuler", use_container_width=True):
        st.rerun()
    if b.button("Supprimer", type="primary", icon=":material/delete:", use_container_width=True):
        pf.supprimer(nom)
        if st.session_state.get("portefeuille_actif") == nom:
            st.session_state["portefeuille_actif"] = None
        ui.notifier(f"« {nom} » supprimé.", ":material/delete:")
        st.rerun()


def _ouvrir(nom: str) -> None:
    ui.ouvrir_portefeuille(nom)
    ui.notifier(f"« {nom} » ouvert.", ":material/folder_open:")
    _aller_vue()


# ------------------------------------------------ menu de l'en-tete ---------
_NON = "​Non enregistré"            # caractere invisible : aucun nom saisi ne peut l'egaler
_NOUVEAU = "​+ Nouveau portefeuille"
_GERER = "​Gérer mes portefeuilles…"


def _choix_selecteur() -> None:
    """Rappel de la liste « portefeuille ouvert » (avant l'execution de la page)."""
    choix = st.session_state["w_pf_sel"]
    if choix == _NOUVEAU:
        st.session_state["pf_action"] = "nouveau"
    elif choix == _GERER:
        st.session_state["pf_action"] = "gerer"
    elif choix != _NON and pf.existe(choix):
        # On reste sur la page en cours, recalculee pour ce portefeuille.
        ui.ouvrir_portefeuille(choix)
        ui.notifier(f"« {choix} » ouvert.", ":material/folder_open:")


def selecteur(t=None) -> None:
    """Liste « portefeuille ouvert » de l'en-tete des pages Portefeuille :
    changer de portefeuille, en creer un, ou aller a la page de gestion."""
    enr = ui.portefeuille_actif()
    noms = [x["nom"] for x in pf.lister()]
    courant = enr["nom"] if enr else _NON
    options = ([] if enr else [_NON]) + noms + [_NOUVEAU, _GERER]
    modifie = enr is not None and ui.est_modifie(enr)
    st.session_state["w_pf_sel"] = courant
    st.selectbox(
        "Portefeuille ouvert", options, key="w_pf_sel", on_change=_choix_selecteur,
        label_visibility="collapsed",
        format_func=lambda x: (f"{x} · modifié" if x == courant and modifie else x).replace("​", ""),
        help="Changer de portefeuille" + (" (les modifications non enregistrées seront perdues)"
                                          if modifie else ""))
    action = st.session_state.pop("pf_action", None)
    if action == "nouveau":
        fenetre_nouveau()
    elif action == "gerer":
        ui.aller("mes_portefeuilles")


# --------------------------------------------- bandeau de la Vue d'ensemble -
def bandeau_etat(c: dict | None) -> None:
    """Etat du portefeuille affiche : a creer, non enregistre, modifie, a jour."""
    a_creer = st.session_state.pop("pf_a_creer", None)
    if c is None or c["portefeuille"].weights.empty:
        if a_creer:
            st.warning(f"« {a_creer} » n'a pas été enregistré : aucun titre ne répond à ces paramètres.",
                       icon=":material/warning:")
        return
    if a_creer:
        _enregistrer(a_creer, c)
        ui.notifier(f"« {a_creer} » créé et enregistré.")
        st.rerun()        # l'en-tete et la barre laterale affichent alors le nouveau nom
    enr = ui.portefeuille_actif()
    if enr is None:
        with st.container(key="pf_bandeau", horizontal=True, vertical_alignment="center"):
            st.markdown(":material/info: **Ce portefeuille n'est pas enregistré.** "
                        "Enregistre-le pour le retrouver dans Mes portefeuilles.", width="stretch")
            if st.button("Enregistrer", type="primary", icon=":material/save:", key="pf_b_enr"):
                fenetre_enregistrer(c)
    elif ui.est_modifie(enr):
        with st.container(key="pf_bandeau_mod", horizontal=True, vertical_alignment="center"):
            st.markdown(f":material/edit: **Modifications non enregistrées** sur « {enr['nom']} ».",
                        width="stretch")
            if st.button("Enregistrer", type="primary", icon=":material/save:", key="pf_b_maj"):
                _enregistrer(enr["nom"], c)
                ui.notifier(f"« {enr['nom']} » mis à jour.")
                st.rerun()
            if st.button("Enregistrer sous…", key="pf_b_sous"):
                fenetre_enregistrer(c)
            if st.button("Annuler", icon=":material/undo:", key="pf_b_annuler",
                         help="Revenir aux paramètres enregistrés."):
                ui.ouvrir_portefeuille(enr["nom"])
                st.rerun()
    else:
        e = pf.ecart(enr, c["portefeuille"].weights)
        if e["entrees"] or e["sorties"]:
            with st.container(key="pf_bandeau", horizontal=True, vertical_alignment="center"):
                st.markdown(f":material/sync: **Les données ont changé depuis le {_date(enr['modifie_le'])}** : "
                            f"entrées {', '.join(e['entrees']) or 'aucune'} · "
                            f"sorties {', '.join(e['sorties']) or 'aucune'}.", width="stretch")
                if st.button("Mettre à jour", icon=":material/save:", key="pf_b_derive"):
                    _enregistrer(enr["nom"], c)
                    ui.notifier(f"« {enr['nom']} » mis à jour avec les données du jour.")
                    st.rerun()


# --------------------------------------------------- page Mes portefeuilles --
def _barre_secteurs(enr: dict) -> str:
    rep = pf.repartition_sectorielle(enr)
    if rep.empty:
        return ""
    couleurs = theme.SEQUENCE
    segments, legende = [], []
    for i, (secteur, poids) in enumerate(rep.items()):
        couleur = couleurs[i % len(couleurs)]
        segments.append(f'<span style="width:{poids * 100:.2f}%;background:{couleur}"></span>')
        if i < 3:
            legende.append(f'<span><i style="background:{couleur}"></i>{html.escape(str(secteur))} '
                           f'{poids:.0%}</span>')
    return (f'<div class="pf-barre">{"".join(segments)}</div>'
            f'<div class="pf-legende">{"".join(legende)}</div>')


def _carte(i: int, enr: dict, actif: str | None, modifie: bool) -> None:
    ouvert = enr["nom"] == actif
    badge = ('<span class="pf-badge modifie">Ouvert · modifié</span>' if ouvert and modifie else
             '<span class="pf-badge ouvert">Ouvert</span>' if ouvert else '<span class="pf-badge vide">.</span>')
    with st.container(key=f"pfc_{i}"):
        st.html(f'{badge}<div class="pf-nom">{html.escape(enr["nom"])}</div>'
                f'<div class="pf-resume">{html.escape(_resume(enr["parametres"]))}<br>'
                f'Enregistré le {_date(enr.get("modifie_le"))}</div>{_barre_secteurs(enr)}')
        a, b = st.columns([4, 1], vertical_alignment="center")
        with a:
            if ouvert:
                if st.button("Voir la vue d'ensemble", key=f"pf_voir_{i}", icon=":material/visibility:",
                             use_container_width=True):
                    _aller_vue()
            elif st.button("Ouvrir", key=f"pf_ouvrir_{i}", type="primary", icon=":material/open_in_new:",
                           use_container_width=True):
                _ouvrir(enr["nom"])
        with b:
            with st.popover("", icon=":material/more_horiz:", use_container_width=True,
                            help="Télécharger, renommer, supprimer"):
                compo = pf.composition(enr)
                st.download_button("Télécharger la composition", compo.to_csv(index=False).encode("utf-8-sig"),
                                   file_name=f"polaris_{pf._fichier(enr['nom']).stem}.csv",
                                   mime="text/csv", icon=":material/download:", type="tertiary",
                                   key=f"pf_csv_{i}")
                nouveau = st.text_input("Renommer", value=enr["nom"], max_chars=60, key=f"pf_nom_{i}")
                if st.button("Renommer", key=f"pf_ren_{i}", icon=":material/edit:",
                             disabled=nouveau.strip() in ("", enr["nom"])):
                    try:
                        pf.renommer(enr["nom"], nouveau)
                    except ValueError as erreur:
                        st.error(str(erreur))
                    else:
                        if ouvert:
                            st.session_state["portefeuille_actif"] = nouveau.strip()
                        ui.notifier(f"Renommé en « {nouveau.strip()} ».", ":material/edit:")
                        st.rerun()
                st.divider()
                if st.button("Supprimer", key=f"pf_sup_{i}", icon=":material/delete:", type="tertiary"):
                    fenetre_supprimer(enr["nom"])


def _guide() -> None:
    st.write("")
    etapes = [
        ("1", "Choisir", "Un nom, le nombre de titres, le filtre macro et, si tu veux, des secteurs ou des pays."),
        ("2", "Analyser", "Composition, expositions, effet des tilts macro, risque, puis backtest sur le passé."),
        ("3", "Enregistrer", "Le portefeuille est gardé ici : tu le rouvres en un clic, avec les données du jour."),
    ]
    colonnes = st.columns(3)
    for col, (num, titre, texte) in zip(colonnes, etapes):
        col.html(f'<div class="pf-etape"><b>{num}</b><h4>{titre}</h4><p>{texte}</p></div>')
    st.write("")
    _, milieu, _ = st.columns([1, 1.2, 1])
    if milieu.button("Créer mon premier portefeuille", type="primary", icon=":material/add:",
                     use_container_width=True, key="pf_premier"):
        fenetre_nouveau()


def page_mes_portefeuilles():
    gauche, droite = st.columns([5, 1.3], vertical_alignment="bottom")
    with gauche:
        st.title("Mes portefeuilles")
    liste = pf.lister()
    if liste:
        with droite:
            if st.button("Nouveau portefeuille", type="primary", icon=":material/add:",
                         use_container_width=True, key="pf_nouveau_haut"):
                fenetre_nouveau()
        st.caption("Ouvre un portefeuille pour l'analyser : toute la section Portefeuille "
                   "(vue d'ensemble, expositions, tilts, risque, backtest) le recalcule avec les données du jour.")
    else:
        st.caption("Un portefeuille réunit une sélection GARP, un réglage macro et des contraintes de poids. "
                   "Crée le premier en trois étapes.")
        _guide()
        return

    enr_actif = ui.portefeuille_actif()
    actif = enr_actif["nom"] if enr_actif else None
    modifie = enr_actif is not None and ui.est_modifie(enr_actif)
    if actif:
        # Bord vert pour la carte du portefeuille ouvert.
        rang = next(i for i, x in enumerate(liste) if x["nom"] == actif)
        couleur = theme.ALERTE if modifie else theme.ACCENT
        st.html(f"<style>.st-key-pfc_{rang} {{ border: 2px solid {couleur} !important; }}</style>")

    cartes = [*liste, None]
    for debut in range(0, len(cartes), 3):
        colonnes = st.columns(3)
        for col, enr in zip(colonnes, cartes[debut:debut + 3]):
            with col:
                if enr is None:
                    with st.container(key="pfc_nouveau", horizontal_alignment="center"):
                        if st.button("Nouveau portefeuille", icon=":material/add:", type="tertiary",
                                     key="pf_nouveau_carte"):
                            fenetre_nouveau()
                else:
                    _carte(liste.index(enr), enr, actif, modifie)
