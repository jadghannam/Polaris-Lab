# -*- coding: utf-8 -*-
"""
Robot de rechauffage de l'application en ligne (Streamlit Community Cloud).

Il ouvre l'application dans un vrai navigateur sans ecran, comme un visiteur :
- si Streamlit l'a mise en veille, il clique sur le bouton de reveil ;
- il attend que chaque page ait fini de charger, ce qui remplit le cache du
  serveur (comptes des 600 societes, cours, series macro, ETF sectoriels).

Le visiteur suivant trouve alors des donnees deja chargees. Le robot ne
modifie rien : ni le code, ni les donnees, ni les portefeuilles enregistres.

Lance par .github/workflows/reveil.yml (toutes les 3 heures et apres chaque
push). En local :
    python -m pip install playwright && python -m playwright install chromium
    python .github/scripts/reveil_app.py
"""

from __future__ import annotations

import os
import sys
import time

from playwright.sync_api import Page, sync_playwright

URL = os.environ.get("POLARIS_URL", "https://polaris-lab.streamlit.app").rstrip("/")

# Pages a ouvrir : l'accueil charge la table GARP et le regime macro ; les
# autres ont leurs propres telechargements a la premiere ouverture.
PAGES = ["", "page_diagnostic", "page_robustesse", "page_vue_ensemble", "page_risque"]

ATTENTE_MAX_PREMIERE = 20 * 60   # secondes : demarrage a froid complet (pire cas)
ATTENTE_MAX_PAGE = 6 * 60        # secondes : pages suivantes


def journal(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def reveiller_si_endormie(page: Page) -> None:
    """Page de veille de Streamlit : bouton « Yes, get this app back up! »."""
    bouton = page.get_by_role("button", name="Yes, get this app back up!")
    try:
        bouton.wait_for(timeout=8_000)
    except Exception:                                   # noqa: BLE001
        return                                          # pas en veille
    journal("Application en veille : réveil demandé.")
    bouton.click()


def etat_application(page: Page) -> dict:
    """Etat de la page Streamlit, lue dans le cadre de l'application."""
    cadre = page.frame_locator('iframe[title="streamlitApp"]')
    try:
        return cadre.locator("body").evaluate("""() => {
            const app = document.querySelector('[data-testid="stApp"]');
            const contenu = document.querySelector('[data-testid="stMainBlockContainer"]');
            return {
                etat: app ? app.getAttribute('data-test-script-state') : null,
                spinners: document.querySelectorAll('[data-testid="stSpinner"]').length,
                // Seulement la barre du premier chargement des donnees.
                progression: [...document.querySelectorAll('[data-testid="stProgress"]')]
                    .map(e => e.innerText).filter(t => /comptes|chargement/i.test(t)).join(' '),
                erreurs: [...document.querySelectorAll('[data-testid="stException"], [data-testid="stAlertContentError"]')]
                    .map(e => e.innerText.slice(0, 200)),
                texte: contenu ? contenu.innerText.length : 0,
            };
        }""", timeout=10_000)
    except Exception:                                   # noqa: BLE001
        return {"etat": None, "spinners": 0, "progression": "", "erreurs": [], "texte": 0}


def attendre_fin(page: Page, attente_max: int) -> tuple[bool, dict]:
    """Attend que le script de la page soit termine, sans chargement en cours."""
    debut, dernier, stable = time.monotonic(), "", 0
    while time.monotonic() - debut < attente_max:
        e = etat_application(page)
        if e["progression"] and e["progression"] != dernier:
            journal(f"  {e['progression']}")
            dernier = e["progression"]
        fini = e["etat"] == "notRunning" and e["spinners"] == 0 and e["texte"] > 40
        stable = stable + 1 if fini else 0
        if stable >= 2:                                 # deux lectures de suite : vraiment fini
            return True, e
        time.sleep(5)
    return False, etat_application(page)


def main() -> int:
    echecs = 0
    with sync_playwright() as p:
        navigateur = p.chromium.launch()
        page = navigateur.new_page(viewport={"width": 1440, "height": 900})
        for i, chemin in enumerate(PAGES):
            adresse = f"{URL}/{chemin}"
            journal(f"Ouverture de {adresse}")
            t0 = time.monotonic()
            page.goto(adresse, wait_until="domcontentloaded", timeout=120_000)
            reveiller_si_endormie(page)
            ok, e = attendre_fin(page, ATTENTE_MAX_PREMIERE if i == 0 else ATTENTE_MAX_PAGE)
            duree = time.monotonic() - t0
            if not ok:
                echecs += 1
                journal(f"  Toujours en chargement après {duree:.0f} s (état : {e}).")
            elif e["erreurs"]:
                echecs += 1
                journal(f"  Chargée en {duree:.0f} s, avec un message d'erreur : {e['erreurs']}")
            else:
                journal(f"  Prête en {duree:.0f} s.")
        navigateur.close()
    journal("Terminé." if not echecs else f"Terminé avec {echecs} page(s) à vérifier.")
    return 1 if echecs else 0


if __name__ == "__main__":
    sys.exit(main())
