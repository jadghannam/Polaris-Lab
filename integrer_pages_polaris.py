# -*- coding: utf-8 -*-
"""Connecte les interfaces des membres 2 et 3 à l'app Polaris existante.
Lancer depuis la racine du projet: python integrer_pages_polaris.py
Crée une sauvegarde avant de modifier les fichiers concernés.
"""
from pathlib import Path
from datetime import datetime
import re
import shutil

ROOT = Path(__file__).resolve().parent
APP = ROOT / 'app.py'
MACRO = ROOT / 'polaris_module2' / 'macro' / 'macro_dashboard.py'
PORTFOLIO = ROOT / 'polaris_lab' / 'm3_page.py'
STAMP = datetime.now().strftime('%Y%m%d_%H%M%S')


def backup(path):
    target = path.with_name(path.name + '.backup_' + STAMP)
    shutil.copy2(path, target)
    print('Sauvegarde :', target.name)


if not (APP.is_file() and MACRO.is_file() and PORTFOLIO.is_file()):
    raise SystemExit('ERREUR : lancez ce script à côté de app.py (avec les deux modules présents).')

app = APP.read_text(encoding='utf-8-sig')
macro = MACRO.read_text(encoding='utf-8-sig')

# Le module 2 a été développé comme application autonome ; corriger l'import
# pour qu'il fonctionne également à travers polaris_module2.macro.
old_macro_import = 'from macro import macro_engine as me'
new_macro_import = 'from polaris_module2.macro import macro_engine as me'
if old_macro_import in macro:
    backup(MACRO)
    MACRO.write_text(macro.replace(old_macro_import, new_macro_import, 1), encoding='utf-8')
    print('Import du module macro adapté à l application commune.')
elif new_macro_import not in macro:
    raise SystemExit('Import macro inattendu : aucune modification, inspecter macro_dashboard.py.')

imports = '''from polaris_module2.macro.macro_dashboard import render_macro_dashboard
from polaris_lab.m3_page import render_portfolio_page
from polaris_lab import m3_portfolio
'''

wrapper = '''\n\n# -------------------- Raccordement de la page du membre 3 --------------------
@st.cache_data(ttl=6 * 3600, show_spinner="Calcul de la table GARP…")
def _m3_table_facteurs(convention: str, jeton: int):
    """Comme m3_app.py, évite les colonnes de prix Yahoo dupliquées."""
    univers = m1_data.get_universe()
    if univers.empty:
        return None
    if univers["ticker"].dropna().is_unique:
        return m1_garp.get_factor_table(convention=convention, rafraichir=jeton > 0)
    sources = m3_portfolio._charger_sources_facteurs(univers)
    return m1_garp.calculer_facteurs(
        univers, *sources, pd.Timestamp.today().normalize(), convention=convention
    )


def page_portfolio_integree():
    convention = barre_laterale()
    try:
        table = _m3_table_facteurs(convention, st.session_state.get("jeton", 0))
    except Exception as exc:
        st.error("Impossible de charger les données GARP pour le Portfolio Builder.")
        st.caption(str(exc))
        return
    render_portfolio_page(table, convention)
'''

changed = False
if 'from polaris_module2.macro.macro_dashboard import render_macro_dashboard' not in app:
    anchor = 'from polaris_lab import m1_data, m1_garp'
    if anchor not in app:
        raise SystemExit('Import principal introuvable dans app.py : modification manuelle nécessaire.')
    app = app.replace(anchor, anchor + '\n' + imports.rstrip(), 1)
    changed = True

if 'def page_portfolio_integree():' not in app:
    anchor = '\npages = ['
    if anchor not in app:
        raise SystemExit('Liste pages introuvable dans app.py.')
    app = app.replace(anchor, wrapper + anchor, 1)
    changed = True

# Ne toucher ni au membre 1 ni à la page Backtesting déjà intégrée.
replacements = [
    ('Macro Dashboard', 'render_macro_dashboard'),
    ('Portfolio & Risk', 'page_portfolio_integree'),
]
for name, func in replacements:
    # Ancien st.Page(a_integrer(...), title=..., icon=...) du dépôt.
    pattern = r'st\.Page\(a_integrer\("' + re.escape(name) + r'"[\s\S]*?\),\s*title="' + re.escape(name) + r'",\s*icon="([^"]+)"\)'
    app, n = re.subn(pattern, lambda m: f'st.Page({func}, title="{name}", icon="{m.group(1)}")', app, count=1)
    if n:
        changed = True
        print('Page raccordée :', name)
    elif re.search(r'st\.Page\(\s*' + re.escape(func) + r'\s*,\s*title="' + re.escape(name) + '"', app):
        print('Déjà intégrée :', name)
    else:
        raise SystemExit(f'Navigation de « {name} » non reconnue : app.py non modifié.')

if changed:
    # Valider AVANT d'écrire app.py.
    compile(app, str(APP), 'exec')
    backup(APP)
    APP.write_text(app, encoding='utf-8')
    print('app.py mis à jour, syntaxe validée.')
else:
    print('Aucune modification nécessaire dans app.py.')

if 'st.Page(page_backtesting' in app:
    print('Backtesting : connexion existante préservée.')
else:
    print('Note : vérifier séparément votre page Backtesting.')

print('Terminé. Lancer : python -m streamlit run app.py')
