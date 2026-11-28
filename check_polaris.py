"""Contrôle statique de livraison Polaris : aucun appel réseau ni exécution des modules."""
from pathlib import Path
import ast
import sys

root = Path(__file__).resolve().parent
files = [root / 'app.py', root / 'm4_backtest.py', root / 'polaris_lab' / 'm4_page.py', root / 'requirements.txt', root / 'README.md']
errors = []
for path in files:
    if not path.is_file():
        errors.append(f'ABSENT : {path.relative_to(root)}')
    else:
        print('OK present:', path.relative_to(root))
for path in root.rglob('*.py'):
    if path.name.startswith('._') or '.venv' in path.parts or 'venv' in path.parts:
        continue
    try:
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    except (SyntaxError, UnicodeError) as exc:
        errors.append(f'SYNTAXE : {path.relative_to(root)} : {exc}')

if (root / 'app.py').is_file():
    src = (root / 'app.py').read_text(encoding='utf-8-sig')
    for label, pattern in [('page M2', 'st.Page(render_macro_dashboard'),
                           ('page M3', 'st.Page(page_portfolio_integree'),
                           ('page M4', 'st.Page(page_backtesting')]:
        if pattern not in src:
            errors.append(f'NON RACCORDEE : {label} ({pattern})')
if (root / 'polaris_lab' / 'm4_page.py').is_file():
    src = (root / 'polaris_lab' / 'm4_page.py').read_text(encoding='utf-8-sig')
    if 'def _drawdowns(' not in src:
        print('NOTE : graphique drawdown absent (optionnel avant cette mise à jour)')

if errors:
    print('\nANOMALIES :')
    for err in errors:
        print('  -',err)
    sys.exit(1)
print('\nContrôle statique OK. Il reste à lancer pytest puis Streamlit en conditions réelles.')
