# -*- coding: utf-8 -*-
"""Tous les emplacements que le pipeline lit ou écrit, résolus en un seul endroit.

Chaque chemin est cherché à trois endroits, dans cet ordre : une variable d'environnement, un
`paths_local.py` placé à côté de ce fichier, puis un défaut sous le dépôt. Les deux premiers
sont la façon dont un lecteur pointe le code vers ses propres copies des données ; le
troisième n'est qu'un point de chute, pour qu'un chemin non renseigné échoue avec un message
nommant la variable plutôt qu'avec un FileNotFoundError au fond d'un script.

`paths_local.py` n'est pas versionné. Il existe pour qu'une machine qui tourne garde ses
emplacements absolus sans que ceux-ci soient publiés. Un modèle se trouve dans
`paths_local.example.py`.

Les dossiers de résultats sont les sorties de simulation, un dossier par couple
(dimension, scénario) tel que les runners l'écrivent. La racine de survie est celle de la
relance à 90 jours : horizon au 90e jour depuis l'admission en réanimation, landmark à
24 heures.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Les modules se citent par leur nom (`import make_s2_grid`, `import analyse_stats_v2`),
# parce que cinq scripts s'importent ainsi et qu'un renommage pour la forme casserait le code
# qui produit les chiffres. Importer config suffit donc a rendre les trois dossiers visibles.
for _d in (ROOT, ROOT / "analyse", ROOT / "report"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

try:
    import paths_local as _local
except ImportError:                     # un depot neuf n'en a pas : les defauts s'appliquent
    _local = None


def _p(name, default):
    """Variable d'environnement, puis paths_local, puis le defaut sous le depot."""
    v = os.environ.get(name)
    if v:
        return Path(v)
    if _local is not None and hasattr(_local, name):
        return Path(getattr(_local, name))
    return ROOT / default


def need(path, name):
    """A appeler avant de lire : dit quelle variable fixer plutot que de planter plus loin."""
    if not Path(path).exists():
        raise SystemExit(
            "{} est introuvable.\n"
            "Fixez {} dans l'environnement, ou dans paths_local.py "
            "(voir paths_local.example.py).".format(path, name))
    return Path(path)


# ---- le manuscrit et ses images -------------------------------------------------
# Le dossier qui contient manuscript.tex et img/. Les scripts de report/ y ecrivent.
PAPER = _p("DQ_PAPER", "paper")
IMG = PAPER / "img"

# ---- resultats de simulation, une racine par issue ------------------------------
# Chaque racine contient <dimension>/<outputs_...>/<scenario>.csv
BINARY_RESULTS = _p("DQ_BINARY_RESULTS", "results/binary")
BINARY_RESULTS_RERUN = _p("DQ_BINARY_RESULTS_RERUN", "results/binary_rerun")
CONTINUOUS_RESULTS = _p("DQ_CONTINUOUS_RESULTS", "results/continuous")
CONTINUOUS_RESULTS_RERUN = _p("DQ_CONTINUOUS_RESULTS_RERUN", "results/continuous_rerun")
SURVIVAL_RESULTS = _p("DQ_SURVIVAL_RESULTS", "results/survival_j90")

# ---- bras standardise du binaire -----------------------------------------------
# Entrees substituees produites par simulate/standardised/build_scaled_inputs.py :
# un dossier par dimension, un CSV par scenario.
SCALED_INPUTS = _p("DQ_SCALED_INPUTS", "results/scaled_inputs")

# ---- donnees d'entree ----------------------------------------------------------
# Extractions MIMIC-IV. Non redistribuables : a reconstruire depuis MIMIC-IV.
DATA = _p("DQ_DATA", "data")

# ---- sorties d'analyse ---------------------------------------------------------
STATS_OUT = _p("DQ_STATS_OUT", "stats_results")

__all__ = ["ROOT", "PAPER", "IMG", "DATA", "STATS_OUT", "SCALED_INPUTS",
           "BINARY_RESULTS", "BINARY_RESULTS_RERUN", "CONTINUOUS_RESULTS",
           "CONTINUOUS_RESULTS_RERUN", "SURVIVAL_RESULTS", "need"]
