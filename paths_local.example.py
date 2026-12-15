# -*- coding: utf-8 -*-
"""Modèle de chemins propres à une machine. À copier en paths_local.py et à compléter.

paths_local.py n'est pas versionné : il dit où vivent les données et les sorties de
simulation sur une machine donnée, ce qui ne regarde personne d'autre et ne serait valable
nulle part ailleurs. Tout nom défini ici l'emporte sur le défaut de config.py ; une variable
d'environnement du même nom l'emporte à son tour sur ce fichier.
"""

# Dossier contenant manuscript.tex et img/
DQ_PAPER = "/chemin/vers/le/manuscrit"

# Extractions MIMIC-IV (non redistribuables)
DQ_DATA = "/chemin/vers/les/donnees"

# Sorties de simulation : <dimension>/<outputs_...>/<scenario>.csv
DQ_BINARY_RESULTS = "/chemin/vers/resultats/binary"
DQ_BINARY_RESULTS_RERUN = "/chemin/vers/resultats/binary_rerun"
DQ_CONTINUOUS_RESULTS = "/chemin/vers/resultats/continuous"
DQ_CONTINUOUS_RESULTS_RERUN = "/chemin/vers/resultats/continuous_rerun"
DQ_SURVIVAL_RESULTS = "/chemin/vers/resultats/survival_j90"

# Entrees substituees du bras standardise
DQ_SCALED_INPUTS = "/chemin/vers/resultats/scaled_inputs"
