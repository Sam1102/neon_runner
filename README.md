# Neon Runner

Runner rythmique original à défilement automatique, avec une IA qui apprend à y jouer
par apprentissage par renforcement (DQN, ou PPO en option).

## Installation
```bash
cd ~/neon_runner
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Jouer
```bash
python play.py                 # niveau aléatoire
python play.py --seed 42       # niveau précis
```
Espace / ↑ / clic : sauter (maintenir pour enchaîner) · R : réessayer · N : nouveau niveau · Échap : quitter

## Obstacles
| obstacle | effet |
|---|---|
| pic | mortel au contact (au sol, sur un bloc, ou suspendu au plafond) |
| bloc | on peut marcher dessus, mais pas le percuter de face |
| trou | on tombe dedans |
| **pad de saut** (jaune) | propulse très haut : seul moyen de passer les murs de 3 de haut — ne saute pas par-dessus ! |
| **portail de gravité** (violet ^^ / vert vv) | on court au plafond, en évitant des pics suspendus, jusqu'au portail retour |
| **portail de vitesse** (orange >>> rapide / bleu > lent / gris >> normal) | change la vitesse, donc la longueur des sauts |

## Entraîner l'IA
```bash
python train.py                       # DQN, 3M étapes (--algo ppo pour comparer)
tensorboard --logdir runs            # courbes en direct (optionnel)
python watch.py                      # regarder la meilleure IA jouer, avec ses « pensées »
python watch.py --compare            # le même niveau joué à chaque étape de l'apprentissage
```
Toutes les 100k étapes, l'IA est évaluée sur 20 niveaux **qu'elle n'a jamais vus**.
Le meilleur modèle est sauvegardé dans `models/best.zip`.

## Fichiers
| fichier | rôle |
|---|---|
| `game.py`   | moteur : physique, collisions, génération procédurale (sans affichage, ~500k images/s) |
| `render.py` | affichage pygame |
| `play.py`   | mode joueur humain |
| `env.py`    | environnement Gymnasium (observation, action, récompense) |
| `train.py`  | entraînement PPO + évaluation |
| `watch.py`  | regarder l'IA |

## Comment l'IA « voit » le jeu
Elle ne voit pas l'image : elle reçoit 93 nombres. Il y a sa hauteur, sa vitesse verticale,
si elle touche le sol, le sens de la gravité et sa vitesse, puis, pour chacun des 8 prochains
obstacles, sa distance, sa hauteur, sa largeur, sa valeur (ex. vitesse d'un portail) et son type
(pic / bloc / trou / pad / portail de gravité / portail de vitesse). Elle choisit *sauter* ou *ne rien faire*
30 fois par seconde. Récompense : + progression, −1 en mourant, +2 en finissant.

## Idées pour aller plus loin
- Observation par pixels (CNN) au lieu des features : plus dur, mais plus « humain »
- Curriculum : commencer facile et augmenter la difficulté automatiquement
- Comparer PPO avec DQN, ou avec un algorithme génétique (NEAT)

L'ancienne IA (avant les pads et portails) est gardée dans `models/v1/`.
