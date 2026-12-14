# Neural CDE : classification de séries temporelles avec observations manquantes

Projet de Deep Learning (M2 Computer and Network Systems, Université Paris-Saclay), réalisé en binôme par **Soumaiya Boughrara** et **Insaf Benali**.

Le projet étudie comment un **Neural CDE** (équation différentielle contrôlée, neuronale) se comporte face à des **observations manquantes**, par rapport à des réseaux GRU classiques. Il reprend et reproduit partiellement l'article de Kidger et al. (2020), *Neural Controlled Differential Equations for Irregular Time Series*.

## Problème

Les capteurs perdent parfois des mesures. Un GRU lit une grille régulière : un trou y devient une fausse valeur (souvent un zéro). Un Neural CDE interpole d'abord les observations en une **courbe continue**, puis fait évoluer son état le long de cette courbe : un trou devient un segment interpolé, pas une valeur inventée.

## Données et protocole

- **Données :** Free Spoken Digit Dataset (FSDD), 3000 enregistrements (2700 en train, 300 en test), 10 classes équilibrées, 8 kHz.
- **Entrées :** 13 coefficients MFCC par pas de 10 ms (environ 50 pas par chiffre).
- **Manques :** chaque pas de temps est supprimé avec une probabilité *p* (0 à 0,7), avec un masque à graine fixe pour que tous les modèles voient les mêmes trous.
- **Pas de fuite de données :** normalisation calculée sur le train uniquement, validation stratifiée (10 % du train), test utilisé seulement à la fin, 3 graines.
- **Modèles comparés :**
  - GRU naïf (valeurs manquantes remplacées par 0) ;
  - GRU-dt (reçoit en plus un indicateur d'observation et le temps écoulé) ;
  - Neural CDE (interpolation à différences arrière, solveur RK4).
- **Scénario A :** entraînement sans manques, test avec manques (panne après déploiement).
- **Scénario B :** entraînement avec le même taux de manques qu'au test.

## Résultats principaux

Précision au test (%, moyenne ± écart-type sur 3 graines).

**Scénario A (entraînement sans manques)**

| p (test) | GRU naïf | GRU-dt | Neural CDE |
|---|---|---|---|
| 0,0 | 98,1 ± 1,5 | 98,0 ± 0,3 | 95,1 ± 1,7 |
| 0,3 | 93,9 ± 1,8 | 93,3 ± 1,9 | 94,4 ± 1,3 |
| 0,5 | 84,9 ± 0,8 | 80,8 ± 3,9 | 92,6 ± 1,3 |
| 0,7 | 61,6 ± 2,5 | 55,8 ± 3,2 | **88,1 ± 2,5** |

**Scénario B (entraînement avec manques)**

| p | GRU naïf | GRU-dt | Neural CDE |
|---|---|---|---|
| 0,3 | 98,6 ± 0,4 | 97,4 ± 1,4 | 94,3 ± 2,3 |
| 0,5 | 97,2 ± 0,8 | 97,3 ± 1,8 | 96,1 ± 1,7 |
| 0,7 | 93,6 ± 1,6 | 94,0 ± 2,1 | 94,1 ± 0,7 |

**À retenir**

- Sans manques à l'entraînement, les GRU s'effondrent (environ 56 à 62 % à p = 0,7), alors que le Neural CDE garde 88 %.
- Si on entraîne les GRU avec des manques, ils **rattrapent** le Neural CDE. L'avantage du Neural CDE est donc la **robustesse quand le taux de manques en service est inconnu ou variable**, pas un gain à conditions égales.
- Le GRU-dt s'effondre malgré ses informations supplémentaires : pendant l'entraînement sans manques, son indicateur est constant, donc il apprend à l'ignorer. Un entraînement à taux de manques variés le fait passer de 55,8 % à 91,3 % à p = 0,7 (une seule graine).

## Expériences complémentaires (une graine)

- **Ablation :** sans le compteur d'observations, le Neural CDE perd toujours environ 7 points entre p = 0 et p = 0,7. L'information supplémentaire n'explique donc pas sa robustesse.
- **Solveurs :** RK4 (97,7 %, environ 42 s par époque), Euler (86 %, environ 20 s), point milieu (76 %). RK4 est conservé.
- **Surapprentissage :** 100 % en train contre 95,6 % en validation. Les régularisations légères testées n'ont pas apporté de gain net.

## Reproduction de l'article (Kidger et al., 2020)

- **Speech Commands (10 mots) :** Neural CDE à 89,5 ± 0,9 % (article : 89,8 ± 2,5), avec environ 8,5 fois moins de mémoire GPU que le GRU-Δt.
- **GRU-Δt :** instable (une graine sur trois apprend à 100 époques), ce qui reproduit la forte variance décrite dans l'article.
- **CharacterTrajectories (bonus, une graine, CPU) :** Neural CDE à 97,8 / 99,0 / 98,8 % pour 30 / 50 / 70 % de manques. Le GRU-Δt est très en dessous de l'article (56 à 68 %) : cet écart n'est pas expliqué.
- Reproduction partielle : 2 modèles sur 5, 3 graines au lieu de 5, 20 époques au lieu de 200.

## Limites

- Jeu de test de 300 exemples : un exemple vaut 0,33 point, donc les écarts de 1 à 2 points ne sont pas interprétables.
- Au plus 3 graines, pas de test statistique formel, hyperparamètres peu réglés.
- Le GRU est entraîné plus longtemps (40 époques) que le Neural CDE (8 à 12), ce qui biaise la comparaison sans manques.
- Manques isolés et aléatoires, pas de pannes en rafale ni de pertes par canal.
- Pas d'identifiant de locuteur : on mesure la généralisation à de nouveaux enregistrements, pas à de nouvelles voix.

## Pistes d'amélioration

- Pannes en rafale et manques par canal.
- Plus de graines et un test statistique.
- Étude des causes d'instabilité du GRU-Δt (initialisation, taux d'apprentissage).
- Adaptation à la prédiction de séries temporelles (décodeur sur un horizon futur).

## Utilisation

1. Cloner le dépôt et ouvrir le notebook `Projet_deeplearning_BENALI_BOUGHRARA.ipynb` (Jupyter, Colab ou VS Code).
2. Installer les dépendances utilisées dans le notebook (PyTorch, NumPy, librosa ou équivalent pour les MFCC, etc.). *[À vérifier et à compléter d'après la première cellule du notebook.]*
3. Télécharger le jeu de données FSDD (voir le notebook pour le lien) et exécuter les cellules dans l'ordre.

## Transparence

Des outils d'IA (Gemini, ChatGPT) ont été utilisés pour la structure du notebook et le débogage. Les questions de recherche, les protocoles et l'interprétation des résultats sont le travail des auteures.

## Référence

Kidger, P., Morrill, J., Foster, J., Lyons, T. (2020). *Neural Controlled Differential Equations for Irregular Time Series*. NeurIPS 2020.
