# LexCommande : assistant RAG sur le Code de la commande publique

[![CI](https://github.com/rziiaa/legal-rag-assistant/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/rziiaa/legal-rag-assistant/actions/workflows/ci.yml)

LexCommande répond aux questions sur le **Code de la commande publique** en citant les articles qui
justifient chaque réponse, et **refuse de répondre** quand il ne trouve pas de source suffisante.

> **Ce n'est pas un conseil juridique.** Les réponses peuvent être incomplètes ou fausses, et les textes
> évoluent. Vérifiez toujours sur [Légifrance](https://www.legifrance.gouv.fr).

Projet personnel de portfolio (IA générative, RAG, évaluation, industrialisation).

![Démonstration : une question avec sa réponse citée, puis une question hors sujet refusée](docs/demo.gif)

## État d'avancement

Version 1.0. La chaîne complète fonctionne, de l'archive officielle à la réponse citée : en ligne de
commande, par une API web (FastAPI) lançable dans Docker et par une interface web. La recherche et les
réponses générées sont évaluées sur un jeu de test, les évaluations sont suivies dans MLflow, un
échantillon du corpus est vérifié contre l'API Légifrance, et la CI lance le lint et les tests à chaque
modification.

| Jalon | Contenu | État |
| --- | --- | --- |
| 1 | Cadrage, architecture | Fait |
| 2 | Téléchargement, extraction et découpage du corpus par article, avec versions | Fait |
| 3 | PostgreSQL, recherche par mots-clés | Fait |
| 4 | Recherche vectorielle (3 modèles), hybride, reranking | Fait |
| 5 | Génération avec citations et refus, modèle local ou API | Fait |
| 6 | Jeu de test et évaluation comparative | Fait |
| 7 | API FastAPI, Docker, suivi MLflow | Fait |
| 7 bis | Interface web | Fait |
| 8 | CI, vérification PISTE, publication | Fait (v1.0.0) |

Tous les chiffres publiés ici viennent de nos mesures, sur le jeu de test décrit plus bas.

## Comment ça marche (vue d'ensemble)

1. **Préparer** : on télécharge les textes officiels (base LEGI de la DILA), on extrait le Code de la
   commande publique, on le découpe **article par article** en gardant **toutes les versions** et leurs dates.
2. **Chercher** : la question est comparée aux articles par mots-clés et par sens, puis les meilleurs
   résultats sont reclassés.
3. **Décider** : si les articles trouvés ne suffisent pas, l'assistant refuse.
4. **Rédiger** : sinon, un modèle de langage répond en s'appuyant uniquement sur ces articles.
5. **Contrôler** : un programme vérifie que chaque article cité fait partie des articles retrouvés.

Par défaut, seule la version d'un article applicable à la date du corpus est utilisée. Une version
s'applique à une date `d` si `date_debut <= d < date_fin`, sauf les versions « mort-nées »
(`MODIFIE_MORT_NE`), jamais entrées en vigueur, qui sont toujours exclues. Le contrôle
`python -m lra.ingest.check` vérifie qu'aucun article n'a plus d'une version applicable.

## Architecture technique

| Étape | Choix | Remarque |
| --- | --- | --- |
| Corpus | Archive LEGI de la DILA, 1 article = 1 passage | Toutes les versions gardées, filtre par date |
| Stockage | PostgreSQL 17 + pgvector, dans Docker | Une seule base pour texte, plein texte, vecteurs et filtre de dates (voir plus bas) |
| Mots-clés | Plein texte PostgreSQL (français, accents ignorés), mots reliés par OU | Score `ts_rank_cd`, ce n'est pas du BM25 |
| Vecteurs | `BAAI/bge-m3`, `Qwen/Qwen3-Embedding-0.6B`, `intfloat/multilingual-e5-large` | Recherche exacte (cosinus), sans index approximatif |
| Hybride | Reciprocal Rank Fusion (k = 60) | Fusion par rangs, pas par scores |
| Reranking | `BAAI/bge-reranker-v2-m3` sur les 30 meilleurs candidats | Score ramené entre 0 et 1 |
| Génération | Local via Ollama (`ministral-3:3b` par défaut, `qwen3:4b`, `qwen3:8b`) ou API Groq | Sortie JSON imposée par schéma |
| Contrôle | Code Python, pas le modèle | Un article cité absent des passages fournis est invalide |
| Service | FastAPI, interface web, Docker (CPU ou GPU) | Journal des requêtes et des retours dans PostgreSQL |
| Suivi | MLflow (base SQLite locale) | Import des fichiers de résultats, qui restent la référence |
| Qualité | pytest, ruff, GitHub Actions | Tests d'intégration sur une base pgvector jetable |

**Pourquoi PostgreSQL + pgvector plutôt qu'une base vectorielle dédiée.** Le corpus compte 2 433
versions d'articles : la recherche exacte sur tous les vecteurs prend moins de 30 ms, sans index
approximatif. Le filtre de dates, la recherche plein texte et les vecteurs vivent dans la même base et la
même requête SQL, et supprimer une version d'article supprime ses vecteurs. Une base vectorielle dédiée
se justifierait à partir de millions de vecteurs ; pgvector propose aussi un index HNSW si le corpus
grandit.

## Résultats : recherche des articles

Mesures sur la partie **test** du jeu de test : 26 questions avec réponse dans le Code. Pour chaque
méthode, part des questions où le bon article est retrouvé, avec un intervalle de confiance à 95 %
(bootstrap, 2 000 tirages). Corpus au 8 novembre 2026, commit `9a4ea1e`, carte graphique RTX 3060 Ti.

| Méthode | hit@1 | hit@5 | hit@10 | recall@10 | MRR | Latence médiane |
| --- | --- | --- | --- | --- | --- | --- |
| Mots-clés (plein texte PostgreSQL) | 0,04 [0,00-0,12] | 0,27 [0,12-0,46] | 0,35 [0,15-0,54] | 0,38 [0,21-0,58] | 0,18 [0,08-0,30] | 31 ms |
| Vecteurs bge-m3 | 0,35 [0,15-0,54] | **0,81** [0,65-0,96] | 0,81 [0,65-0,96] | 0,83 [0,69-0,94] | 0,65 [0,51-0,78] | 18 ms |
| Vecteurs Qwen3-Embedding-0.6B | 0,42 [0,23-0,62] | 0,77 [0,62-0,92] | 0,81 [0,65-0,96] | 0,83 [0,69-0,94] | 0,68 [0,54-0,82] | 28 ms |
| Vecteurs multilingual-e5-large | 0,31 [0,15-0,50] | 0,73 [0,54-0,88] | 0,73 [0,54-0,88] | 0,75 [0,60-0,88] | 0,57 [0,42-0,72] | 18 ms |
| Hybride (RRF mots-clés + bge-m3) | 0,19 [0,04-0,35] | 0,65 [0,46-0,85] | 0,73 [0,54-0,88] | 0,77 [0,62-0,90] | 0,43 [0,30-0,56] | 52 ms |
| Hybride + reranking bge-reranker-v2-m3 | 0,42 [0,23-0,62] | 0,77 [0,58-0,92] | **0,88** [0,77-1,00] | **0,90** [0,81-0,98] | **0,70** [0,56-0,85] | 317 ms |

hit@k : le bon article est dans les k premiers résultats (pour une question qui demande plusieurs
articles, il faut les trouver tous). recall@10 : part des articles attendus retrouvés. MRR : moyenne de
1 / rang du premier bon article.

**Ce qui est démontré** (écarts appariés sur les mêmes questions, intervalle à 95 % qui exclut zéro) :

- toutes les méthodes par le sens battent les mots-clés, de +0,38 à +0,54 sur hit@5 ;
- l'hybride fait moins bien que les vecteurs bge-m3 seuls (MRR -0,22, intervalle [-0,38 ; -0,06]) : sur
  ce corpus, la recherche par mots-clés favorise les longs articles d'adaptation outre-mer, qui
  contiennent presque tous les mots du Code, et dégrade la fusion.

**Ce qui n'est pas démontré** : l'écart entre bge-m3, Qwen3 et le reranking. Par exemple, reranking
contre bge-m3 sur hit@10 : +0,08, intervalle [0,00 ; +0,19]. Avec 26 questions, ces méthodes ne se
départagent pas.

Détail par question et par méthode : `eval/runs/`. Pour reproduire :

```bash
python -m lra.eval.retrieval --split test --methods keyword vector:bge-m3 vector:qwen3-0.6b vector:e5-large hybrid:bge-m3 rerank:bge-m3
```

## Résultats : réponses générées

Même partie **test** : 40 questions, dont 26 avec réponse et 14 sans réponse (10 hors sujet, 4 pièges).
Tous les modèles reçoivent exactement les mêmes 5 articles (hybride + reranking, calculés une seule fois)
et le même prompt (`prompts/answer_v1.md`). Les modèles locaux tournent via Ollama sur une RTX 3060 Ti,
seuls sur la carte graphique.

**Sans seuil de refus** (le modèle décide seul de refuser) :

| Modèle | Réponse correcte | Correcte ou partielle | Cite l'article attendu | Refus injustifié | Refus justifié | Bonne décision répondre / refuser | Latence médiane |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3.8-27b (API Groq) | **0,69** [0,50-0,85] | **0,81** [0,65-0,96] | **0,85** [0,69-0,96] | 0,08 [0,00-0,19] | **1,00** [1,00-1,00] | **0,95** [0,87-1,00] | non mesurée |
| ministral-3:3b (local) | 0,58 [0,38-0,77] | 0,73 [0,54-0,88] | 0,77 [0,62-0,92] | 0,04 [0,00-0,12] | 0,86 [0,64-1,00] | 0,93 [0,82-1,00] | 1,3 s |
| qwen3:4b (local) | 0,54 [0,35-0,73] | 0,69 [0,50-0,85] | 0,69 [0,50-0,85] | 0,00 [0,00-0,00] | 0,14 [0,00-0,36] | 0,70 [0,55-0,85] | 1,4 s |
| qwen3:8b (local) | 0,50 [0,31-0,69] | 0,73 [0,54-0,88] | 0,77 [0,62-0,92] | 0,08 [0,00-0,19] | 0,93 [0,79-1,00] | 0,93 [0,82-1,00] | 1,8 s |

**Avec un seuil de refus de 0,1** sur le score du reranker, choisi sur la partie dev :

| Modèle | Réponse correcte | Refus injustifié | Refus justifié | Bonne décision répondre / refuser |
| --- | --- | --- | --- | --- |
| qwen3.8-27b (API Groq) | 0,62 [0,42-0,81] | 0,15 [0,04-0,31] | 1,00 [1,00-1,00] | 0,89 [0,79-0,97] |
| ministral-3:3b (local) | 0,50 [0,31-0,69] | 0,12 [0,00-0,23] | 0,86 [0,64-1,00] | 0,88 [0,75-0,97] |
| qwen3:4b (local) | 0,50 [0,31-0,69] | 0,08 [0,00-0,19] | 0,64 [0,43-0,86] | 0,82 [0,70-0,93] |
| qwen3:8b (local) | 0,46 [0,27-0,65] | 0,15 [0,04-0,31] | 0,93 [0,79-1,00] | 0,88 [0,78-0,97] |

Aucune réponse sans citation valide, pour aucun modèle, avec ou sans seuil.

**Ce qu'on en retient :**

- **Refuser à bon escient dépend surtout du modèle.** qwen3:4b ne refuse presque jamais (0,14) ; les trois
  autres suivent la consigne de refus (0,86 à 1,00). C'est le seul écart net entre modèles.
- **Le seuil de refus calibré sur dev ne se généralise pas.** Il aide qwen3:4b (bonnes décisions de 0,70 à
  0,82) mais dégrade les trois autres modèles, en ajoutant des refus injustifiés. La partie dev ne compte
  que 20 questions, dont 7 sans réponse, et 0,1 y était à égalité avec 0,2 : trop peu pour fixer un seuil
  fiable. Hypothèse, à confirmer sur un jeu plus grand : un seuil global ne sert que de filet de sécurité
  pour un modèle qui refuse mal. Nous ne l'avons pas réajusté après avoir vu ces résultats, pour ne pas
  régler le système sur le test.
- **Les écarts de réponses correctes ne sont pas démontrés** : les intervalles de 0,50 à 0,69 se
  chevauchent largement. Le modèle de 27 milliards de paramètres est en tête sur tous les indicateurs,
  sans écart significatif sur 26 questions.
- **La latence Groq n'est pas publiée** pour ce lancement : la mesure incluait les pauses imposées par les
  limites de débit du plan gratuit. Le code ne mesure plus désormais que la requête utile.

**Comment la justesse est jugée.** Le code ne sait pas si « 25 000 euros » est juste. Un modèle juge
(`openai/gpt-oss-120b` via Groq, prompt `prompts/judge_v1.md`) compare chaque réponse à la réponse de
référence et la classe correcte, partielle ou fausse. Pour vérifier ce juge, 20 réponses tirées au hasard
ont été classées à la main sans voir son verdict : **accord de 85 %, kappa de Cohen 0,72** (accord
substantiel). Sur les 3 désaccords, le juge a classé « partielle » deux réponses fausses à la main (une
condition inventée, un motif oublié) et une réponse correcte à la main. Il est donc un peu indulgent
sur les erreurs de fond, et les taux de réponses fausses ci-dessus peuvent être légèrement sous-estimés.
Détail : `eval/runs/review_20261202-011155.csv`.

Pour reproduire, voir l'aide de `python -m lra.eval.generation --help` : recherche, génération par modèle,
juge, calibrage, rapport et contrôle humain.

## Jeu de test

60 questions dans `eval/questions.jsonl` :

| Catégorie | Nombre | Description |
| --- | --- | --- |
| Directes | 13 | vocabulaire proche du texte |
| Reformulées | 14 | formulées comme un agent ou une entreprise, avec d'autres mots |
| Plusieurs articles | 8 | la réponse demande tous les articles listés |
| Dépendantes de la date | 4 | posées à une date passée : la bonne réponse dépend de la version alors en vigueur |
| Hors sujet | 10 | autres domaines du droit : refus attendu |
| Pièges | 11 | proches du sujet, mais le Code ne contient pas la réponse : refus attendu |

Un tiers des questions (**dev**, 20) sert à régler le système, par exemple le seuil de refus ; les deux
tiers restants (**test**, 40) servent uniquement à la mesure. Répartition aléatoire par catégorie, graine
fixe.

Chaque question avec réponse porte l'article attendu, une réponse de référence et un extrait du texte qui
la justifie. Les questions ont été **rédigées avec l'aide d'une IA** à partir du corpus. Chaque extrait a
été vérifié automatiquement dans la version de l'article applicable à la date de la question, et les
absences de réponse des pièges ont été vérifiées par recherche dans le corpus. Trois questions ont été
relues à la main ; les autres ne l'ont pas été (champ `validation`). C'est une limite : un jeu écrit à
partir du texte peut reprendre son vocabulaire et avantager les mots-clés.

## Prérequis

- Python 3.11 ou plus, Git, Docker
- Environ 2 Go d'espace disque pour l'archive des textes, et environ 6 Go pour les modèles
- Pour les embeddings et le reranking : une carte graphique NVIDIA est conseillée (testé sur RTX 3060 Ti,
  8 Go), le processeur seul fonctionne mais plus lentement
- Pour la génération locale : [Ollama](https://ollama.com) ; pour l'option API : une clé
  [Groq](https://console.groq.com)

## Installation

```bash
git clone https://github.com/rziiaa/legal-rag-assistant.git
cd legal-rag-assistant
python -m venv .venv
```

Linux / macOS :

```bash
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```

Windows (PowerShell) :

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

Dans la suite, remplacez `python` par le Python de votre environnement virtuel.

## Construire le corpus

Les données ne sont pas versionnées dans le dépôt : chacun les télécharge à la source.

**1. Télécharger l'archive globale LEGI** (environ 1,2 Go). Le nom du fichier change à chaque nouveau
stock : consultez la liste sur <https://echanges.dila.gouv.fr/OPENDATA/LEGI/>.

```bash
mkdir -p data/raw
curl -L -C - -o data/raw/Freemium_legi_global_20261108-140000.tar.gz \
  https://echanges.dila.gouv.fr/OPENDATA/LEGI/Freemium_legi_global_20261108-140000.tar.gz
```

Sous PowerShell, utilisez `curl.exe` au lieu de `curl`.

**2. Extraire le Code de la commande publique** (lit l'archive deux fois, plusieurs minutes) :

```bash
python scripts/extract_code.py data/raw/Freemium_legi_global_20261108-140000.tar.gz --out data/ccp
```

Le script repère le code par son titre, copie ses fichiers dans `data/ccp/` et écrit un rapport dans
`data/ccp/report.txt`.

**3. Construire le corpus** :

```bash
python -m lra.ingest.build --ccp-dir data/ccp --out data/corpus \
  --archive-name Freemium_legi_global_20261108-140000.tar.gz --sha256 <empreinte SHA-256 de l'archive>
```

Fichiers produits dans `data/corpus/` :

| Fichier | Contenu |
| --- | --- |
| `articles.jsonl` | Une ligne par version d'article : numéro, état, dates, hiérarchie, texte, note, liens vers les autres versions |
| `corpus_meta.json` | Source, licence, nom, date et empreinte de l'archive |
| `audit.json` | Comptages de contrôle à relire avant d'utiliser le corpus |

Contrôle des versions à la date du corpus (aucun article ne doit avoir deux versions applicables) :

```bash
python -m lra.ingest.check --corpus data/corpus
```

## Base de données et recherche

**1. Démarrer PostgreSQL et charger le corpus.** Copier `.env.example` en `.env` ; si le port 5432 est
déjà pris, changer `POSTGRES_PORT` et le port de `DATABASE_URL`. Sous Windows, garder `127.0.0.1` dans
`DATABASE_URL` : avec `localhost`, chaque connexion peut prendre plusieurs dizaines de secondes.

```bash
docker compose up -d
python -m lra.db.load --corpus data/corpus
```

**2. Installer les modèles d'embedding.** PyTorch s'installe à part, selon la machine : voir
<https://pytorch.org/get-started/locally/>. Puis :

```bash
python -m pip install -e ".[dev,embed]"
python -m lra.embeddings.index --config bge-m3
```

**3. Chercher :**

```bash
python -m lra.retrieval.keyword "durée maximale d'un accord-cadre"
python -m lra.retrieval.vector "durée maximale d'un accord-cadre" --config bge-m3
python -m lra.retrieval.hybrid "durée maximale d'un accord-cadre"
python -m lra.retrieval.rerank "durée maximale d'un accord-cadre"
```

## Générer une réponse citée

Modèle local, après `ollama pull qwen3:4b` :

```bash
python -m lra.generation.answer "Quelle est la durée maximale d'un accord-cadre ?" --llm qwen3:4b
```

Option API, après avoir mis `GROQ_API_KEY` dans `.env` :

```bash
python -m lra.generation.answer "Quelle est la durée maximale d'un accord-cadre ?" --llm groq:qwen/qwen3.8-27b
```

La sortie JSON indique la réponse, les articles cités, les citations invalides, un éventuel refus et son
motif, la version du prompt, le modèle, la latence et le nombre de tokens.

## API web

L'API sert la même chaîne que la ligne de commande : recherche hybride, reranking, puis génération.

```bash
python -m pip install -e ".[embed,api]"
uvicorn lra.api.app:app --host 127.0.0.1 --port 8000
```

Interface web : http://127.0.0.1:8000. Documentation interactive : http://127.0.0.1:8000/docs

| Route | Rôle |
| --- | --- |
| `GET /` | Interface web |
| `GET /health` | État de la base, date du corpus, modèles chargés ou non |
| `POST /search` | Articles les plus pertinents, sans génération : `{"query": "...", "k": 10, "as_of": "2026-11-08"}` |
| `POST /ask` | Réponse citée ou refus : `{"question": "...", "as_of": "2026-11-08"}` |
| `POST /feedback` | Retour sur une réponse : `{"query_id": "...", "rating": "up"}` (ou `"down"`, avec `comment` facultatif) |
| `GET /stats?days=7` | Nombre de questions, taux de refus, latence (médiane et 95e centile), coût, retours |

`as_of` est facultatif : par défaut, la date du corpus. Chaque réponse renvoie un `query_id`, les articles
cités avec leur lien Légifrance, les passages fournis au modèle, les temps de recherche et de génération,
et un avertissement rappelant que ce n'est pas un conseil juridique.

Réglages, dans `.env` :

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `LRA_LLM` | `ministral-3:3b` | Modèle de génération. Par défaut, le meilleur modèle local au jalon 6 sur le taux de bonnes décisions (0,93). `groq:qwen/qwen3.8-27b` pour l'API Groq |
| `LRA_REFUSAL_THRESHOLD` | vide | Seuil de refus avant le modèle. Vide par défaut : le seuil calibré (0,1) n'aidait que `qwen3:4b` |
| `LRA_PRICE_INPUT_PER_MTOK`, `LRA_PRICE_OUTPUT_PER_MTOK` | vides | Prix en dollars par million de jetons d'un modèle hébergé, pour estimer le coût |
| `LRA_PRELOAD_MODELS` | vide | `1` pour charger les modèles au démarrage plutôt qu'à la première question |
| `OLLAMA_HOST_URL` | `http://127.0.0.1:11434` | Adresse d'Ollama |

### Lancer l'API avec Docker

La base et l'API tournent dans Docker, Ollama reste sur la machine hôte. Le corpus doit déjà être chargé
dans la base et indexé (sections précédentes).

```bash
docker compose --profile api up -d --build
docker compose logs -f api
```

Sans `--profile api`, `docker compose up -d` ne lance que la base, comme avant. Au premier démarrage, l'API
télécharge les modèles d'embedding et de reranking (plusieurs Go) dans le volume `models`, puis les garde.
L'API répond quand le journal affiche `Application startup complete`, sur http://127.0.0.1:8000/docs.

Par défaut, l'image utilise torch en version CPU : plus légère, elle tourne sur toute machine, mais la
recherche est plus lente. Avec une carte NVIDIA (pilote compatible CUDA 13 ; sous Windows, Docker Desktop
avec WSL 2) :

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile api up -d --build
```

Dans le conteneur, la base est jointe par son nom de service (`db:5432`) et Ollama par
`host.docker.internal:11434`. Les autres réglages (`LRA_LLM`, `GROQ_API_KEY`...) viennent de `.env`.

### Interface web

Une seule page HTML, servie par l'API, sans framework ni dépendance : on pose une question (avec une date
d'applicabilité facultative) et on obtient la réponse, les articles cités avec leur lien Légifrance, les
passages consultés, les temps de recherche et de génération, et des boutons utile / pas utile qui
alimentent `/feedback`. Un refus est affiché comme tel, avec son motif. Les textes du modèle sont insérés
comme du texte, jamais comme du HTML. La page suit le thème clair ou sombre du système.

**Journalisation.** Chaque appel à `/ask` et `/search` est enregistré dans la table `query_log` (question,
modèle, version du prompt, refus et motif, articles cités, score, temps de recherche, de génération et
total, jetons, coût) et écrit en une ligne JSON sur la sortie standard. Les retours vont dans la table
`feedback`. Le coût vaut 0 pour un modèle local. Pour un modèle hébergé, il reste vide tant que ses prix ne
sont pas renseignés : on ne suppose aucun tarif. Les questions posées restent dans la base locale, rien
n'est envoyé ailleurs, sauf au fournisseur du modèle si l'option API est choisie.

## Suivi des évaluations (MLflow)

Les fichiers de `eval/runs/` restent la référence. MLflow sert à les comparer dans une interface : un run
par fichier d'évaluation, un run enfant par méthode de recherche ou par modèle, avec les paramètres
(méthode, modèle, version du prompt, seuil, commit) et les métriques (hit@k, MRR, réponses correctes,
refus, bonnes décisions, avec leurs intervalles de confiance).

```bash
python -m pip install -e ".[track]"
python -m lra.eval.track
mlflow server --backend-store-uri sqlite:///mlflow.db
```

Interface sur http://127.0.0.1:5000, expérience `lexcommande-eval`. Le script ignore les fichiers déjà
importés : on le relance après chaque nouvelle évaluation. La relecture humaine y figure aussi (accord et
kappa entre le juge et l'humain). La latence d'un modèle hébergé n'est importée que si elle a été mesurée
sans les pauses de débit, ce qui n'est pas le cas des premiers résultats Groq.

La base `mlflow.db` et les artefacts (`mlruns/`) restent locaux, hors du dépôt.

## Vérifier le corpus contre Légifrance (PISTE)

L'archive LEGI reste la source de vérité. Ce contrôle tire au hasard des articles applicables à la date du
corpus et les compare à l'API Légifrance du portail PISTE (`consult/getArticle`) : même numéro, même
texte (après normalisation des espaces), et article modifié ou non depuis l'instantané. Il détecte une
erreur de parsing ou un texte devenu périmé.

Il faut une application PISTE abonnée à l'API Légifrance, conditions d'utilisation acceptées, et ses
identifiants dans `.env` (`PISTE_CLIENT_ID`, `PISTE_CLIENT_SECRET`, jamais affichés ni écrits).

```bash
python -m lra.verify.piste --sample 30
```

`--sandbox` utilise le bac à sable de PISTE, `--seed` change l'échantillon. Rapport :
`eval/runs/piste_check_<horodatage>.json` et `.md`.

**Résultat** (30 articles, graine 20261108, le 11 décembre 2026) : 23 textes identiques et 7 quasi
identiques, aucun différent ; 30 numéros identiques ; aucun article modifié depuis l'instantané du
8 novembre 2026. Les 7 écarts sont tous une espace que Légifrance ajoute après un renvoi à un autre article
(`R. 2193-12 ,` au lieu de `R. 2193-12,`) : aucun mot ne diffère. Rapport :
`eval/runs/piste_check_20261211-014038.json`.

## Tests

```bash
python -m pytest -q
```

Les tests d'intégration demandent une base jetable, jamais la base de travail :

```bash
docker compose exec db createdb -U lra lra_test
LRA_TEST_DATABASE_URL="postgresql://lra:lra@127.0.0.1:5432/lra_test?connect_timeout=5" python -m pytest -q
```

Sous PowerShell : `$env:LRA_TEST_DATABASE_URL = "..."` puis `pytest`. `connect_timeout=5` fait échouer les
tests en 5 secondes si la base n'est pas démarrée, au lieu de les laisser bloqués.

**Intégration continue.** À chaque push sur `dev` ou `main` et à chaque pull request, GitHub Actions lance
le lint (`ruff check`, `ruff format --check`) et toute la suite de tests, tests d'intégration compris, sur
une base PostgreSQL + pgvector jetable (`.github/workflows/ci.yml`). Les modèles ne sont pas installés :
les tests utilisent des encodeurs, rerankers et LLM factices.

## Organisation du dépôt

```
scripts/              inspection de l'archive, extraction d'un code
prompts/              prompts versionnés
src/lra/ingest/       lecture des articles XML, construction et contrôle du corpus
src/lra/db/           schéma PostgreSQL, chargement
src/lra/embeddings/   configurations des modèles, calcul des vecteurs
src/lra/retrieval/    mots-clés, vecteurs, hybride, reranking
src/lra/generation/   prompt, clients LLM (Ollama, API), réponse citée et refus
src/lra/api/          API FastAPI, journal des requêtes, retours, indicateurs, interface web
src/lra/verify/       vérification d'un échantillon contre l'API Légifrance (PISTE)
src/lra/eval/         métriques, intervalles de confiance, banc d'évaluation, import dans MLflow
eval/                 jeu de test (questions.jsonl) et résultats des mesures (runs/)
tests/                tests ; fixtures/ contient un article réel et un fichier synthétique
data/                 données locales, non versionnées
```

## Contribuer

- Une branche par sujet, créée depuis `dev` : `feat/...`, `fix/...`, `docs/...`, `test/...`, `chore/...`.
- Messages de commit au format `type: description` (ex. `feat: add keyword search`).
- Pull request vers `dev` ; `main` correspond aux versions publiées.
- Les tests doivent passer (`pytest`), ainsi que le linter et le formatage (`ruff check .`, `ruff format --check .`) ;
  la CI le vérifie sur chaque pull request.

## Limites

- Périmètre : Code de la commande publique (parties législative et réglementaire, annexes), sans les
  textes liés (CCAG, arrêtés).
- Le corpus est figé à la date de l'archive téléchargée ; les modifications ultérieures n'y sont pas.
  `python -m lra.verify.piste` permet de vérifier un échantillon contre la version en ligne.
- Le contrôle des citations vérifie qu'un article cité fait partie des articles fournis, pas qu'il
  appuie réellement la phrase qui le cite.
- Jeu de test petit (26 questions avec réponse dans la partie test) : les intervalles de confiance sont
  larges et plusieurs méthodes ou modèles ne se départagent pas. Questions rédigées avec l'aide d'une IA,
  peu relues à la main.
- La justesse des réponses est notée par un modèle juge, vérifié sur 20 réponses seulement (accord 85 %, kappa 0,72).
- Les articles de plus de 512 tokens sont tronqués pour `multilingual-e5-large` et pour le reranker.
- L'option API envoie la question et les articles retrouvés à un service tiers (Groq).
- Projet personnel, sans lien avec la DILA ni Légifrance, et sans caractère officiel.

## Licences et source des données

- **Code** : licence [MIT](LICENSE).
- **Textes juridiques** : données de la DILA, base LEGI, réutilisées sous
  [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/). Source :
  <https://echanges.dila.gouv.fr/OPENDATA/LEGI/>, fichier `Freemium_legi_global_20261108-140000.tar.gz`
  du 8 novembre 2026. Ces textes ne sont pas couverts par la licence MIT.
- Le fichier `tests/fixtures/LEGIARTI000037703232.xml` est un article réel issu de cette même source.
