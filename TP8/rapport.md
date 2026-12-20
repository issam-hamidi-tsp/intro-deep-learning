# TP8 : Recommandation de films

## Exercice 0 : Mise en place

J'ai créé le dossier `TP8` avec `logs/` et `checkpoints/`, puis les fichiers `.gitignore`, `tp8_env.sh`, `check_env.py` et `ex0.sh`. J'ai installé `faiss-cpu` dans mon environnement, puis j'ai soumis `ex0.sh` :

![Sortie de ex0.sh](captures/ex0_check_env.png)

### Question 1 : Versions, GPU et test de FAISS

J'ai torch 2.11.0+cu128 (CUDA 12.8), faiss 1.14.3 en version CPU et numpy 2.2.6. Le GPU est une NVIDIA L4 avec 23,7 Go de mémoire.

Le test de FAISS donne 1.000 : pour les 1 000 requêtes, FAISS trouve exactement le même top-10 que `torch.topk`, en 15,9 ms au total. FAISS et PyTorch fonctionnent donc bien ensemble dans le même processus. Les trois fichiers de MovieLens-1M sont aussi accessibles.

## Exercice 1 : Préparer MovieLens-1M

Dans `prepare_ml1m.py`, j'ai d'abord complété le seuil de note, le tri et la renumérotation :

```python
# Retours implicites : une note (au-dessus du seuil) devient une interaction ; la valeur est oubliée
ratings = ratings[ratings[:, 2] >= args.min_rating]
uid, mid, ts = ratings[:, 0], ratings[:, 1], ratings[:, 3]

# Tri déterministe : utilisateur, puis date, puis film (départage les dates identiques)
order = np.lexsort((mid, ts, uid))                    # la dernière clé est la clé principale
uid, mid, ts = uid[order], mid[order], ts[order]

# Renumérotation : utilisateurs 0..U-1 ; films 1..I (0 est réservé au remplissage de SASRec)
user_ids = np.unique(uid)
item_ids = np.unique(mid)
u = np.searchsorted(user_ids, uid)
i = np.searchsorted(item_ids, mid) + 1
n_users, n_items = len(user_ids), len(item_ids)
```

`lexsort` prend la clé principale en dernier, donc je mets le film, puis la date, puis l'utilisateur. Le `+ 1` décale les films pour garder l'identifiant 0 libre.

Pour le découpage, les interactions d'un utilisateur sont triées par date. Le dernier film a donc le rôle 2 (test) et l'avant-dernier le rôle 1 (validation) :

```python
if args.split == "llo":
    ok = (ends - starts) >= 3                         # au moins un film d'entraînement
    role[ends[ok] - 1] = 2                         # dernier film : test
    role[ends[ok] - 2] = 1                         # avant-dernier : validation
    t_val = t_test = None
```

Pour compter les dates identiques, il faut vérifier que les deux interactions viennent du même utilisateur :

```python
same_ts = (np.diff(ts) == 0) & (np.diff(u) == 0)      # deux interactions consécutives d'un même utilisateur
```

J'ai ensuite soumis `ex1.sh`, qui fait les trois préparations à la suite (leave-last-out, coupure globale, puis seuil de note à 4) :

![Sortie de ex1.sh](captures/ex1_prepare.png)

### Question 1 : Statistiques du jeu

| Statistique | Valeur |
|---|---|
| Utilisateurs | 6 040 |
| Films | 3 706 |
| Interactions | 1 000 209 |
| Densité | 0,0447 |
| Interactions par utilisateur (min / médiane / max) | 20 / 96 / 2 314 |
| Part des 20 % de films les plus vus | 65,2 % |

Il y a 3 883 films décrits dans `movies.dat`, mais seulement 3 706 ont reçu au moins une note.

Les 20 % de films les plus vus captent 65,2 % des interactions. Le film de test d'un utilisateur a donc de grandes chances d'être un film populaire. Recommander les films les plus vus à tout le monde devrait déjà donner des résultats corrects, sans aucune personnalisation. La popularité sera donc une baseline difficile à battre : un modèle doit apprendre les goûts de chaque utilisateur pour faire mieux, alors qu'on ne connaît que 4,5 % des paires utilisateur-film.

### Question 2 : Les dates identiques

53,2 % des interactions consécutives d'un même utilisateur ont exactement la même date, et pour 42,1 % des utilisateurs les deux derniers films sont ex aequo.

La date est celle de la note, pas celle du visionnage. Quelqu'un ne peut pas voir deux films dans la même seconde : il a noté plusieurs films d'un coup. « Le dernier film vu » veut donc dire « le dernier film noté ». Pour les 42,1 % d'utilisateurs ex aequo, c'est même seulement celui qui a le plus grand identifiant parmi les derniers notés, à cause de notre tri.

Il faut un départage déterministe pour que le découpage soit toujours le même. Sinon, le film de test d'un utilisateur pourrait changer d'une exécution à l'autre, et on ne comparerait plus les modèles sur les mêmes cibles.

Pour un modèle séquentiel, une bonne partie de l'ordre n'a pas de sens : à date égale, les films sont rangés par identifiant et pas par ordre de visionnage. Le modèle va donc apprendre des enchaînements en partie artificiels, qui ne correspondent pas à de vrais visionnages.

### Question 3 : Garder toutes les notes ou mettre un seuil à 4

| | Toutes les notes | Notes ≥ 4 |
|---|---|---|
| Utilisateurs | 6 040 | 6 038 |
| Films | 3 706 | 3 533 |
| Interactions | 1 000 209 | 575 281 |
| Densité | 0,0447 | 0,0270 |
| Interactions par utilisateur (min / médiane / max) | 20 / 96 / 2 314 | 1 / 58 / 1 435 |
| Part des 20 % de films les plus vus | 65,2 % | 72,8 % |
| Utilisateurs de test | 6 040 | 6 035 |

Sans seuil, un positif veut dire « l'utilisateur a vu et noté ce film », même s'il l'a détesté. Avec un seuil à 4, un positif veut dire « l'utilisateur a aimé ce film ».

L'évaluation ne mesure donc pas la même chose. Sans seuil, on mesure si le modèle devine le prochain film que l'utilisateur va noter. Avec le seuil, on mesure s'il devine le prochain film qu'il va aimer, ce qui est plus proche de ce qu'on attend d'une bonne recommandation. Par contre, un film noté 1 ou 2 n'est plus dans les données : il est traité comme un film jamais vu, donc le modèle peut le recommander à nouveau.

Le seuil enlève aussi 42,5 % des interactions, et certains utilisateurs n'en ont plus qu'une seule. Les données sont moins denses et plus concentrées sur les films populaires (72,8 % au lieu de 65,2 %).

Je garde toutes les notes. On travaille en retours implicites, où on sait seulement ce que l'utilisateur a regardé, et on garde plus de données et tous les utilisateurs pour l'évaluation. La limite est qu'une recommandation peut être comptée comme réussie alors que l'utilisateur n'a pas aimé le film. Pour un vrai service, où le but est que l'utilisateur soit satisfait, le seuil à 4 serait plus adapté.

## Exercice 2 : Évaluer correctement, et la baseline popularité

### Étape 1 : Le module commun

Dans `seen_mask`, les films déjà vus au moment du test sont ceux de l'entraînement, plus le film de validation :

```python
    if stage == "test":
        seen[data["val_u"], data["val_i"]] = True
        seen[data["gap_u"], data["gap_i"]] = True
```

Dans le modèle Two-Tower, les vecteurs sont normalisés sur la dernière dimension, et le score est divisé par tau :

```python
    def user(self, u):
        x = self.user_emb(u)
        if self.use_feats:
            x = self.user_mlp(torch.cat([x, self.uf[u]], dim=-1))
        return F.normalize(x, dim=-1)
```

```python
    def score(self, u, i):
        """Logit s(u, i) = φ̂(u) · ψ̂(i) / τ, pour des paires (u, i) de même taille."""
        return (self.user(u) * self.item(i)).sum(-1) / self.tau
```

Pour le rang, je mets les films déjà vus à moins l'infini, puis je compte les films qui ont un score supérieur ou égal à celui de la cible. Avec `>=`, les ex aequo comptent contre le modèle :

```python
    scores = scores.masked_fill(seen, float("-inf"))                  # filtrer les déjà vus
    t = scores.gather(1, target[:, None])                              # score du film cible
    if ties == "pessimistic":
        rank = (scores >= t).sum(1) - 1                                 # la cible elle-même est comptée une fois
    else:
        rank = (scores > t).sum(1)                                      # optimiste : ex aequo ignorés
```

Dans `evaluate`, le rang commence à 0 alors que la formule du NDCG part de 1, donc `log2(r + 1)` devient `log2(rank + 2)` :

```python
    for k in ks:
        hit = (rank < k).float()
        out[f"R@{k}"] = hit.mean().item()
        out[f"NDCG@{k}"] = (hit / torch.log2(rank + 2)).mean().item()
```

La couverture est le nombre de films différents recommandés divisé par le nombre de films du catalogue :

```python
    out = {"avg_pop": pi_rec.mean().item(),
           "coverage": torch.unique(lists).numel() / n_items,
           "pct_popular": pg["popular"][lists].float().mean().item()}
```

### Étape 2 : La popularité

Dans `baselines.py`, le score d'un film est son nombre d'interactions à l'entraînement. Je mets le remplissage à moins l'infini pour qu'il ne soit jamais recommandé :

```python
if args.model == "pop":
    pop = item_counts(data).float()
    pop[0] = float("-inf")                                     # le remplissage n'est jamais recommandé

    def score_fn(u):
        return pop.expand(len(u), -1)                          # même score pour tous les utilisateurs
    extra = {}
```

J'ai soumis `ex2.sh` :

![Sortie de ex2.sh](captures/ex2_baselines.png)

### Question 1 : Précision de la popularité

| | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
|---|---|---|---|---|
| Popularité | 0,0353 | 0,0173 | 0,0636 | 0,0244 |

Le film de test est dans les 10 premiers pour 3,5 % des utilisateurs. C'est peu, mais en recommandant 10 films au hasard parmi 3 706, on aurait environ 0,3 %. La popularité fait donc plus de 10 fois mieux que le hasard, sans rien savoir de l'utilisateur.

### Question 2 : Avec 100 négatifs échantillonnés

Le HR@10 avec 100 négatifs vaut 0,4363, contre 0,0353 sur tout le catalogue. C'est 12 fois plus, pour exactement le même modèle.

L'écart vient de la difficulté du classement. Sur tout le catalogue, le film de test doit battre presque tous les films que l'utilisateur n'a pas vus. Avec l'échantillon, il doit seulement être dans les 10 premiers sur 101. La plupart des films très populaires, qui seraient passés devant lui, ne sont pas tirés.

C'est ce que montre la courbe du cours : un film au rang réel 200 est compté comme un succès avec une probabilité de 0,96, et un film au rang 400 avec une probabilité de 0,35. Sur tout le catalogue, les deux comptent 0. Le HR@10 échantillonné mesure donc plutôt si le film est dans les quelques centaines de premiers, pas s'il est dans les 10 premiers.

### Question 3 : Sans retirer les films déjà vus

| | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
|---|---|---|---|---|
| Avec filtrage | 0,0353 | 0,0173 | 0,0636 | 0,0244 |
| Sans filtrage | 0,0164 | 0,0085 | 0,0363 | 0,0135 |

Le Recall@10 est divisé par 2 environ. Les films les plus populaires ont déjà été vus par beaucoup d'utilisateurs. Sans filtrage, ils prennent les premières places de la liste alors qu'ils ne peuvent pas être la bonne réponse, puisque le film de test n'a jamais été vu avant. Ils repoussent donc le film de test plus loin dans le classement.

### Question 4 : Le modèle constant

Quand les ex aequo comptent contre le modèle, toutes les métriques valent 0. Tous les films non vus ont le même score que la cible, donc ils sont tous placés devant elle et elle est classée dernière.

Avec `--ties optimistic`, toutes les métriques valent 1. Aucun film n'a un score strictement supérieur à la cible, donc elle est toujours au rang 0. Un modèle qui n'a rien appris obtient alors un score parfait, ce qui n'a pas de sens. C'est pour ça qu'on compte les ex aequo contre le modèle.

Un modèle réel peut aussi produire beaucoup d'ex aequo. C'est le cas d'un réseau qui s'est effondré et qui donne le même vecteur à tous les films, comme on l'a vu au TP7, ou d'un modèle dont la sigmoïde sature et donne 1,0 à beaucoup de films. La popularité en produit aussi, car beaucoup de films peu vus ont le même nombre d'interactions.

### Question 5 : Popularité des recommandations

| Popularité moyenne | Couverture | ΔGAP niche | ΔGAP divers | ΔGAP blockbuster |
|---|---|---|---|---|
| 0,4163 | 0,0534 | +2,84 | +1,66 | +1,03 |

Les films recommandés ont été vus en moyenne par 41,6 % des utilisateurs. Seulement 5,3 % du catalogue est recommandé, soit environ 198 films sur 3 706. Ce n'est pas juste 10 films, car on retire à chacun ceux qu'il a déjà vus.

Le ΔGAP est positif pour les trois groupes : tout le monde reçoit des films plus populaires que ceux de son profil. Les utilisateurs de niche sont les plus touchés, avec des films presque 4 fois plus populaires que ceux qu'ils regardent (+2,84). Même les utilisateurs blockbuster reçoivent des films 2 fois plus populaires que leur profil.

## Exercice 3 : Two-Tower, négatifs in-batch et FAISS

### Étape 1 : La perte

J'ai complété `softmax_in_batch` dans `losses.py`. Les deux autres pertes seront complétées à l'exercice 4.

```python
def softmax_in_batch(u, v, item_ids, tau=0.1, log_q=None):
    """Softmax échantillonnée avec négatifs in-batch (InfoNCE utilisateur → film).

    u, v : (B, D) normalisés ; item_ids : (B,) films positifs ; log_q : (n_items + 1,) log-fréquences."""
    logits = u @ v.T / tau                                     # (B, B) : s(u_b, i_j) / τ
    if log_q is not None:
        logits = logits - log_q[item_ids][None, :]             # correction logQ : colonne j
    same = item_ids[:, None] == item_ids[None, :]              # même film dans deux lignes
    eye = torch.eye(len(u), dtype=torch.bool, device=u.device)
    logits = logits.masked_fill(same & ~eye, float("-inf"))    # pas de faux négatifs
    target = torch.arange(len(u), device=u.device)             # positif = diagonale
    return F.cross_entropy(logits, target)
```

`u @ v.T` donne les scores de chaque utilisateur du batch avec chaque film du batch. Le bon film est sur la diagonale, donc la cible de la ligne b est b. Si un film apparaît deux fois dans le batch, il serait compté comme négatif pour un utilisateur qui l'a vu : je masque donc ces doublons, sauf la diagonale. Pour logQ, on soustrait à chaque colonne j le log de la fréquence du film j.

J'ai ensuite lancé le test du sujet :

![Test de softmax_in_batch](captures/test_perte.png)

### Étape 2 : Le script d'entraînement

Dans `train.py`, la fréquence d'un film est son nombre d'interactions divisé par le total :

```python
cnt = item_counts(data).float()
log_q = torch.log((cnt / cnt.sum()).clamp(min=1e-12))             # log Q(j) : fréquence d'entraînement
```

Dans la boucle, un batch est une tranche de la permutation. Le négatif uniforme est tiré entre 1 et I, car l'identifiant 0 est le remplissage, et une paire est « facile » au-dessus de 0,99 :

```python
    for b in range(n_batches):
        idx = perm[b * args.batch_size:(b + 1) * args.batch_size]
        u, i = train_u[idx], train_i[idx]
        if args.loss == "softmax":
            loss = softmax_in_batch(model.user(u), model.item(i), i, args.tau, log_q if args.logq else None)
        else:
            j = torch.randint(1, I + 1, (len(u),), device=device, generator=g)   # négatif uniforme
            phi = model.user(u)
            s_pos = (phi * model.item(i)).sum(-1) / args.tau
            s_neg = (phi * model.item(j)).sum(-1) / args.tau
            loss = bce(s_pos, s_neg) if args.loss == "bce" else bpr(s_pos, s_neg)
            easy += (torch.sigmoid(s_pos - s_neg) > 0.99).float().mean().item()   # paires « faciles »
```

À la fin, je recharge les poids de la meilleure époque de validation, qui sont en troisième position dans `best` :

```python
model.load_state_dict(best[2])                                    # meilleure époque sur la validation
```

J'ai soumis `ex3.sh`, qui lance les quatre entraînements, puis affiché le fichier de résultats :

![Résultats des quatre runs](captures/ex3_csv.png)

### Étape 3 : Servir avec FAISS

Dans `retrieve_faiss.py`, l'index exact avec produit scalaire est `IndexFlatIP`. On demande k voisins plus le plus grand nombre de films déjà vus, pour être sûr qu'il en reste au moins k après le filtrage :

```python
index = faiss.IndexFlatIP(item_emb.shape[1])               # produit scalaire, recherche exhaustive
index.add(item_emb)
k_search = args.k + int(n_seen.max())               # assez de voisins pour retirer les films vus
q = np.ascontiguousarray(user_emb[users])
t0 = time.perf_counter()
scores, ids = index.search(q, k_search)
t_batch = time.perf_counter() - t0
```

Pour filtrer, je garde seulement les films que l'utilisateur `u` n'a pas vus :

```python
def filter_seen(ids, users, k):
    """Retire les films déjà vus et garde les k premiers (indices de l'index : film - 1)."""
    out = np.empty((len(users), k), dtype=np.int64)
    for r, u in enumerate(users):
        row = ids[r][~seen_np[u, ids[r]]]
        out[r] = row[:k]
    return out
```

Pour le bonus, un index IVF doit d'abord être entraîné avec `train`, qui fait le k-means, et `nprobe` règle le nombre de cellules visitées :

```python
if args.ivf:
    quantizer = faiss.IndexFlatIP(item_emb.shape[1])
    ivf = faiss.IndexIVFFlat(quantizer, item_emb.shape[1], args.nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.train(item_emb)                                    # k-means sur les embeddings des films
    ivf.add(item_emb)
    _, exact = index.search(q, args.k)                     # référence : k voisins exacts, sans filtrage
    for nprobe in (1, 2, 4, 8, 16, args.nlist):
        ivf.nprobe = nprobe                                # cellules visitées par requête
        t0 = time.perf_counter()
        _, approx = ivf.search(q, args.k)
        dt = time.perf_counter() - t0
        rec = np.mean([len(set(a) & set(e)) / args.k for a, e in zip(approx, exact)])
        print(f"IVF nlist={args.nlist} nprobe={nprobe:3d} : rappel de l'index {rec:.4f}, "
              f"{1e6 * dt / len(users):.1f} µs par requête")
```

J'ai soumis `ex3b.sh` une fois les entraînements terminés :

![Sortie de ex3b.sh](captures/ex3b_faiss.png)

### Question 1 : Le test de la perte

Utilisateur = film (0,049) : le positif a la similarité maximale, 1, donc un logit de 10 avec tau = 0,1. Les autres films ont des similarités proches de 0. Le positif prend presque toute la probabilité et la perte est proche de 0.

Vecteurs indépendants (6,931) : le bon film ne ressemble pas plus à l'utilisateur que les autres, donc le modèle répond au hasard.

Tous égaux (6,238) : tous les logits sont identiques, donc chaque film a une probabilité de 1/512. La perte vaut log(512) = 6,238.

Un film deux fois (0) : les deux lignes ont le même film. Le doublon est masqué, il ne reste que le positif, qui a une probabilité de 1. Sans le masque, on aurait log(2) ≈ 0,693.

LogQ uniforme (0,049) : tous les films ont la même fréquence, donc on enlève la même constante à tous les logits. Le softmax ne change pas et on retrouve la première valeur.

Les vecteurs indépendants donnent plus que log(B) parce que les similarités ne sont pas exactement égales : elles varient un peu autour de 0, et la division par tau = 0,1 multiplie ces écarts par 10. Avec l'exponentielle, les négatifs qui ressemblent par hasard à l'utilisateur pèsent beaucoup plus que ce que les autres perdent. Le dénominateur est donc plus grand que si tout était égal, et la perte aussi.

### Question 2 : Les quatre runs

| Run | Recall@10 | NDCG@10 | HR@10_s100 | Pop. moyenne | Couverture | ΔGAP niche | ΔGAP divers | ΔGAP blockbuster | Meilleure époque | Durée (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| pop | 0,0353 | 0,0173 | 0,4363 | 0,4163 | 0,0534 | +2,836 | +1,664 | +1,034 | - | - |
| sm | 0,0434 | 0,0204 | 0,5205 | 0,0493 | 0,9957 | -0,879 | -0,739 | -0,465 | 5 | 0,48 |
| sm-logq | 0,0790 | 0,0394 | 0,7008 | 0,1948 | 0,5626 | +0,134 | +0,255 | +0,273 | 16 | 0,41 |
| sm-logq-feat | 0,0823 | 0,0409 | 0,6944 | 0,1927 | 0,5820 | +0,141 | +0,240 | +0,252 | 20 | 0,60 |
| sm-logq-t05 | 0,0775 | 0,0375 | 0,6656 | 0,1814 | 0,6603 | +0,047 | +0,166 | +0,196 | 18 | 0,38 |

![NDCG@10 de validation des quatre runs](captures/tb_twotower.png)

Le step correspond à l'époque. `sm` est en gris foncé, `sm-logq` en bleu, `sm-logq-feat` en rose et `sm-logq-t05` en orange.

Les quatre modèles battent la popularité. `sm` ne progresse plus après l'époque 5 et reste autour de 0,025, alors que les trois runs avec logQ dépassent 0,04. Avec tau = 0,05, le modèle apprend plus lentement et finit un peu en dessous de tau = 0,1. Les deux meilleurs runs, `sm-logq` et `sm-logq-feat`, sont très proches.

### Question 3 : Effet de la correction logQ

La correction améliore beaucoup la précision : le Recall@10 passe de 0,0434 à 0,0790 et le NDCG@10 de 0,0204 à 0,0394, soit presque le double.

Elle change aussi ce qui est recommandé. La popularité moyenne est multipliée par 4 (0,0493 à 0,1948) et la couverture descend de 99,6 % à 56,3 %. Sans correction, les ΔGAP sont très négatifs : les films recommandés sont bien moins populaires que ceux des profils. Avec logQ, ils deviennent légèrement positifs et sont donc beaucoup plus proches des profils.

L'explication vient des négatifs. Ils sont pris dans le batch, donc un film y apparaît aussi souvent qu'il est vu. Les films populaires servent très souvent de négatifs et le modèle apprend à les repousser, alors que les films rares ne le sont presque jamais. `sm` évite donc les films populaires. Or les 20 % de films les plus vus captent 65 % des interactions, donc le film de test est souvent un film populaire, et `sm` perd en précision.

Avec logQ, on soustrait log Q(j) pendant l'entraînement. Cela compense le fait que les films populaires sont tirés plus souvent, et le modèle n'a plus besoin de les pénaliser. La correction augmente donc la popularité des recommandations, parce qu'elle enlève un biais contre les films populaires.

Il y a quand même une contrepartie : sur les films hors des 20 % les plus vus, `sm` est meilleur (Recall@20 de 0,105 contre 0,0533).

### Question 4 : Effet des features

| Run | Recall@10 | Recall@20 | Recall@20 hors films populaires |
|---|---|---|---|
| sm-logq | 0,0790 | 0,1387 | 0,0533 |
| sm-logq-feat | 0,0823 | 0,1386 | 0,0570 |

Sur les films peu vus, le Recall@20 passe de 0,0533 à 0,0570, donc les features semblent aider un peu. Un film peu vu a un embedding mal appris, car il apparaît dans peu d'exemples. Le genre et l'année le rapprochent de films similaires mieux connus.

C'est la même idée que pour le cold-start. Un film tout nouveau n'a aucune interaction, donc son embedding d'identifiant ne vaut rien, mais ses features permettent déjà de lui donner un vecteur utile. Ici, on n'est pas dans ce cas pour les utilisateurs : ils ont tous au moins 18 films à l'entraînement.

En moyenne, les features n'apportent presque rien : le Recall@20 est identique et le Recall@10 augmente seulement de 0,003. Je n'ai lancé ce modèle qu'avec une seule graine, donc ces écarts sont trop petits pour être sûr que les features aident vraiment.

### Question 5 : FAISS

Les listes sont identiques à celles de PyTorch pour 100 % des utilisateurs, et on retrouve le même Recall@10 que pendant l'évaluation (0,0790).

En lot, les 6 040 requêtes prennent 1 532,8 ms, soit 253,8 µs par requête. Une requête seule prend 0,292 ms.

On cherche k = 2 323 voisins, c'est-à-dire 10 + 2 313. FAISS utilise le même k pour toutes les requêtes du lot, et un utilisateur a déjà vu 2 313 films. Il faut donc demander assez de voisins pour lui, alors que la moitié des utilisateurs ont vu moins de 100 films. Pour chaque requête, on récupère et on trie 63 % du catalogue pour ne garder que 10 films. Ça coûte cher : dans le bonus, l'index IVF qui visite toutes les cellules compare aussi la requête à tous les films, mais avec k = 10, et il met seulement 6,6 µs par requête, soit environ 38 fois moins.

L'index exact suffit ici car le catalogue est petit : une requête demande 3 706 × 64, soit environ 237 000 multiplications, et prend moins d'une milliseconde. Avec 10 millions d'articles, il y aurait environ 2 700 fois plus de calculs par requête, ce qui serait trop lent pour répondre en temps réel à beaucoup d'utilisateurs. Il faut alors un index approximatif, qui ne visite qu'une partie du catalogue.

### Question 6 (bonus) : Index IVF

| nprobe | Rappel de l'index | Temps par requête (µs) |
|---|---|---|
| 1 | 0,4183 | 2,6 |
| 2 | 0,6316 | 2,9 |
| 4 | 0,8217 | 3,0 |
| 8 | 0,9315 | 2,6 |
| 16 | 0,9835 | 2,5 |
| 64 | 1,0000 | 6,6 |

Plus on visite de cellules, plus on retrouve les vrais voisins. Avec nprobe = 64, on visite toutes les cellules et on retrouve les mêmes voisins que l'index exact.

Je choisirais nprobe = 16 : on retrouve 98 % des voisins exacts, en 2,6 fois moins de temps qu'en visitant tout. Descendre plus bas ne sert à rien ici, car le temps ne baisse plus entre 16 et 1 alors que le rappel chute. Sur un catalogue aussi petit, le gain n'est que de quelques microsecondes, donc l'index exact reste le plus simple.

## Exercice 4 : Pointwise, pairwise, listwise

J'ai complété `bce` et `bpr` dans `losses.py` :

```python
def bce(s_pos, s_neg):
    """Pointwise : chaque film observé a l'étiquette 1, chaque film tiré au hasard l'étiquette 0."""
    logits = torch.cat([s_pos, s_neg])
    labels = torch.cat([torch.ones_like(s_pos), torch.zeros_like(s_neg)])
    return F.binary_cross_entropy_with_logits(logits, labels)


def bpr(s_pos, s_neg):
    """Pairwise (Rendle et al., 2009) : −ln σ(s_ui − s_uj) ; la régularisation est dans l'optimiseur."""
    return -F.logsigmoid(s_pos - s_neg).mean()
```

Avec la BCE, chaque score est jugé tout seul avec son étiquette. Avec BPR, seule compte la différence entre le score du film vu et celui du film tiré au hasard.

J'ai soumis `ex4.sh`, puis `ex4bis.sh` une fois le premier terminé. Voici le fichier de résultats, avec les runs de l'exercice 3 au début :

![Résultats des pertes sur trois graines](captures/ex4_csv.png)

### Question 1 : Comparaison sur trois graines

Moyenne et écart-type sur les graines 0, 1 et 2 :

| Perte | NDCG@10 | Recall@10 | Popularité moyenne |
|---|---|---|---|
| BCE | 0,0317 ± 0,0017 | 0,0662 ± 0,0035 | 0,2227 ± 0,0014 |
| BPR | 0,0312 ± 0,0006 | 0,0630 ± 0,0008 | 0,1697 ± 0,0003 |
| Softmax | 0,0206 ± 0,0002 | 0,0437 ± 0,0020 | 0,0480 ± 0,0012 |
| Softmax + logQ | 0,0396 ± 0,0002 | 0,0810 ± 0,0017 | 0,1949 ± 0,0002 |

L'écart entre les pertes est plus grand que l'écart entre les graines, sauf entre BCE et BPR. La softmax avec logQ est la meilleure sur les trois graines, et la softmax seule est toujours la dernière.

Entre BCE et BPR, la différence de NDCG@10 est de 0,0005, alors que l'écart-type de la BCE est de 0,0017. On ne peut donc pas dire laquelle est la plus précise. Par contre, leurs recommandations sont différentes : la BCE recommande des films nettement plus populaires que BPR (0,2227 contre 0,1697).

### Question 2 : Nombre de négatifs par positif

BCE et BPR voient un seul négatif par positif. La softmax in-batch en voit B - 1 = 1 023, moins les doublons masqués, sans calcul en plus puisque ce sont les films des autres lignes du batch.

Au TP7, on a vu que « négatifs = batch » : plus il y a de négatifs, plus la tâche est difficile et plus on apprend. Le film positif doit battre 1 023 films en même temps, ce qui ressemble plus à l'évaluation, où il doit battre tout le catalogue. Ça explique que la softmax avec logQ soit devant BCE et BPR.

Mais le nombre ne suffit pas, car la softmax sans logQ a autant de négatifs et elle est dernière. La différence est la façon dont ils sont tirés. Les négatifs du batch sont surtout des films populaires, et sans correction le modèle apprend à les éviter. BCE et BPR n'ont pas ce problème, car leur négatif est tiré uniformément dans le catalogue. Il faut donc beaucoup de négatifs, et aussi corriger leur biais.

### Question 3 : Les paires faciles de BPR

![Part de paires faciles pour BCE et BPR](captures/tb_easy_frac.png)

La courbe de BPR est en vert. La part de paires faciles monte très vite, de 9 % à la première époque à 33 % à l'époque 4, puis elle se stabilise autour de 35 %.

Au début, les vecteurs sont aléatoires et les scores se ressemblent, donc peu de paires sont faciles. Ensuite, le modèle apprend vite à séparer un film vu d'un film tiré au hasard. Le négatif est tiré uniformément, donc c'est souvent un film peu connu qui n'a rien à voir avec les goûts de l'utilisateur, et il est facile à écarter.

C'est le même problème que les triplets faciles du TP7. Quand le négatif est déjà loin, la perte est presque nulle et le gradient aussi : la paire n'apprend plus rien au modèle. Ici, après quelques époques, plus d'un tiers des paires ne servent presque plus. Une différence est que la perte de BPR n'est jamais exactement nulle, alors que celle du triplet l'est dès que la marge est respectée.

Comme remède, je tirerais plusieurs films au hasard pour chaque positif et je garderais celui qui a le score le plus élevé, pour avoir des négatifs plus difficiles. Il ne faut pas prendre le plus difficile de tout le catalogue, car ce serait souvent un film que l'utilisateur aimerait mais qu'il n'a pas encore vu, donc un faux négatif. L'autre solution est d'utiliser beaucoup de négatifs à la fois, comme la softmax in-batch avec logQ.

### Question 4 : Classement avec 100 négatifs échantillonnés

| Perte | NDCG@10 | HR@10_s100 |
|---|---|---|
| Softmax + logQ | 0,0396 | 0,6987 |
| BCE | 0,0317 | 0,6654 |
| BPR | 0,0312 | 0,6518 |
| Softmax | 0,0206 | 0,5257 |

Sur la moyenne des trois graines, le classement des quatre pertes est le même avec les deux protocoles. Mais les écarts sont réduits : la softmax avec logQ a un NDCG@10 presque 2 fois plus grand que la softmax seule, alors que son HR@10_s100 n'est que 1,3 fois plus grand.

Krichene et Rendle (2020) montrent que les métriques échantillonnées peuvent inverser le classement de deux modèles. Ça n'arrive pas forcément, et ce n'est pas le cas ici entre les quatre pertes. Mais on le voit en comparant d'autres runs de même graine : `sm-logq-t05` est meilleur que `bce` en NDCG@10 (0,0375 contre 0,0334), alors que `bce` est meilleur en HR@10_s100 (0,6753 contre 0,6656). Il vaut donc mieux garder l'évaluation sur tout le catalogue.

## Exercice 5 : SASRec

Dans `train_sasrec.py`, j'ai d'abord complété le modèle. Le masque causal commence à la diagonale 1 : chaque position se voit elle-même et voit les films d'avant, mais pas les suivants. Les scores sont le produit entre l'état de chaque position et les embeddings des films :

```python
    def hidden(self, seq):                                            # seq : (B, L), remplissage à gauche
        Lq = seq.size(1)
        x = self.drop(self.item(seq) + self.pos(torch.arange(Lq, device=seq.device)))
        causal = torch.triu(torch.ones(Lq, Lq, dtype=torch.bool, device=seq.device), 1)
        pad = (seq == 0) if args.padding_mask else None               # question 5.3 : à ne pas faire
        return self.encoder(x, mask=causal, src_key_padding_mask=pad)  # (B, L, d)

    def forward(self, seq):
        return self.hidden(seq) @ self.item.weight.T                   # (B, L, n_items + 1)
```

Pour l'évaluation, je prends la dernière position. Comme le remplissage est à gauche, c'est toujours le dernier film vu. Pour l'ablation, les positions de remplissage (`seq == 0`) reçoivent la clé -1, donc elles restent à gauche après le tri :

```python
def last_scores(inputs):
    def fn(u):
        return model.hidden(inputs[u])[:, -1] @ model.item.weight.T   # dernier pas : φ(u) · e_j
    return fn


def shuffle_rows(seq):
    """Ablation : mélange l'ordre des films de chaque ligne, le remplissage restant à gauche."""
    keys = torch.rand(seq.shape, device=seq.device).masked_fill(seq == 0, -1.0)
    return seq.gather(1, keys.argsort(dim=1))
```

Dans la boucle d'entraînement, la cible est la séquence décalée d'un film, et on ignore les positions de remplissage :

```python
        logits = model(seq[:, :-1])                                   # cible : le film suivant
        loss = F.cross_entropy(logits.flatten(0, 1), seq[:, 1:].flatten(), ignore_index=0)
```

J'ai soumis `ex5.sh`. Voici les résultats des trois runs :

![Résultats de SASRec](captures/ex5_csv.png)

J'ai aussi affiché le début du journal, pour la perte de `ce` aux premières époques, et la fin, avec le run `padmask`, la sortie de `test_padmask.py` et celle de FAISS :

![Début et fin du journal de ex5.sh](captures/ex5_padmask.png)

### Question 1 : SASRec face au Two-Tower et à la popularité

| Modèle | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | Popularité moyenne | Couverture |
|---|---|---|---|---|---|---|
| Popularité | 0,0353 | 0,0173 | 0,0636 | 0,0244 | 0,4163 | 0,0534 |
| Two-Tower (`sm-logq-feat`) | 0,0823 | 0,0409 | 0,1386 | 0,0551 | 0,1927 | 0,5820 |
| SASRec (`ce`) | 0,3240 | 0,1875 | 0,4333 | 0,2151 | 0,1299 | 0,6924 |

![NDCG@10 de validation de SASRec](captures/tb_sasrec.png)

`ce` est en gris foncé et `shuffled` en bleu. Le NDCG@10 de `ce` monte vite pendant les 40 premières époques, puis presque plus. La meilleure époque est la 190.

SASRec est largement devant. Son Recall@10 est 4 fois plus grand que celui du meilleur Two-Tower, et le film de test est dans les 10 premiers pour presque un utilisateur sur trois. Il recommande aussi des films moins populaires et couvre une plus grande partie du catalogue, donc il n'a pas gagné en précision en recommandant seulement des films connus.

La différence est que le Two-Tower a un seul vecteur par utilisateur, qui résume tous ses goûts. SASRec part de la suite des films notés, donc sa prédiction change selon les plus récents. C'est utile ici, puisqu'on cherche le film suivant.

### Question 2 : Ablation de l'ordre

| Run | Recall@10 | NDCG@10 |
|---|---|---|
| Popularité | 0,0353 | 0,0173 |
| ce | 0,3240 | 0,1875 |
| shuffled | 0,0697 | 0,0352 |

Avec l'ordre mélangé, le NDCG@10 tombe de 0,1875 à 0,0352. Par rapport à la popularité, SASRec gagne 0,1702 avec l'ordre et seulement 0,0179 sans. Environ 90 % du gain vient donc de l'ordre. Sans lui, SASRec est même un peu en dessous du Two-Tower avec logQ (0,0394).

Ce résultat est à prendre avec prudence à cause des dates identiques de la question 1.2. 53,2 % des interactions consécutives ont la même date, et dans ce cas les films sont rangés par identifiant. Cet ordre ne vient pas des goûts de l'utilisateur, mais il suit une règle que le modèle peut apprendre : à date égale, le film suivant a toujours un identifiant plus grand. Le test suit la même règle, car pour 42,1 % des utilisateurs le film de test a la même date que le film de validation. Une partie du gain peut donc venir de la façon dont les notes ont été enregistrées, et pas d'un vrai enchaînement de visionnages. Avec cette ablation, on ne peut pas séparer les deux.

### Question 3 : Le masque de remplissage

À la première époque, la perte de `padmask` est de 7,6632, contre 7,6635 pour `ce`. Pendant l'entraînement, on ne voit donc aucun problème. Par contre, ses métriques de test sont presque nulles : Recall@10 de 0,0091 et NDCG@10 de 0,0045, contre 0,3240 et 0,1875 pour `ce`. La comparaison n'est pas tout à fait juste, car `padmask` n'a fait qu'une époque, mais il est même en dessous de la popularité.

Dans `test_padmask.py`, la ligne 0 est une séquence complétée à gauche. En mode entraînement, il n'y a pas de NaN, et la norme de la sortie en position 0 est normale (4,005 sur CPU et 4,467 sur GPU). En mode évaluation, toutes les positions de la ligne 0 valent NaN, sur CPU comme sur GPU. La ligne 1, qui n'a pas de remplissage, n'a jamais de NaN.

Le problème vient de la première position. Le masque causal lui permet de voir seulement elle-même. Or elle est du remplissage, donc `src_key_padding_mask` la masque aussi. Elle ne voit plus rien : tous ses scores d'attention valent moins l'infini, et le softmax fait 0/0, donc NaN. À la couche suivante, ce NaN se propage aux autres positions, car un poids nul multiplié par NaN donne encore NaN. En mode entraînement, PyTorch ne passe pas par le même calcul, et c'est pour ça que la perte reste normale.

Ça explique les métriques de `padmask`. Pour tous les utilisateurs qui ont moins de 200 films, la séquence est complétée, donc tous les scores valent NaN à l'évaluation et la cible est comptée comme ratée. Seuls les utilisateurs avec au moins 200 films n'ont pas de remplissage et gardent des scores normaux. C'est pour ça que les métriques sont très basses mais pas exactement nulles.

La dernière ligne de `rank_of_target` place la cible en dernier si son score n'est pas un nombre fini. Sans elle, toutes les comparaisons avec NaN seraient fausses, donc `(scores >= t).sum(1) - 1` donnerait -1. Comme -1 est plus petit que 10, la cible serait comptée comme trouvée pour tous ces utilisateurs. Le modèle cassé aurait alors un Recall@10 très élevé, et son NDCG serait infini, car on diviserait par log2(-1 + 2) = 0.

### Question 4 : FAISS avec SASRec

Les listes sont identiques à celles de PyTorch pour 100 % des utilisateurs, et on retrouve le Recall@10 de 0,3240.

`IndexFlatIP` cherche les plus grands produits scalaires, sans demander que les vecteurs soient normalisés. Or le score de SASRec est justement un produit scalaire, entre l'état du dernier pas et `item.weight`. L'index calcule donc exactement le même score que le modèle, et le classement est le même. Il faudrait normaliser seulement si on voulait un cosinus, comme pour le Two-Tower. Ici, ce serait même une erreur : la norme des embeddings compte dans le score, et la supprimer changerait le classement.

## Rapport final

J'ai soumis `ex6.sh`, qui relance la popularité, le Two-Tower avec logQ et SASRec avec la coupure temporelle globale :

![Résultats avec la coupure temporelle globale](captures/ex6_global.png)

Pour le bonus EASE, j'ai décommenté la dernière ligne de `ex2.sh` et je l'ai relancé, après avoir supprimé `results_baselines.csv` pour ne pas avoir la popularité en double :

![Résultats d'EASE](captures/ease.png)

### Question 1 : Tableau général

J'ai repris les valeurs affichées par `summarize.py`, en leave-last-out et avec la graine 0. Dans `results_baselines.csv`, la ligne `ease` a une colonne de plus (lambda), qui n'est pas dans l'en-tête, donc ses valeurs sont décalées. Pour EASE, j'ai pris celles du journal. Je n'ai pas mis `padmask`, qui sert seulement au diagnostic de la question 5.3.

| Modèle | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | HR@10_s100 | Pop. moyenne | Couverture | ΔGAP niche | ΔGAP divers | ΔGAP blockbuster | Durée (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Popularité | 0,0353 | 0,0173 | 0,0636 | 0,0244 | 0,4363 | 0,4163 | 0,0534 | +2,836 | +1,664 | +1,034 | - |
| EASE | 0,0972 | 0,0476 | 0,1642 | 0,0644 | 0,6882 | 0,2314 | 0,3748 | +0,594 | +0,504 | +0,356 | 0,03 |
| sm | 0,0434 | 0,0204 | 0,0808 | 0,0297 | 0,5205 | 0,0493 | 0,9957 | -0,879 | -0,739 | -0,465 | 0,48 |
| sm-logq | 0,0790 | 0,0394 | 0,1387 | 0,0544 | 0,7008 | 0,1948 | 0,5626 | +0,134 | +0,255 | +0,273 | 0,41 |
| sm-logq-feat | 0,0823 | 0,0409 | 0,1386 | 0,0551 | 0,6944 | 0,1927 | 0,5820 | +0,141 | +0,240 | +0,252 | 0,60 |
| sm-logq-t05 | 0,0775 | 0,0375 | 0,1358 | 0,0521 | 0,6656 | 0,1814 | 0,6603 | +0,047 | +0,166 | +0,196 | 0,38 |
| BCE | 0,0695 | 0,0334 | 0,1174 | 0,0453 | 0,6753 | 0,2222 | 0,4895 | +0,452 | +0,425 | +0,385 | 0,54 |
| BPR | 0,0632 | 0,0307 | 0,1132 | 0,0432 | 0,6543 | 0,1696 | 0,5861 | -0,054 | +0,079 | +0,160 | 0,61 |
| SASRec | 0,3240 | 0,1875 | 0,4333 | 0,2151 | 0,8278 | 0,1299 | 0,6924 | -0,202 | -0,163 | -0,173 | 1,10 |
| SASRec mélangé | 0,0697 | 0,0352 | 0,1228 | 0,0485 | 0,6831 | 0,1861 | 0,7021 | -0,025 | +0,193 | +0,284 | 1,09 |

La popularité n'a pas d'entraînement. Pour EASE, la durée est celle de tout le script (1,5 s).

### Question 2 : Biais de popularité

La popularité, EASE et la BCE amplifient la popularité pour les trois groupes, et ce sont les utilisateurs de niche qui ont le ΔGAP le plus élevé. Pour la popularité, c'est énorme (+2,84), et pour EASE et la BCE c'est autour de +0,5. Ce sont aussi les trois modèles qui ont la couverture la plus basse.

Les Two-Tower avec logQ amplifient aussi pour tout le monde, mais moins, et plus pour les blockbuster que pour les niche. BPR est presque neutre pour les niche (-0,054) et amplifie un peu pour les deux autres groupes. La softmax sans correction fait l'inverse des autres : elle recommande des films beaucoup moins populaires que les profils, avec la couverture la plus haute (99,6 %), mais elle est peu précise.

SASRec, le meilleur en NDCG, n'amplifie la popularité pour aucun groupe : ses ΔGAP sont entre -0,16 et -0,20, donc il recommande des films un peu moins populaires que les profils. Ce n'est pas exactement le moins biaisé, car BPR a des ΔGAP plus proches de 0 et la softmax seule couvre plus de films. Mais il a une bonne couverture (69 %) et il est de loin le plus précis.

### Question 3 : Coupure temporelle globale

D'après le journal de `ex1.sh`, il reste 523 utilisateurs de validation et 1 180 de test, contre 6 040 en leave-last-out. 171 utilisateurs de test n'ont aucun historique d'entraînement, soit 14,5 %.

| Modèle | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | HR@10_s100 |
|---|---|---|---|---|---|
| Popularité | 0,0568 | 0,0309 | 0,0949 | 0,0405 | 0,4805 |
| Two-Tower (`sm-logq-global`) | 0,0398 | 0,0193 | 0,0746 | 0,0280 | 0,4559 |
| SASRec (`ce-global`) | 0,0576 | 0,0282 | 0,0966 | 0,0381 | 0,5585 |

Le classement n'est pas le même. En leave-last-out, on avait SASRec, puis le Two-Tower, puis la popularité, avec de grands écarts. Ici, la popularité et SASRec sont à égalité : SASRec est devant de 0,0008 en Recall@10, ce qui correspond à un seul utilisateur sur 1 180, et la popularité est un peu devant en NDCG@10. Le Two-Tower passe dernier. Le NDCG@10 de SASRec tombe de 0,1875 à 0,0282.

La coupure globale est le protocole le plus proche d'un déploiement. En vrai, on entraîne le modèle avec les données d'hier pour prédire demain, pour tous les utilisateurs en même temps. En leave-last-out, le film de test d'un utilisateur peut être plus ancien que des interactions d'autres utilisateurs qui ont servi à l'entraînement. Le modèle a donc vu des informations du futur. En plus, le film de test suit directement le film de validation, souvent à la même seconde, ce qui peut aider SASRec.

Pour un utilisateur sans historique d'entraînement, le Two-Tower n'a jamais mis à jour son embedding. Il reste à sa valeur aléatoire de départ, donc ses recommandations sont faites au hasard. Avec les features, il pourrait au moins utiliser le sexe, l'âge et la profession. SASRec n'a pas d'embedding d'utilisateur : il lit la séquence des films vus. Comme ces utilisateurs ont vu au moins un film entre T_val et T_test, SASRec peut leur faire une recommandation sans être réentraîné.

Je n'ai pas comparé les ΔGAP niche avec la coupure globale (+8,92 pour la popularité). Les utilisateurs sans historique d'entraînement ont un profil vide, donc une popularité de profil de 0, et le code les classe dans le groupe niche. Ça gonfle la valeur.

### Question 4 : Les métriques échantillonnées

Le classement n'est pas le même que sur tout le catalogue. En leave-last-out :

| Rang | NDCG@10, tout le catalogue | HR@10_s100 |
|---|---|---|
| 1 | SASRec | SASRec |
| 2 | EASE | sm-logq |
| 3 | sm-logq-feat | sm-logq-feat |
| 4 | sm-logq | EASE |
| 5 | sm-logq-t05 | SASRec mélangé |
| 6 | SASRec mélangé | BCE |
| 7 | BCE | sm-logq-t05 |
| 8 | BPR | BPR |
| 9 | sm | sm |
| 10 | Popularité | Popularité |

Les extrêmes ne bougent pas, car les écarts sont très grands. Mais au milieu, des modèles s'échangent : EASE passe de la 2e à la 4e place, et `sm-logq-t05` de la 5e à la 7e.

La coupure globale donne l'exemple le plus gênant. Avec 100 négatifs, SASRec paraît nettement meilleur que la popularité (0,5585 contre 0,4805), alors que sur tout le catalogue ils sont à égalité. Avec la métrique échantillonnée, j'aurais choisi SASRec en pensant avoir un vrai gain. Elle récompense les modèles qui placent souvent la cible dans les quelques centaines de premiers, alors qu'un utilisateur ne voit que le haut de la liste. Il faut donc évaluer sur tout le catalogue.

### Question 5 : Recommandation pour une plateforme de vidéo

Avec 10 millions d'articles et 50 ms par requête, on ne peut pas donner un score à tout le catalogue avec un gros modèle. Je prendrais une architecture en trois étages.

Le premier étage est le retrieval, qui garde environ 500 candidats. J'utiliserais un Two-Tower avec des features, pour que les nouvelles vidéos aient tout de suite un vecteur. Avec les identifiants seuls, il était dernier sur la coupure globale, donc il faudrait aussi le réentraîner souvent pour que les nouveaux utilisateurs aient un embedding appris. La perte serait la softmax in-batch avec la correction logQ, car c'est la meilleure des quatre pertes de l'exercice 4. J'ajouterais des négatifs uniformes à ceux du batch, pour que les vidéos peu vues soient aussi vues comme négatifs. Je mettrais un SASRec en deuxième source : il utilise les dernières vidéos regardées, marche pour les nouveaux utilisateurs dès les premiers visionnages, et on a vu que son état final peut servir de requête à FAISS. Les vecteurs des vidéos sont calculés à l'avance et mis dans un index approximatif de type IVF, car la recherche exacte serait trop lente. La popularité sert de secours pour un utilisateur sans historique.

Le deuxième étage est le ranking. Un réseau plus gros note les 500 candidats avec des features croisées entre l'utilisateur et la vidéo, et le contexte. Il est entraîné avec une BCE pour chaque objectif (clic, durée de visionnage), avec comme négatifs les vidéos affichées mais pas cliquées.

Le troisième étage est le re-ranking. Il retire les vidéos déjà vues et ajoute de la diversité, pour ne pas montrer dix vidéos identiques ou seulement des vidéos populaires.

Pour l'évaluation hors ligne, j'utiliserais la coupure temporelle globale, puisqu'on a vu que le leave-last-out donne des résultats trop optimistes pour le Two-Tower et SASRec. Je classerais sur tout le catalogue en retirant les vidéos déjà vues, sans négatifs échantillonnés. Je mesurerais le Recall@500 pour le retrieval et le NDCG@10 pour le ranking, avec plusieurs graines et toujours la popularité comme baseline. La décision finale se prendrait avec un test A/B, car les données hors ligne dépendent de ce que l'ancien système a montré.

En plus de la précision, je suivrais la popularité moyenne, la couverture et le ΔGAP par groupe, surtout pour les utilisateurs de niche. Je suivrais aussi les résultats sur les nouveaux utilisateurs et les nouvelles vidéos, le rappel de l'index par rapport à la recherche exacte, et la latence des requêtes les plus lentes, pour vérifier qu'on reste sous 50 ms.

### Question 6 (bonus) : EASE

Le meilleur lambda sur la validation est 300. EASE obtient un NDCG@10 de 0,0476 et un Recall@10 de 0,0972. Il est donc deuxième, derrière SASRec mais devant tous les Two-Tower, dont le meilleur a un NDCG@10 de 0,0409. Pourtant, c'est un modèle linéaire, sans réseau ni descente de gradient, calculé en 1,5 s.

Sa faiblesse est le biais de popularité : il amplifie plus que les Two-Tower avec logQ, et sa couverture est plus basse (37 %). En plus, il faut inverser une matrice de la taille du catalogue. C'est facile avec 3 706 films, mais impossible avec 10 millions d'articles.

C'est la même leçon que pour NCF. On croyait que son MLP battait la factorisation matricielle, mais la comparaison se faisait avec une baseline mal réglée. Ici, si je n'avais comparé mes Two-Tower qu'à la popularité, j'aurais conclu qu'ils étaient très bons. Il faut donc toujours comparer un réseau à des baselines simples et bien réglées. La comparaison a quand même une limite : j'ai choisi lambda parmi 4 valeurs, alors que je n'ai essayé que deux valeurs de tau pour le Two-Tower. EASE utilise aussi le film de validation au moment du test, ce que le Two-Tower ne fait pas.
