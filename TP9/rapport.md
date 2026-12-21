# TP9 : Prévision de consommation électrique

## Exercice 0 : Mise en place

J'ai créé le dossier `TP9` avec `logs/` et `figs/`, puis les fichiers `.gitignore`, `tp9_env.sh`, `check_env.py` et `ex0.sh`. J'ai installé `chronos-forecasting` 2.3.2 et `matplotlib`, qui manquait dans mon environnement. `pip check` n'a signalé aucun nouveau conflit. J'ai ensuite soumis `ex0.sh` :

![Sortie de ex0.sh](captures/ex0_check_env.png)

Les données viennent du jeu ElectricityLoadDiagrams20112014 (Artur Trindade, UCI Machine Learning Repository, 2015, doi:10.24432/C58C86, licence CC BY 4.0).

### Question 1 : Versions, GPU et test de Chronos-2

J'ai torch 2.11.0+cu128, transformers 5.20.2 et chronos 2.3.2. Le GPU est une NVIDIA L4 avec 23,7 Go de mémoire. La ligne de Chronos-2-small est :

```
Chronos-2-small : quantiles (1, 24, 3), MAE de la médiane 0.017 (amplitude 1), 20 ms sur CPU
```

Oui, la MAE de 0,017 me paraît raisonnable : c'est 1,7 % de l'amplitude de la sinusoïde. En prédisant toujours la moyenne (10), on aurait une MAE d'environ 0,64. Le modèle a donc bien reconnu la période de 24 et prolonge la courbe, sans avoir été entraîné dessus. Par contre le test est très facile, car la série est régulière et sans bruit.

## Exercice 1 : Regarder la série d'abord

Dans `explore.py`, il fallait regrouper les heures par jour de la semaine pour obtenir la semaine type :

```python
# 2. Profils moyens : heure de la journée x jour de la semaine (chaque client ramené à sa moyenne)
z = pd.DataFrame(y / scale, index=idx).mean(axis=1)            # profil agrégé, sans unité
prof = z.groupby([idx.dayofweek, idx.hour]).mean().unstack()  # (7 jours, 24 heures)
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(prof.to_numpy().ravel())
ax.set_xticks(np.arange(0, 168, 24), ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"])
ax.set_ylabel("conso / moyenne du client")
ax.set_title("Semaine type (moyenne 2012-2014)")
fig.tight_layout()
fig.savefig("figs/semaine_type.png", dpi=120)
```

`dayofweek` vaut 0 pour lundi et 6 pour dimanche, donc les jours sont dans le même ordre que les étiquettes du graphique. J'ai soumis `ex1.sh` :

![Sortie de ex1.sh](captures/ex1_explore.png)

### Question 1 : Échelles

| Client | Consommation moyenne (kW) |
|---|---|
| Le plus petit | 2,46 |
| Le médian | 147,5 |
| Le plus gros | 50 133 |

![Trois clients sur quatre semaines](figs/clients.png)

Le plus gros client consomme 20 384 fois plus que le plus petit. La MAE est en kW, donc une moyenne sur tous les clients dépendrait surtout des plus gros. Le client qui la dominerait est le plus gros, MT_362, en bas de la figure. Une erreur de 1 % sur lui représente environ 500 kW, soit plus de 3 fois la consommation totale du client médian. Un modèle pourrait se tromper complètement sur les petits clients sans que la MAE bouge. Il faut donc une métrique sans unité, comme la MASE, qui divise l'erreur de chaque client par une erreur de référence du même client.

### Question 2 : Saisonnalités

![Semaine type](figs/semaine_type.png)

Chaque jour a la même forme : un creux vers 4 h (environ 0,62 fois la moyenne), une montée le matin, un plateau vers 1,2 dans la journée, puis un pic vers 19 h (environ 1,3). La consommation double donc entre la nuit et le soir. C'est la saisonnalité journalière qui domine.

En moyenne, le week-end ne se distingue pas nettement. Le samedi ressemble à un jour de semaine, avec un pic un peu plus bas (1,27). Le dimanche est un peu plus différent : il y a un creux l'après-midi et le pic du soir ne monte qu'à 1,2. C'est peu par rapport à l'écart entre le jour et la nuit. Mais c'est une moyenne sur 321 clients, donc certains ont peut-être un week-end plus marqué.

Je choisirais m = 24 pour la naïve saisonnière, car le cycle journalier est le plus fort et la veille est l'information la plus récente. m = 168 est aussi défendable, puisqu'on garde alors le bon jour de la semaine : je compare les deux à l'exercice 3. Pour l'échelle de la MASE, je prends aussi m = 24. C'est la convention pour des données horaires, et il faut surtout garder la même échelle pour tous les modèles.

### Question 3 : Changements d'heure

![Nuits de changement d'heure](figs/changement_heure.png)

La nuit du dernier dimanche de mars, la consommation de 1 h s'effondre : entre 0,16 et 0,20 fois la moyenne, alors qu'un dimanche ordinaire est vers 0,6. La nuit du dernier dimanche d'octobre, c'est l'inverse : elle monte entre 1,05 et 1,12. La valeur de 0 h est aussi touchée, un peu trop basse en mars (0,56 en 2013) et un peu trop haute en octobre (0,84).

Ce ne sont pas de vraies mesures de la consommation à cette heure. Le jour de mars n'a que 23 heures, mais le fichier a toujours 96 quarts d'heure, donc l'heure qui n'existe pas est remplie avec des zéros. Le jour d'octobre a 25 heures, et les deux heures qui portent le même nom sont additionnées. Les clients n'ont pas changé de comportement.

Il vaut mieux les corriger, sinon le modèle peut apprendre un creux et un pic qui n'existent pas, et la naïve saisonnière recopie l'erreur le lendemain ou la semaine d'après. Les dates sont fixées par le calendrier, donc on les connaît à l'avance et les utiliser n'est pas une fuite. En mars, on peut remplacer la valeur par la moyenne des heures voisines, ou par la même heure de la veille. En octobre, on peut diviser par deux les quarts d'heure doublés. Il faut utiliser seulement des valeurs situées avant l'origine de la prévision, et pas une moyenne calculée sur toute la série. Ici je garde les données fournies : cela ne concerne qu'une nuit deux fois par an, et tous les modèles ont les mêmes données.

### Question 4 : Zéros

6 clients ont plus de 10 % d'heures à zéro. Ces zéros n'ont pas tous la même signification. Un client n'a plus aucune consommation après le 23 septembre 2012, et un autre après le 18 décembre 2014 : ils ont peut-être arrêté leur activité ou quitté le fournisseur. Les autres consomment encore le 31 décembre 2014, donc leurs zéros sont des interruptions temporaires : un site fermé une partie du temps, ou un compteur qui n'envoie rien. Avec les données seules, je ne peux pas savoir.

Si la série d'entraînement d'un client est constante, la naïve saisonnière ne se trompe jamais et le dénominateur de la MASE vaut 0. La MASE est alors infinie, ou indéfinie (0/0) si la prévision est parfaite. Dans `data.py`, `mase_scale` ajoute `eps = 1e-3` au dénominateur pour éviter la division par zéro. Mais si ce client se remettait à consommer, sa MASE serait énorme et pourrait dominer la moyenne à elle seule.

## Exercice 2 : Un backtesting sans fuite

### Étape 1 : Le module commun

Dans `data.py`, les blocs de validation et de test font 28 jours, donc 24 × 28 heures. La normalisation et l'échelle de la MASE n'utilisent que ce qui se trouve avant `train_end` :

```python
def fold_bounds(timestamps, fold: int) -> dict:
    """Indices des trois blocs du pli : [0, train_end), [train_end, val_end), [val_end, test_end)."""
    test_start = int(np.flatnonzero(timestamps == FOLDS[fold])[0])
    val_end = test_start
    train_end = val_end - 24 * VAL_DAYS
    test_end = test_start + 24 * TEST_DAYS
    return {"train_end": train_end, "val_end": val_end, "test_end": test_end}


def fit_scaler(y: np.ndarray, train_end: int, eps: float = 1e-3):
    """Moyenne et écart-type de chaque client, calculés sur la partie entraînement du pli SEULEMENT."""
    past = y[:train_end]
    return past.mean(0), past.std(0) + eps


def mase_scale(y: np.ndarray, train_end: int, m: int = M, eps: float = 1e-3) -> np.ndarray:
    """Dénominateur de la MASE : erreur absolue moyenne de la naïve saisonnière (période m),
    sur la partie entraînement de chaque client. (C,)"""
    past = y[:train_end]
    return np.abs(past[m:] - past[:-m]).mean(0) + eps


def daily_origins(start: int, end: int) -> np.ndarray:
    """Origines à 00 h dont toute la cible [t, t+H) tient dans [start, end)."""
    return np.arange(start, end - H + 1, 24)
```

`past[m:] - past[:-m]` compare chaque heure à la même heure `m` pas plus tôt. Dans `daily_origins`, la dernière origine possible est `end - H`, et le `+ 1` est là parce que `np.arange` exclut la borne de fin.

Pour une fenêtre d'origine t, le contexte va de t - L à t - 1 et la cible de t à t + H - 1 :

```python
def windows_at(y: np.ndarray, origins: np.ndarray):
    """Toutes les fenêtres (client, origine) : contextes (N, L), cibles (N, H), client (N,), origine (N,).

    Ordre : origine d'abord, puis client (les 321 séries d'une même origine sont contiguës)."""
    C = y.shape[1]
    t = np.repeat(origins, C)
    c = np.tile(np.arange(C), len(origins))
    ctx = y[t[:, None] + np.arange(-L, 0), c[:, None]]
    tgt = y[t[:, None] + np.arange(0, H), c[:, None]]
    return ctx, tgt, c, t
```

À l'entraînement, une fenêtre occupe L + H heures. Son début doit donc être au plus à `end - (L + H)` pour que la cible ne dépasse pas la fin du bloc :

```python
def sample_windows(yn: torch.Tensor, end: int, batch: int, gen: torch.Generator):
    """Tire `batch` fenêtres univariées au hasard (début s, client c) dont contexte ET cible
    tiennent dans [0, end). Équivalent vectorisé de SlidingWindowDataset (stride 1), mélangé
    sur les clients. Renvoie x (B, L) et y (B, H)."""
    T, C = yn.shape
    s = torch.randint(0, end - (L + H) + 1, (batch,), generator=gen).to(yn.device)
    c = torch.randint(0, C, (batch,), generator=gen).to(yn.device)
    idx = s[:, None] + torch.arange(L + H, device=yn.device)
    w = yn[idx, c[:, None]]
    return w[:, :L], w[:, L:]
```

### Étape 2 : Les fenêtres et les tests

J'ai soumis `ex2.sh`, qui crée les fenêtres puis lance les tests anti-fuite :

![Sortie de ex2.sh](captures/ex2_windows.png)

Tous les tests passent sur les trois plis.

### Question 1 : Les fenêtres et leur empreinte

| Pli | Fin de l'entraînement | Fin de la validation | Fin du test | Fenêtres (validation / test) | Empreinte |
|---|---|---|---|---|---|
| 1 | 2014-03-09 (19 176 h) | 2014-04-06 | 2014-05-04 | 8 988 / 8 988 | 079a44a0eed12fb4 |
| 2 | 2014-07-06 (22 032 h) | 2014-08-03 | 2014-08-31 | 8 988 / 8 988 | 7a9a691a76f9b503 |
| 3 | 2014-11-02 (24 888 h) | 2014-11-30 | 2014-12-28 | 8 988 / 8 988 | 50c49821067a0891 |

L'entraînement commence toujours le 2012-01-01. On retrouve bien 28 × 321 = 8 988 fenêtres par bloc.

L'empreinte est calculée à partir du contenu des fenêtres de test. Si une seule valeur change, elle change aussi. En la recopiant dans chaque fichier de prédictions, `evaluate.py` peut vérifier que le modèle a prédit exactement ces fenêtres-là, dans le même ordre, et ignorer le fichier sinon. Sans ça, si je modifiais les fenêtres en oubliant de relancer un modèle, je comparerais des scores calculés sur des données différentes sans m'en rendre compte.

### Question 2 : Normalisation

(a) Une normalisation sur toute la série ferait passer la moyenne et l'écart-type de la période de test dans l'entraînement, donc le niveau futur de chaque client. Par exemple, on a vu à l'exercice 1 qu'un client ne consomme plus rien après le 18 décembre 2014, en plein dans le test du pli 3. Ses zéros feraient baisser sa moyenne globale. Les données d'entraînement normalisées dépendraient alors d'un arrêt qui n'a pas encore eu lieu.

(b) Non. En production, on prévoit demain à partir de ce qu'on a jusqu'à ce soir. Les valeurs futures n'existent pas encore, donc on ne peut pas les mettre dans une moyenne.

(c) RevIN n'est pas une fuite : il utilise la moyenne et l'écart-type du contexte, qui est entièrement avant l'origine. On connaît ces valeurs au moment de prévoir.

RevIN rend la normalisation par pli presque inutile pour l'entrée du réseau : il recentre et réduit chaque fenêtre, donc le réseau voit la même forme quelle que soit la normalisation d'avant. Mais elle garde un rôle dans la perte. Après RevIN inverse, l'erreur est calculée sur les valeurs normalisées par client. Sans cette normalisation, elle serait en kW et les plus gros clients domineraient l'entraînement.

Ma prédiction : avec RevIN, la fuite par la normalisation ne changera presque pas les résultats, car le réseau verra pratiquement les mêmes entrées.

### Question 3 : Les contextes qui débordent sur la validation et le test

Ce n'est pas une fuite, ni pour la validation ni pour le test. Le 8 avril à minuit, la consommation du 7 avril est déjà connue, et celle des deux semaines d'avant aussi. En production, on utiliserait aussi les dernières heures mesurées. Il faut seulement que tout le contexte soit avant l'origine de la prévision, et c'est ce que vérifie le test « contexte = y[t-L:t] ».

Il y aurait une fuite si le modèle était entraîné sur ces valeurs, ou si on s'en servait pour choisir le meilleur pas avant de prédire le 7 avril. Ici le 7 avril sert seulement d'entrée pour les jours suivants : les poids et la normalisation ne changent plus.

### Question 4 : Pourquoi pas 10 % des fenêtres au hasard

Pour des images, les exemples sont à peu près indépendants. Ici les fenêtres se recouvrent : deux fenêtres du même client décalées d'une heure ont 359 heures communes sur 360. Avec un tirage au hasard, presque chaque fenêtre de test aurait une voisine quasi identique dans l'entraînement, et le modèle aurait déjà vu la plupart des réponses.

De plus, le modèle serait entraîné sur des données postérieures à certaines fenêtres de test. Il s'agirait de compléter un trou entre des valeurs connues, et plus de prévoir l'avenir. Le score serait donc trop optimiste.

## Exercice 3 : Baselines et métriques

### Étape 1 : Les métriques

Dans `metrics.py`, `y` a la forme (B, H) et `q_hat` la forme (B, H, K). J'ajoute donc une dimension à `y` pour le comparer aux K quantiles :

```python
def pinball_loss(q_hat: torch.Tensor, y: torch.Tensor, alphas: torch.Tensor) -> torch.Tensor:
    """q_hat (B, H, K) quantiles prédits, y (B, H) observé, alphas (K,) niveaux. Renvoie (B, H, K)."""
    u = y.unsqueeze(-1) - q_hat
    return torch.maximum(alphas * u, (alphas - 1) * u)
```

La MASE divise l'erreur de chaque fenêtre par l'échelle de son client. Le CRPS fait la moyenne de la pinball sur les quantiles, donc sur la dernière dimension :

```python
def mase(y: torch.Tensor, y_hat: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """MASE de chaque fenêtre : MAE sur l'horizon / MAE de la naïve saisonnière sur l'entraînement.
    y, y_hat (N, H) ; scale (N,) : échelle du client de chaque fenêtre."""
    return (y - y_hat).abs().mean(1) / scale


def crps_from_quantiles(y: torch.Tensor, q_hat: torch.Tensor, alphas: torch.Tensor) -> torch.Tensor:
    """CRPS approché de chaque point : (2/K) Σ_k ρ_αk(y - q_k). y (N, H), q_hat (N, H, K) -> (N, H)."""
    return 2 * pinball_loss(q_hat, y, alphas).mean(-1)
```

Pour la couverture, la valeur observée doit être entre les deux bornes :

```python
def coverage(y: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> float:
    """Part des valeurs observées dans [lo, hi]."""
    return ((y >= lo) & (y <= hi)).float().mean().item()
```

### Étape 2 : Les baselines

Dans `baselines.py`, la naïve répète la dernière valeur du contexte, et la naïve saisonnière répète les m dernières. Le résidu est la valeur observée moins la prévision, et je prends ses quantiles pour chaque client :

```python
def naive(ctx: torch.Tensor) -> torch.Tensor:
    """Dernière valeur observée, répétée sur l'horizon. ctx (N, L) -> (N, H)."""
    return ctx[:, -1:].expand(-1, H)


def seasonal_naive(ctx: torch.Tensor, m: int) -> torch.Tensor:
    """ŷ_{T+h} = y_{T+h-m⌈h/m⌉} : on répète la dernière saison complète. ctx (N, L) -> (N, H)."""
    reps = -(-H // m)                                          # ⌈H/m⌉
    return ctx[:, -m:].repeat(1, reps)[:, :H]


def residual_quantiles(point_val, y_val, client_val, n_clients, alphas):
    """Quantiles empiriques des résidus de validation, par client (toutes heures de l'horizon
    confondues). Renvoie (C, K)."""
    r = y_val - point_val                                      # (N_val, H)
    out = torch.empty(n_clients, len(alphas))
    for c in range(n_clients):
        out[c] = torch.quantile(r[client_val == c].flatten(), alphas)
    return out
```

Pour le test, chaque fenêtre reçoit les quantiles de résidus de son client :

```python
    for name, f in methods.items():
        t0 = time.perf_counter()
        rq = residual_quantiles(f(w["ctx_val"]), w["y_val"], w["client_val"], C, QUANTILES)
        point = f(w["ctx_test"])                               # (N, H)
        q_hat = point.unsqueeze(-1) + rq[w["client_test"]].unsqueeze(1)    # (N, H, K)
        save_preds(name, w, q_hat, n_params=0, train_s=0.0,
                   infer_s=time.perf_counter() - t0, device="cpu", seed=0)
```

Dans `evaluate.py`, la MASE utilise la médiane, et l'intervalle à 80 % va du premier au dernier quantile :

```python
        rows.append({
            "model": p["model"], "fold": k,
            "MASE": round(mase(y, q[..., MEDIAN], scale).mean().item(), 4),
            "CRPS": round(wql(y, q, QUANTILES), 4),
            "cov80": round(coverage(y, q[..., 0], q[..., -1]), 4),
            "width80": round(((q[..., -1] - q[..., 0]).mean() / y.abs().mean()).item(), 4),
            "crossing": round(p["crossing"], 4),
            "n_params": p["n_params"], "train_s": round(p["train_s"], 1),
            "infer_s_per_1k": round(1000 * p["infer_s"] / len(y), 4), "device": p["device"],
        })
```

J'ai soumis `ex3.sh` :

![Sortie de ex3.sh](captures/ex3_baselines.png)

### Question 1 : MASE et CRPS des baselines

| Baseline | MASE pli 1 | MASE pli 2 | MASE pli 3 | CRPS pli 1 | CRPS pli 2 | CRPS pli 3 |
|---|---|---|---|---|---|---|
| Naïve | 3,057 | 3,742 | 3,419 | 0,2541 | 0,2803 | 0,2339 |
| Naïve saisonnière m = 24 | **0,919** | **0,992** | 1,265 | **0,0639** | **0,0590** | 0,0891 |
| Naïve saisonnière m = 168 | 1,101 | 1,300 | **1,163** | 0,0905 | 0,0784 | **0,0768** |

La naïve m = 24 gagne sur les plis 1 (avril) et 2 (août), et la naïve m = 168 gagne sur le pli 3 (décembre), avec la MASE comme avec le CRPS.

La naïve m = 24 se trompe forcément quand un jour ne ressemble pas à la veille : le samedi (elle recopie un vendredi), le lundi (elle recopie un dimanche), les jours fériés et leur lendemain. La naïve m = 168 compare toujours le même jour de la semaine, donc elle évite l'erreur du week-end. Mais elle se trompe quand le niveau a changé en une semaine, par exemple avec la météo, ainsi que les jours fériés et une semaine après.

En avril et en août, l'information la plus récente semble donc compter plus que le bon jour de la semaine. C'est logique avec la semaine type, où le week-end se distingue peu. En décembre, c'est surtout la naïve m = 24 qui se dégrade (1,265 contre 0,992 en août). Les jours se ressemblent donc moins d'un jour à l'autre. Une explication possible est que l'écart entre la semaine et le week-end est plus marqué à cette période, et que Noël ajoute des jours particuliers.

### Question 2 : Lire la MASE

Le dénominateur de la MASE est l'erreur de la naïve m = 24 sur l'entraînement, pas sur le test. On divise donc deux erreurs mesurées sur des périodes différentes. Si la période de test est plus facile que la moyenne de l'entraînement, la MASE est sous 1 (0,919 au pli 1). Si elle est plus difficile, elle passe au-dessus (1,265 au pli 3).

Une MASE de 0,8 veut dire que l'erreur est en moyenne 20 % plus faible que celle de la naïve saisonnière sur l'entraînement. Pour savoir si un modèle bat la naïve sur le test, il faut comparer sa MASE à celle de la naïve sur le même pli, et pas à 1.

Le WQL ne pèse pas les clients de la même façon. La MASE divise l'erreur de chaque client par sa propre échelle, puis fait la moyenne : tous les clients ont le même poids. Le WQL additionne les erreurs en kWh de tous les clients, puis divise par la consommation totale : les gros clients comptent beaucoup plus. Un modèle peut donc avoir un bon WQL en étant mauvais sur beaucoup de petits clients.

### Question 3 : La naïve à 24 heures

La naïve a une MASE entre 3,1 et 3,7, soit environ 3 à 4 fois l'erreur des naïves saisonnières. L'origine est à minuit, donc elle recopie la consommation de 23 h pendant toute la journée suivante. Or la consommation varie du simple au double entre la nuit et le soir. La prévision est une ligne droite qui est trop haute la nuit et trop basse la journée. Elle serait correcte pour prévoir l'heure suivante, mais pas une journée entière, car elle ignore le cycle journalier.

### Question 4 : Couverture des baselines

| Baseline | Pli 1 | Pli 2 | Pli 3 |
|---|---|---|---|
| Naïve | 76,6 % | 80,6 % | 70,7 % |
| Naïve saisonnière m = 24 | 77,8 % | 82,1 % | 75,3 % |
| Naïve saisonnière m = 168 | 73,0 % | 79,2 % | 76,5 % |

On est proche de 80 % au pli 2, mais en dessous aux plis 1 et 3, jusqu'à 70,7 %. Sur 7 cas sur 9, l'intervalle est trop étroit.

La première raison est que la série n'est pas stationnaire. Les résidus viennent des 28 jours avant le test, et la période de test peut être plus difficile à prévoir (vacances, jours fériés, météo). Les erreurs de novembre ne ressemblent pas forcément à celles de décembre.

La deuxième raison est qu'il y a peu de données pour estimer ces quantiles. Chaque client a seulement 28 jours de validation, et les erreurs des heures d'une même journée se ressemblent. On a donc beaucoup moins de 28 × 24 = 672 erreurs vraiment indépendantes, et quelques jours inhabituels suffisent à décaler les quantiles.

## Exercice 4 : Quatre modèles entraînés

### Étape 1 : Les modèles

Pour DLinear, les deux couches linéaires vont du contexte (L valeurs) vers H × K quantiles. La première reçoit la tendance et la deuxième le reste, c'est-à-dire la série moins la tendance :

```python
class DLinear(nn.Module):
    """Tendance (moyenne mobile) + reste, chacun projeté par une couche linéaire L -> H·K."""

    def __init__(self, L, H, K, k=25):
        super().__init__()
        self.H, self.K = H, K
        self.pad, self.avg = (k - 1) // 2, nn.AvgPool1d(k, stride=1)
        self.lin_trend = nn.Linear(L, H * K)
        self.lin_season = nn.Linear(L, H * K)

    def forward(self, x):                                      # x : (B, L, 1)
        x = x.transpose(1, 2)                                  # (B, 1, L)
        xp = torch.cat([x[..., :1].expand(-1, -1, self.pad), x,
                        x[..., -1:].expand(-1, -1, self.pad)], dim=-1)
        trend = self.avg(xp)                                   # (B, 1, L) : même longueur que x
        out = self.lin_trend(trend) + self.lin_season(x - trend)
        return out.view(-1, self.H, self.K)
```

Pour le LSTM, l'entrée est maintenant un nombre réel et plus un indice, donc `nn.Embedding` devient `nn.Linear(1, embedding_dim)`. La sortie est lue au dernier pas seulement, quand le réseau a vu tout le contexte :

```python
class LSTMForecaster(nn.Module):
    """Même squelette que MusicModel (CI 4) : embedding -> LSTM -> fc. Trois lignes changent."""

    def __init__(self, H, K, embedding_dim=64, hidden_size=256):
        super().__init__()
        self.H, self.K = H, K
        self.embedding = nn.Linear(1, embedding_dim)            # CI 4 : nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.LSTM(embedding_dim, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, H * K)                 # CI 4 : nn.Linear(hidden_size, vocab_size)

    def forward(self, x):                                      # x : (B, L, 1) réels, plus des indices
        embeds = self.embedding(x)                             # (B, L, embedding_dim)
        out, _ = self.rnn(embeds)                              # (B, L, hidden_size)
        return self.fc(out[:, -1]).view(-1, self.H, self.K)    # CI 4 : self.fc(out), une sortie par pas
```

Pour le TCN, une convolution causale ne doit jamais voir le futur. Il faut donc ajouter (k - 1) × d zéros à gauche, et aucun à droite :

```python
class CausalConv1d(nn.Conv1d):
    """Convolution causale : on ne remplit qu'à gauche, de (k - 1)·d positions."""

    def __init__(self, c_in, c_out, k, dilation):
        super().__init__(c_in, c_out, k, dilation=dilation)
        self.left = (k - 1) * dilation

    def forward(self, x):
        return super().forward(F.pad(x, (self.left, 0)))
```

Le champ réceptif utilise la somme des dilatations, et la prévision se lit au dernier pas :

```python
    def receptive_field(self) -> int:
        """Deux convolutions par bloc : R = 1 + 2 (k - 1) Σ d_i."""
        return 1 + 2 * (self.k - 1) * sum(self.dilations)

    def forward(self, x):                                      # x : (B, L, 1)
        h = self.blocks(x.transpose(1, 2))                     # (B, channels, L)
        return self.fc(h[:, :, -1]).view(-1, self.H, self.K)   # dernier pas : il a vu tout le champ réceptif
```

Pour PatchTST, le nombre de patchs suit la même formule que pour une convolution. La tête reçoit tous les tokens mis bout à bout, soit `n_patches × d_model` valeurs :

```python
class PatchTST(nn.Module):
    """Patchs de P pas (pas de glissement S) -> tokens -> encodeur Transformer -> tête aplatie."""

    def __init__(self, L, H, K, P=16, S=8, d_model=128, n_heads=8, n_layers=3, d_ff=256, dropout=0.2):
        super().__init__()
        self.H, self.K, self.P, self.S = H, K, P, S
        self.n_patches = (L - P) // S + 1                      # 41 pour L = 336
        self.proj = nn.Linear(P, d_model)
        self.pos = nn.Parameter(0.02 * torch.randn(1, self.n_patches, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Flatten(1), nn.Dropout(dropout),
                                  nn.Linear(self.n_patches * d_model, H * K))

    def forward(self, x):                                      # x : (B, L, 1)
        patches = x[..., 0].unfold(-1, self.P, self.S)        # (B, n_patches, P)
        z = self.encoder(self.proj(patches) + self.pos)        # (B, n_patches, d_model)
        return self.head(z).view(-1, self.H, self.K)
```

### Étape 2 : L'entraînement

Dans `train.py`, sans fuite volontaire, la normalisation et le tirage des fenêtres s'arrêtent à `train_end` :

```python
scaler_end = len(y) if args.leak == "scaler" else b["train_end"]
sample_end = len(y) if args.leak == "windows" else b["train_end"]
```

La perte compare la sortie du modèle à la cible :

```python
    x, tgt = sample_windows(yn, sample_end, args.batch, gen)
    loss = pinball_loss(model(x), tgt, alphas).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
```

À la fin, je recharge les poids du meilleur pas sur la validation avec `model.load_state_dict(best_state)`. Les prévisions sont normalisées par client, donc je multiplie par l'écart-type du client et j'ajoute sa moyenne pour revenir en kW :

```python
q_hat = q_n.cpu() * sd_t[c, None, None] + mu_t[c, None, None]  # retour en kW
```

J'ai aussi ajouté un affichage du champ réceptif, qui n'apparaît dans aucune sortie et dont j'ai besoin pour la question 2 :

```python
if args.model == "tcn":
    print(f"champ réceptif : {model.net.receptive_field()} pas")
```

J'ai soumis `ex4.sh` pour les 12 entraînements. Voici les sorties du pli 1 pour DLinear et le LSTM :

![DLinear et LSTM, pli 1](captures/ex4_dlinear_lstm.png)

Et pour le TCN et PatchTST :

![TCN et PatchTST, pli 1](captures/ex4_tcn_patchtst.png)

J'ai ensuite soumis `ex4b.sh` pour l'expérience de fuite. Le fichier `results_train.csv` résume tous les entraînements :

![Résumé des entraînements](captures/ex4_train_csv.png)

J'ai relancé `ex3.sh` pour évaluer tous les modèles avec `evaluate.py` :

![Métriques des baselines et des modèles entraînés](captures/ex4_evaluate.png)

### Question 1 : Du CI 4 au CI 9

| | CI 4 (texte, caractère suivant) | CI 9 (série, 24 prochaines heures) |
|---|---|---|
| Entrée | un indice de caractère parmi 95 : `nn.Embedding(vocab_size, embedding_dim)` | une valeur réelle : `nn.Linear(1, embedding_dim)` |
| Sortie | à chaque pas, des logits sur le vocabulaire : `self.fc(out)` | au dernier pas seulement, H × K = 216 valeurs : `self.fc(out[:, -1])` |
| Perte | entropie croisée | pinball sur 9 quantiles |
| Génération | récursive : on tire un caractère, on le remet en entrée, et on recommence | directe : les 24 heures sortent en un seul appel |

Au CI 4, le modèle prédisait un caractère à la fois, et le caractère tiré servait d'entrée pour le suivant. Ici, si on faisait pareil, une erreur sur la première heure serait réinjectée dans l'entrée et les erreurs s'accumuleraient sur 24 pas, alors que le modèle n'a vu que de vraies valeurs à l'entraînement. En plus, il sort 9 quantiles et pas une seule valeur, donc on ne saurait pas laquelle remettre en entrée. Comme l'horizon est toujours de 24 heures, c'est plus simple de tout sortir d'un coup.

Nombre de paramètres du LSTMForecaster :

| Couche | Calcul | Paramètres |
|---|---|---|
| RevIN | gamma + beta | 2 |
| embedding | 1 × 64 + 64 | 128 |
| rnn | 4 × (64 × 256 + 256 × 256 + 2 × 256) | 329 728 |
| fc | 256 × 216 + 216 | 55 512 |
| Total | | 385 370 |

Le LSTM a 4 blocs (trois portes et la cellule candidate), chacun avec des poids pour l'entrée, des poids pour l'état caché et deux biais dans PyTorch. Le total est bien celui affiché par `train.py` : 385 370.

### Question 2 : Champ réceptif du TCN

`receptive_field()` donne 509 pas. À la main : 1 + 2 × (3 - 1) × (1 + 2 + 4 + 8 + 16 + 32 + 64) = 1 + 4 × 127 = 509. Il couvre donc tout le contexte de 336 heures.

Avec n blocs, le champ réceptif vaut 1 + 4 × (2^n - 1). Avec 5 blocs on a 125 pas, ce qui ne suffit pas. Avec 6 blocs on a 253 pas. Il faut donc au minimum 6 blocs pour couvrir une semaine (168 pas).

### Question 3 : PatchTST

L'encodeur voit (336 - 16) / 8 + 1 = 41 tokens. Le coût de l'attention est quadratique : 41² = 1 681 paires au lieu de 336² = 112 896 avec un token par heure, soit environ 67 fois moins.

La plupart des paramètres sont dans la tête, la dernière couche linéaire. Elle a 41 × 128 = 5 248 entrées et 216 sorties, donc 5 248 × 216 + 216 = 1 133 784 paramètres, soit 74 % des 1 538 650 du modèle. L'encodeur Transformer n'en représente que le quart environ.

### Question 4 : Indépendance par canal

Le pli 1 a 19 176 heures d'entraînement, donc (19 176 - 360 + 1) × 321 = 18 817 × 321 = 6 040 257 fenêtres distinctes. Avec 2 000 pas de 256 fenêtres, on en tire 512 000, soit environ 8 %. Beaucoup se recouvrent, donc ce ne sont pas 6 millions d'exemples indépendants.

Un seul modèle pour 321 clients a 321 fois plus d'exemples qu'un modèle par client, donc il sur-apprend moins. Il apprend des formes communes, comme le cycle journalier, et peut s'appliquer à un nouveau client sans réentraînement. Il n'y a aussi qu'un seul modèle à entraîner et à maintenir.

En ignorant les autres clients, on perd ce qu'ils ont en commun au même moment. Si une vague de froid ou un jour férié fait bouger tous les clients en même temps, le modèle ne peut pas s'en servir pour les autres.

### Question 5 : Résultats

| Modèle | MASE pli 1 | MASE pli 2 | MASE pli 3 | CRPS pli 1 | CRPS pli 2 | CRPS pli 3 |
|---|---|---|---|---|---|---|
| Naïve | 3,057 | 3,742 | 3,419 | 0,2541 | 0,2803 | 0,2339 |
| Naïve saisonnière m = 24 | 0,919 | 0,992 | 1,265 | 0,0639 | 0,0590 | 0,0891 |
| Naïve saisonnière m = 168 | 1,101 | 1,300 | 1,163 | 0,0905 | 0,0784 | 0,0768 |
| DLinear | 0,816 | 0,892 | 1,055 | 0,0604 | 0,0568 | 0,0727 |
| LSTM | 0,963 | 1,046 | 1,179 | 0,0691 | 0,0645 | 0,0754 |
| TCN | 0,864 | 0,938 | 1,095 | 0,0633 | 0,0576 | 0,0728 |
| PatchTST | **0,789** | **0,855** | **0,999** | **0,0572** | **0,0509** | **0,0658** |

PatchTST, DLinear et le TCN battent la naïve saisonnière m = 24 sur les trois plis, avec les deux métriques. Le LSTM ne la bat que sur le pli 3. Sur les plis 1 et 2, il fait moins bien que recopier la veille, avec 385 370 paramètres.

DLinear fait mieux que le LSTM et le TCN sur les trois plis, même si l'écart de CRPS avec le TCN est presque nul au pli 3 (0,0727 contre 0,0728). Seul PatchTST le dépasse, avec une MASE plus basse de 3 à 5 %. Il n'a pourtant que deux couches linéaires et s'entraîne en 4 à 6 secondes.

Voici les courbes du pli 1 dans TensorBoard, avec la perte d'entraînement à gauche et la validation à droite (DLinear en bleu foncé, LSTM en jaune, PatchTST en rose, TCN en orange) :

![Courbes du pli 1 dans TensorBoard](captures/tb_fold1.png)

Le meilleur pas est le dernier (2 000) dans 10 cas sur 12. Les exceptions sont DLinear au pli 2 (1 800) et PatchTST au pli 2 (1 400). Pour DLinear et PatchTST, la validation ne bouge presque plus à la fin : au pli 1, PatchTST passe de 0,0734 au pas 1 200 à 0,0730 au pas 2 000. Le budget est donc à peu près suffisant. Pour le LSTM, elle baisse encore nettement, de 0,0959 au pas 1 600 à 0,0908 au pas 2 000. Pour le TCN aussi, mais moins (0,0828 à 0,0808). Le budget est trop court pour ces deux modèles, surtout pour le LSTM. Avec plus de pas, ils seraient peut-être mieux classés.

### Question 6 : Retour sur la fuite

![Sortie de ex4b.sh](captures/ex4b_fuite.png)

| Modèle (pli 1) | MASE | CRPS | Couverture 80 % |
|---|---|---|---|
| dlinear-ref | 0,816 | 0,0603 | 77,5 % |
| dlinear-leakscaler | 0,817 | 0,0604 | 77,9 % |
| dlinear-leakwindows | 0,813 | 0,0607 | 79,9 % |

`dlinear-ref` est le même modèle que DLinear, relancé sur la L4 : les chiffres sont presque les mêmes, mais pas tout à fait (CRPS de 0,0603 au lieu de 0,0604).

Ma prédiction était juste, la fuite par la normalisation ne change presque rien (0,817 contre 0,816). La fuite par les fenêtres ne se voit pas vraiment non plus : la MASE baisse de 0,003, mais le CRPS augmente un peu. Avec une seule graine, je ne peux rien conclure avec des écarts aussi petits.

Pour la normalisation, c'est l'effet de RevIN : il recentre et réduit chaque fenêtre avec son propre contexte, donc la moyenne et l'écart-type globaux disparaissent presque complètement de l'entrée.

Pour les fenêtres, il y a deux raisons. DLinear n'a que deux couches linéaires partagées entre les 321 clients : il apprend une règle moyenne et n'a pas la capacité de retenir des fenêtres précises. Et le test représente 28 jours sur 1 096, soit 2,6 % de la série. Très peu de fenêtres tirées contiennent donc les réponses du test, et elles sont noyées parmi 512 000 fenêtres.

### Question 7 : Une fuite sans effet est-elle acceptable ?

Non. On sait que l'effet est petit seulement parce qu'on a fait la comparaison avec un modèle sans fuite. Sans cette comparaison, on ne peut pas savoir si le score est honnête.

L'effet dépend aussi du modèle et des données. Il est faible ici grâce à RevIN et parce que DLinear est très simple. Un modèle sans RevIN, ou avec beaucoup plus de paramètres, pourrait en profiter davantage. Si on laisse la fuite dans le code et qu'on change de modèle plus tard, les scores peuvent devenir faux sans qu'on s'en rende compte.

Et en production on n'a pas les données futures, donc on ne pourrait pas refaire ce calcul. En plus c'est facile à éviter, il suffit de s'arrêter à `train_end`.

## Exercice 5 : Chronos-2 en zéro-shot

Dans `zeroshot_chronos.py`, l'entrée doit avoir la forme (séries, variables, historique). J'ajoute donc une dimension au milieu pour l'unique variable :

```python
inputs = ctx.float().unsqueeze(1)                              # (N, 1, L) : (séries, variables, historique)
```

Je demande le même horizon et les mêmes 9 quantiles que pour les autres modèles :

```python
quantiles, _ = pipe.predict_quantiles(inputs, prediction_length=H,
                                      quantile_levels=QUANTILES.tolist(),
                                      batch_size=args.batch_size,
                                      cross_learning=args.cross_learning)
```

La sortie est une liste avec un tenseur (1, H, K) par série. Je prends l'indice 0 pour enlever la dimension des variables, puis j'empile tout :

```python
q_hat = torch.stack([q[0] for q in quantiles])                 # liste de N tenseurs (1, H, K) -> (N, H, K)
```

J'ai soumis `ex5.sh`, qui lance le petit modèle sur CPU, puis les trois modèles sur GPU :

![Sortie de ex5.sh](captures/ex5_chronos.png)

J'ai ensuite relancé `ex3.sh` pour calculer les métriques :

![Métriques avec les modèles Chronos-2](captures/ex5_evaluate.png)

### Question 1 : Protocole

Chronos-2 lit les fenêtres de test enregistrées à l'exercice 2, comme les autres modèles : même contexte de 336 heures, même horizon de 24 heures, mêmes clients et mêmes jours. Il prédit les mêmes 9 quantiles. Son fichier de prédictions contient l'empreinte des fenêtres, et c'est `evaluate.py` qui calcule les métriques avec le même code pour tous. Il reçoit les contextes en kW et normalise lui-même chaque série, donc il n'utilise aucune information sur le futur. Aucun réglage n'a été fait sur le test.

Le limiter à 336 pas est équitable si on veut comparer les modèles à information égale : tous voient les mêmes deux semaines. Mais cela ne montre pas ce que Chronos-2 peut faire de mieux, puisqu'il accepte jusqu'à 8 192 pas sans réentraînement. Pour choisir un modèle en pratique, il faudrait aussi le tester avec un contexte plus long. Les autres modèles pourraient alors aussi être réentraînés avec un L plus grand. Je teste un contexte de 2 048 heures dans le bonus.

### Question 2 : Résultats

| Modèle | MASE pli 1 | MASE pli 2 | MASE pli 3 | CRPS pli 1 | CRPS pli 2 | CRPS pli 3 | Couverture (plis 1 / 2 / 3) |
|---|---|---|---|---|---|---|---|
| chronos-2 | **0,716** | **0,758** | **0,878** | **0,0507** | **0,0460** | **0,0574** | 77,5 / 78,1 / 74,7 % |
| chronos-2-small | 0,731 | 0,798 | 0,987 | 0,0516 | 0,0490 | 0,0644 | 76,2 / 76,0 / 72,2 % |
| chronos-2-synth | 0,802 | 0,841 | 1,011 | 0,0576 | 0,0519 | 0,0647 | 75,0 / 76,2 / 72,1 % |
| PatchTST | 0,789 | 0,855 | 0,999 | 0,0572 | 0,0509 | 0,0658 | 78,6 / 74,8 / 78,8 % |
| DLinear | 0,816 | 0,892 | 1,055 | 0,0604 | 0,0568 | 0,0727 | 77,6 / 78,4 / 75,7 % |
| Naïve saisonnière m = 24 | 0,919 | 0,992 | 1,265 | 0,0639 | 0,0590 | 0,0891 | 77,8 / 82,1 / 75,3 % |

Les trois modèles Chronos-2 battent toutes les baselines sur les trois plis, sans aucun entraînement sur nos données. `chronos-2` est le meilleur modèle partout, avec une MASE plus basse de 9 à 12 % que PatchTST, le meilleur modèle entraîné. `chronos-2-small` bat aussi PatchTST sur les trois plis, mais l'écart est faible au pli 3 (0,987 contre 0,999). `chronos-2-synth` est au niveau de PatchTST : un peu moins bon en MASE aux plis 1 et 3, un peu meilleur au pli 2. Il bat DLinear partout.

La couverture est moins bonne : elle est sous 80 % pour les trois modèles et les trois plis, et descend à 72,1 % au pli 3. Leurs intervalles sont donc un peu trop étroits.

### Question 3 : Contamination

Oui, Electricity est dans la table 6 de l'article, avec 370 séries et quatre fréquences : 15 minutes, 1 heure, 1 jour et 1 semaine. 370 est exactement le nombre de clients du jeu d'origine de l'UCI. Nos 321 clients viennent de ce même jeu, et la fréquence horaire est celle de ce TP.

Le modèle a donc probablement déjà vu une partie de nos séries pendant son pré-entraînement. La table ne dit pas quelles périodes ont été utilisées, donc on ne sait pas si nos fenêtres de test en font partie. Les résultats de `chronos-2` et de `chronos-2-small`, qui est aussi entraîné sur des données réelles, sont peut-être trop optimistes. Ce n'est donc pas vraiment du zéro-shot sur des données inconnues.

`chronos-2-synth` n'a vu que des données synthétiques, donc il n'a pas ce problème. Il obtient quand même un résultat proche de PatchTST. Le zéro-shot fonctionne donc bien ici, même sans contamination. L'écart entre `chronos-2` et `chronos-2-synth` (0,716 contre 0,802 de MASE au pli 1) a deux explications possibles : les données réelles apprennent des formes plus utiles, ou le modèle a retenu une partie de nos séries. Je ne peux pas savoir laquelle est la bonne avec ces résultats. Il faudrait tester sur des données plus récentes que le pré-entraînement.

### Question 4 : Coût

| Modèle | Matériel | Inférence (s / 1 000 fenêtres) |
|---|---|---|
| chronos-2-small | CPU (4 cœurs) | 3,6 |
| chronos-2-small | GPU L4 | 0,4 à 0,5 |
| chronos-2 | GPU L4 | 1,2 |
| chronos-2-synth | GPU L4 | 1,2 |

| Modèle entraîné (H100) | Temps d'entraînement par pli (s) |
|---|---|
| DLinear | 3,6 à 5,9 |
| PatchTST | 11,5 à 13,2 |
| TCN | 14,4 à 16,3 |
| LSTM | 24,5 à 25,1 |

Le petit modèle est environ 7 fois plus lent sur CPU que sur GPU au pli 1 (32,1 s contre 4,6 s), mais il reste utilisable : moins de 4 ms par fenêtre.

`chronos-2` met environ 10,7 s pour les 8 988 fenêtres d'un pli. C'est à peu près le temps d'entraînement de PatchTST sur un pli, même si les GPU ne sont pas les mêmes. Chronos-2 n'a pas de coût d'entraînement pour nous, mais il faut payer cette inférence à chaque prévision, alors qu'un modèle entraîné paie surtout une fois au départ.

## Exercice 6 : Prévision probabiliste et synthèse

J'ai soumis `ex6.sh`, qui recalcule les métriques, écrit les tableaux dans `tableaux.md` et trace la figure des intervalles :

![Contenu de tableaux.md](captures/ex6_tableaux.png)

`chronos-2-ctx2048` et `chronos-2-xl` sont les deux essais du bonus (contexte de 2 048 heures et `--cross-learning`). Je les commente à la fin du rapport.

### Question 1 : Calibration

| Modèle | Couverture 80 % | Largeur 80 % |
|---|---|---|
| TCN | 78,7 % | 0,248 |
| Naïve saisonnière m = 24 | 78,4 % | 0,233 |
| PatchTST | 77,4 % | 0,201 |
| DLinear | 77,2 % | 0,290 |
| chronos-2 | 76,7 % | 0,170 |
| Naïve saisonnière m = 168 | 76,3 % | 0,304 |
| LSTM | 76,2 % | 0,258 |
| Naïve | 76,0 % | 0,925 |
| chronos-2-small | 74,8 % | 0,174 |
| chronos-2-synth | 74,4 % | 0,193 |

En moyenne, tous les modèles sont sous 80 %, donc tous un peu trop confiants. Le TCN et la naïve saisonnière m = 24 sont les mieux calibrés, à moins de 2 points de 80 %. PatchTST et DLinear sont à environ 3 points. Les moins bien calibrés sont `chronos-2-small` et `chronos-2-synth`, avec 5 points de moins que prévu. Aucun n'est trop prudent en moyenne. Quelques-uns dépassent 80 % sur un pli, mais de peu : le maximum est 82,1 %, pour la naïve m = 24 au pli 2.

À couverture comparable (autour de 77 %), `chronos-2` donne l'intervalle le plus étroit : 0,170, contre 0,201 pour PatchTST et 0,290 pour DLinear. Il est donc plus précis avec presque la même fiabilité. La couverture seule ne suffit pas : la naïve couvre 76,0 % des valeurs, mais avec un intervalle environ 5 fois plus large que celui de `chronos-2`, donc peu utile.

### Question 2 : Croisements

| Modèle | Croisements avant tri |
|---|---|
| DLinear | 9,08 % |
| PatchTST | 4,24 % |
| LSTM | 2,71 % |
| TCN | 0,96 % |
| Les trois Chronos-2 | 0,11 à 0,14 % |
| Baselines | 0 % |

Dans les modèles entraînés, chaque quantile est une sortie séparée de la dernière couche et la pinball est calculée quantile par quantile. Rien n'oblige la sortie 0,3 à être plus petite que la sortie 0,4. Quand deux quantiles voisins sont très proches, une petite erreur suffit à les inverser.

Chronos-2 a été entraîné sur beaucoup plus de séries et pendant beaucoup plus longtemps que nos 2 000 pas. Ses quantiles sont mieux appris, donc presque toujours dans le bon ordre. Les baselines n'ont aucun croisement, car leurs quantiles viennent directement des résidus triés.

Le tri ne peut pas dégrader la perte pinball totale. Prenons deux niveaux a < b et deux prévisions croisées : p pour a et q pour b, avec p > q. Pour une même valeur v, on a rho_b(y - v) - rho_a(y - v) = (b - a) × (y - v). La perte avant tri moins la perte après tri vaut donc :

```
[rho_a(y - p) + rho_b(y - q)] - [rho_a(y - q) + rho_b(y - p)]
= (b - a) × (y - q) - (b - a) × (y - p)
= (b - a) × (p - q) > 0
```

Échanger deux quantiles croisés fait toujours baisser la somme des pertes, et trier revient à faire plusieurs échanges. Un quantile pris seul peut devenir moins bon, mais pas le total, donc pas le CRPS.

### Question 3 : CRPS d'une prévision ponctuelle

Le CRPS est l'intégrale de (F(z) - 1{y ≤ z})² sur z. Pour une prévision ponctuelle ŷ, F(z) vaut 0 avant ŷ et 1 à partir de ŷ. L'indicatrice vaut 0 avant y et 1 à partir de y.

Si ŷ < y, les deux fonctions sont égales partout, sauf entre ŷ et y où F vaut 1 et l'indicatrice 0. La différence au carré vaut 1 sur cet intervalle, donc l'intégrale vaut y - ŷ. Si ŷ > y, c'est pareil entre y et ŷ et on obtient ŷ - y. Dans les deux cas, le CRPS vaut |y - ŷ|.

On le retrouve avec l'approximation par quantiles. Si les 9 quantiles valent ŷ et que y > ŷ, le CRPS est 2 × (moyenne des alpha) × (y - ŷ). La moyenne de 0,1 à 0,9 est 0,5, donc on obtient bien y - ŷ. Le calcul est le même dans l'autre sens.

Le CRPS d'un modèle ponctuel est donc sa MAE. On peut comparer directement un modèle ponctuel et un modèle probabiliste avec le CRPS, dans la même unité. Le modèle probabiliste est avantagé si ses intervalles sont bons, car le modèle ponctuel fait comme s'il était sûr de lui à 100 %.

### Question 4 : Figure des intervalles

![Prévisions du 15 décembre 2014 pour le client MT_297](figs/prevision_2014-12-15_MT_297.png)

Pour DLinear, PatchTST et les deux Chronos-2, la largeur change avec l'heure. L'intervalle est étroit la nuit, quand la consommation est basse et régulière, et plus large le jour, surtout vers 10 h et autour du pic du soir. C'est très net pour `chronos-2` et `chronos-2-synth`, dont l'intervalle est presque invisible la nuit. DLinear a l'intervalle le plus large dans la journée.

Pour la naïve saisonnière, la largeur est la même à toutes les heures. Les quantiles des résidus sont calculés par client en mélangeant toutes les heures, puis la même marge est ajoutée partout. L'intervalle est donc trop large la nuit. Pour corriger ça, il faudrait calculer les quantiles des résidus heure par heure, avec moins de données pour chaque quantile.

Sur cette fenêtre, la naïve saisonnière a le meilleur CRPS (4,7 kWh, contre 4,8 pour `chronos-2`). C'est un lundi, donc normalement un jour difficile pour elle, mais ce client consomme presque autant le dimanche. C'est un seul client et un seul jour, on ne peut pas en tirer un classement.

## Rapport final

### Question 1 : Tableau général

| Modèle | MASE | Gain de MASE / naïve m = 24 | CRPS (WQL) | Couverture 80 % | Largeur 80 % |
|---|---|---|---|---|---|
| chronos-2 | 0,784 ± 0,069 | +25,4 % | 0,0514 ± 0,0047 | 76,7 % | 0,170 |
| chronos-2-small | 0,839 ± 0,108 | +20,7 % | 0,0550 ± 0,0067 | 74,8 % | 0,174 |
| PatchTST | 0,881 ± 0,087 | +16,3 % | 0,0580 ± 0,0061 | 77,4 % | 0,201 |
| chronos-2-synth | 0,885 ± 0,090 | +16,0 % | 0,0581 ± 0,0052 | 74,4 % | 0,193 |
| DLinear | 0,921 ± 0,100 | +12,6 % | 0,0633 ± 0,0068 | 77,2 % | 0,290 |
| TCN | 0,966 ± 0,096 | +8,3 % | 0,0646 ± 0,0063 | 78,7 % | 0,248 |
| LSTM | 1,062 ± 0,089 | -1,1 % | 0,0697 ± 0,0045 | 76,2 % | 0,258 |
| Naïve saisonnière m = 24 | 1,059 ± 0,149 | 0 % | 0,0707 ± 0,0132 | 78,4 % | 0,233 |
| Naïve saisonnière m = 168 | 1,188 ± 0,083 | -14,3 % | 0,0819 ± 0,0061 | 76,3 % | 0,304 |
| Naïve | 3,406 ± 0,280 | -226,7 % | 0,2561 ± 0,0190 | 76,0 % | 0,925 |

Ce sont des moyennes sur les trois plis, avec l'écart-type entre plis.

Protocole : trois plis avec un test de 28 jours chacun (avril, août et décembre 2014), un contexte L = 336 heures et un horizon H = 24 heures, avec une prévision par jour à minuit pour chacun des 321 clients. La normalisation par client est calculée sur l'entraînement du pli, avec RevIN en plus pour les modèles entraînés. Ceux-ci ont tous le même budget : 2 000 pas de 256 fenêtres, le meilleur pas étant choisi sur la validation, avec la graine 0. Chronos-2 reçoit les valeurs en kW et n'est pas entraîné.

Matériel : une instance de H100 pour les modèles entraînés, une L4 pour Chronos-2 et pour l'expérience de fuite, et le CPU pour les baselines.

### Question 2 : Coût et précision

| Modèle | Paramètres | Entraînement (s, somme des plis) | Inférence (s / 1 000 fenêtres) | Gain de CRPS / naïve m = 24 |
|---|---|---|---|---|
| chronos-2 | 119 477 664 | 0 | 1,1885 (L4) | 27,3 % |
| chronos-2-small | 27 934 624 | 0 | 0,4728 (L4) / 3,5675 (CPU) | 22,2 % |
| PatchTST | 1 538 650 | 36 | 0,0030 (H100) | 18,0 % |
| chronos-2-synth | 118 985 888 | 0 | 1,1885 (L4) | 17,8 % |
| DLinear | 145 586 | 13 | 0,0003 (H100) | 10,5 % |
| TCN | 175 002 | 45 | 0,0070 (H100) | 8,6 % |
| LSTM | 385 370 | 75 | 0,0062 (H100) | 1,4 % |
| Naïve saisonnière m = 24 | 0 | 0 | 0,0035 (CPU) | 0 % |
| Naïve saisonnière m = 168 | 0 | 0 | 0,0034 (CPU) | -15,8 % |

Pour le graphique, j'ai écrit un petit script, `plot_cost.py`, lancé avec `ex6b.sh`. Le coût total est le temps d'entraînement plus le temps d'inférence sur les trois plis. J'ai enlevé la naïve, dont le CRPS (0,2561) écrasait l'axe.

![Sortie de ex6b.sh](captures/ex6b_cout.png)

![Coût total contre CRPS](figs/cout_crps.png)

Plus un modèle est en bas à gauche du graphique, mieux c'est. La naïve m = 24 ne coûte presque rien. DLinear gagne 10,5 % de CRPS pour 13 secondes. Pour un coût total équivalent (12,7 s), `chronos-2-small` gagne 22,2 %. PatchTST et `chronos-2` coûtent environ 35 secondes, pour 18,0 % et 27,3 % de gain. Le LSTM et le TCN ne sont pas intéressants ici : DLinear coûte moins cher et fait mieux.

Ce graphique dépend du nombre de prévisions. Une fois entraîné, PatchTST est environ 400 fois plus rapide que `chronos-2` à l'inférence, donc l'avantage de coût passe aux modèles entraînés si on prévoit beaucoup de fenêtres. Les temps ne sont pas mesurés sur le même GPU, donc ce sont des ordres de grandeur.

Les écarts entre modèles voisins ne sont pas plus grands que les écarts entre plis : `chronos-2` et PatchTST sont séparés de 0,0066 de CRPS, alors que l'écart-type entre plis est d'environ 0,005 à 0,006. Mais les plis difficiles sont difficiles pour presque tous les modèles, donc il faut comparer pli par pli. Dans ce cas, l'ordre `chronos-2`, puis PatchTST, puis DLinear est le même sur les trois plis. Par contre, PatchTST et `chronos-2-synth` ne sont pas vraiment séparés (0,0580 et 0,0581).

### Question 3 : Recommandation

Je recommande PatchTST, réentraîné régulièrement sur les données du fournisseur, avec la naïve saisonnière comme référence et comme solution de secours.

`chronos-2` est plus précis dans mes tests, mais il a probablement vu une partie de ces séries. La version sans données réelles fait seulement jeu égal avec PatchTST. Je ne suis donc pas sûr qu'il garde son avantage sur les données d'un autre fournisseur. Je le testerais en parallèle pendant quelques semaines sur les nouvelles données, et je changerais de modèle si le gain se confirme.

Ce n'est pas le coût qui m'a fait choisir. Pour 300 000 clients par soir, avec les temps mesurés, l'inférence prendrait environ 1 seconde avec PatchTST et 6 minutes avec `chronos-2`. Les deux sont faisables.

Pour le réentraînement, je garderais le protocole du TP : tous les mois, entraîner sur tout le passé sauf les 28 derniers jours, qui servent de validation. Avant de remplacer l'ancien modèle, je comparerais les deux et la naïve sur les mêmes fenêtres récentes. Comme les intervalles sont un peu trop étroits (77,4 % au lieu de 80 %), je les élargirais avec les erreurs des dernières semaines. Pour l'achat d'énergie, c'est la consommation totale qui compte : l'intervalle du total n'est pas la somme des intervalles des clients, donc il faudrait aussi prévoir directement la série totale.

En production, je suivrais chaque jour la MASE et le CRPS comparés à la naïve, la couverture à 80 %, et la qualité des données (zéros, valeurs manquantes, nuits de changement d'heure). Je surveillerais aussi la dérive des entrées, par exemple le niveau moyen de consommation. Si l'erreur augmente ou si la couverture baisse durablement, il faut réentraîner sans attendre la fin du mois.

Si les données de ces clients étaient dans le corpus de pré-entraînement, je ne ferais plus confiance aux scores sur les périodes passées. J'évaluerais le modèle seulement sur des jours postérieurs à son pré-entraînement. Si la licence interdisait l'usage commercial, le fournisseur ne pourrait pas l'utiliser, même s'il est meilleur : il faudrait garder PatchTST ou prendre un modèle avec une licence ouverte, comme Chronos-2 qui est sous Apache 2.0.

### Question 4 : Limites

Je suis assez sûr des résultats qui se répètent sur les trois plis avec un écart net. La naïve simple est très mauvaise à 24 heures. PatchTST et DLinear battent la naïve m = 24. PatchTST bat DLinear, et `chronos-2` a les meilleurs scores sur ces fenêtres.

Je suis moins sûr du reste. Le mauvais résultat du LSTM, et en partie celui du TCN, vient peut-être du budget de 2 000 pas, car leur validation baissait encore à la fin. Je n'ai réglé aucun hyperparamètre, donc un autre réglage pourrait changer l'ordre. Avec une seule graine, je ne peux pas interpréter les petits écarts, comme ceux entre PatchTST et `chronos-2-synth`, ou l'effet des fuites à l'exercice 4.

`chronos-2` est devant sur ces données, mais à cause de la contamination je ne sais pas si ce serait pareil sur des séries jamais vues. Et je n'ai testé que trois périodes de 28 jours en 2014, sur un seul jeu de données. Il manque par exemple le froid de janvier et février.

### Question 5 : Bonus

J'ai testé `chronos-2` avec un contexte de 2 048 heures (environ 85 jours), puis avec `--cross-learning`, où le modèle peut comparer les 321 clients d'une même origine :

![Sortie de bonus.sh](captures/bonus_chronos.png)

| Modèle | MASE | CRPS | Couverture 80 % | Largeur 80 % | Inférence (s / 1 000 fenêtres) |
|---|---|---|---|---|---|
| chronos-2 (L = 336) | 0,784 | 0,0514 | 76,7 % | 0,170 | 1,1885 |
| chronos-2, L = 2 048 | 0,759 | 0,0494 | 76,2 % | 0,160 | 6,2579 |
| chronos-2, cross-learning | 0,823 | 0,0529 | 79,3 % | 0,191 | 1,2282 |

Le contexte long améliore un peu la précision : 3 % de moins en MASE et 4 % de moins en CRPS. Mais l'inférence est environ 5 fois plus lente. Par contre, on ne peut plus vraiment le comparer aux autres modèles, qui ne voient que 336 heures.

Le cross-learning dégrade la précision (0,823 contre 0,784 de MASE), pour le même coût. Mélanger les clients n'apporte donc rien ici. C'est peut-être parce qu'ils sont trop différents les uns des autres. La couverture est quand même meilleure (79,3 %), avec des intervalles plus larges.
