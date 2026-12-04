# TP7 : Représentations contrastives

## Exercice 0 : Mise en place

J'ai créé le dossier `TP7` avec `logs/` et `checkpoints/`, puis les fichiers `.gitignore`, `tp7_env.sh`, `check_env.py` et `ex0.sh`. J'ai soumis `ex0.sh` et affiché le journal une fois le job terminé :

![Sortie de ex0.sh](captures/ex0_check_env.png)

### Question 1 : Versions et GPU utilisé

J'ai torch 2.11.0+cu128 (CUDA 12.8), torchvision 0.26.0+cu128 et tensorboard 2.20.0, avec Python 3.10.21.

Le GPU est une NVIDIA H100 NVL, et le bf16 est supporté. Il affiche 100 Go de mémoire, donc j'ai eu une H100 entière et pas une instance MIG.

Les données CIFAR-10 et CUB ont bien été copiées dans `/tmp`, les checkpoints de l'enseignant sont accessibles et les poids ImageNet du ResNet-18 sont téléchargés.

## Exercice 1 : Pré-entraîner SimCLR sans étiquettes

### Étape 1 : Le module commun

Pour les augmentations, j'ai repris les probabilités du cours : la distorsion de couleur est appliquée avec une probabilité de 0,8 et le passage en niveaux de gris avec une probabilité de 0,2.

```python
def simclr_transform(aug: str = "full", size: int = 32):
    """Augmentations SimCLR pour CIFAR-10. aug : full, no-color ou no-crop."""
    ops = []
    if aug != "no-crop":
        ops.append(v2.RandomResizedCrop(size, scale=(0.2, 1.0)))
    ops.append(v2.RandomHorizontalFlip())
    if aug != "no-color":
        ops.append(v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8))
        ops.append(v2.RandomGrayscale(p=0.2))
    return v2.Compose(ops + _finish(CIFAR10_MEAN, CIFAR10_STD))
```

`DeuxVues` doit appeler deux fois la même transformation sur l'image. Comme elle est aléatoire, on obtient deux vues différentes :

```python
class DeuxVues:
    """Transforme une image en un couple de vues augmentées indépendamment."""

    def __init__(self, t):
        self.t = t

    def __call__(self, x):
        return self.t(x), self.t(x)
```

Pour le ResNet-18, j'ai mis une première convolution 3 × 3 de pas 1, et j'ai remplacé le max-pooling par `nn.Identity()`, ce qui revient à le supprimer :

```python
def resnet18_cifar() -> nn.Module:
    """ResNet-18 adapté aux images 32×32 ; sortie h de dimension 512."""
    m = torchvision.models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Identity()
    return m
```

Le modèle SimCLR renvoie la représentation `h` de l'encodeur, et `z`, qui est `h` passé dans la tête de projection :

```python
class SimCLRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = resnet18_cifar()
        self.head = ProjectionHead()

    def forward(self, x):
        h = self.encoder(x)
        return h, self.head(h)
```

L'entraînement mesure aussi une précision k-NN, donc j'ai complété dès maintenant `extract` et `knn_indices`. Dans `extract`, il faut passer l'encodeur en mode évaluation pour que la BatchNorm utilise ses statistiques enregistrées :

```python
@torch.no_grad()
def extract(encoder, loader, device, head=None):
    """Embeddings h (et z si head) d'un jeu de données, encodeur gelé."""
    encoder.eval()
    if head is not None:
        head.eval()
    H, Z, Y = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = encoder(x)
            z = head(h) if head is not None else None
        H.append(h.float().cpu())
        if z is not None:
            Z.append(z.float().cpu())
        Y.append(y)
    return torch.cat(H), (torch.cat(Z) if Z else None), torch.cat(Y)
```

Dans `knn_indices`, les vecteurs sont normalisés, donc un produit matriciel donne directement les similarités cosinus. Pour exclure la requête elle-même, je mets sa similarité à moins l'infini :

```python
def knn_indices(queries, base, k: int, exclude_self: bool = False, chunk: int = 1024):
    """Indices des k plus proches voisins cosinus de chaque requête dans base."""
    q = F.normalize(queries, dim=1)
    b = F.normalize(base, dim=1)
    out = []
    for i in range(0, len(q), chunk):
        sim = q[i:i + chunk] @ b.T
        if exclude_self:  # requêtes = base : on exclut la requête elle-même
            rows = torch.arange(sim.size(0), device=sim.device)
            sim[rows, rows + i] = float("-inf")
        out.append(sim.topk(k, dim=1).indices)
    return torch.cat(out)
```

### Étape 2 : La perte NT-Xent

```python
def nt_xent(z1, z2, tau: float = 0.2):
    """InfoNCE / NT-Xent. z1, z2 : (N, D), projections des deux vues d'un même batch."""
    n = z1.size(0)
    z = F.normalize(torch.cat([z1, z2]), dim=1)                  # (2N, D)
    logits = z @ z.T / tau                                     # (2N, 2N) : s_ik / τ
    eye = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(eye, float("-inf"))            # exclure k = i
    targets = torch.cat([torch.arange(n, 2 * n),               # la vue i a pour positif i + N
                         torch.arange(0, n)]).to(z.device)       # et réciproquement
    return F.cross_entropy(logits, targets)
```

`z @ z.T` contient les similarités entre toutes les vues. La diagonale est mise à moins l'infini pour que sa probabilité soit nulle dans le softmax. Pour la vue i, le positif est à la position i + N, donc les cibles de la première moitié vont de `n` à `2 * n`.

J'ai ensuite lancé le test de la perte :

![Test de nt_xent](captures/test_nt_xent.png)

### Étape 3 : Le script d'entraînement

Dans `train_simclr.py`, j'ai complété le type bf16, l'appel à `backward` et la remise à zéro des gradients. La perte est divisée par `args.accum` pour que l'accumulation donne la moyenne des gradients des micro-batchs, et pas leur somme.

```python
for epoch in range(1, args.epochs + 1):
    model.train()
    t0, run_loss, n_micro = time.time(), 0.0, 0
    for i, ((x1, x2), _) in enumerate(loader):            # les étiquettes sont ignorées
        x = torch.cat([x1, x2]).to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, z = model(x)
        z1, z2 = z.float().chunk(2)                          # perte calculée en fp32, hors autocast
        loss = nt_xent(z1, z2, args.tau)
        if loss_init is None:
            loss_init = loss.item()
            print(f"perte initiale {loss_init:.3f}  (log(2N-1) = {math.log(2 * args.batch_size - 1):.3f})")
        (loss / args.accum).backward()
        run_loss += loss.item()
        n_micro += 1
        if (i + 1) % args.accum == 0:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
```

### Étape 4 : Le lancement

J'ai soumis `ex1.sh`. L'entraînement de 30 époques a duré 9,1 minutes :

![Entraînement SimCLR sur 30 époques](captures/ex1_simclr.png)

### Question 1 : Les trois valeurs du test et la perte initiale

Avec deux vues identiques, la perte vaut 1,569. Le positif a la similarité maximale (1), donc c'est la valeur la plus basse des trois. Elle n'est pas nulle, car les 510 négatifs comptent aussi dans le dénominateur : avec tau = 0,2, le positif pèse e^5 ≈ 148, alors que les négatifs ont une similarité proche de 0 et pèsent environ 1 chacun, soit plus de 500 au total.

Avec des vues indépendantes, la perte vaut 6,356. Le positif ne ressemble pas plus à l'ancre que les négatifs, donc on est au niveau du hasard, proche de log(2N-1) = 6,236. C'est un peu au-dessus, car certains négatifs ressemblent par hasard à l'ancre et l'exponentielle leur donne plus de poids.

Quand tous les vecteurs sont égaux, toutes les similarités valent 1. Le softmax est uniforme sur les 2N - 1 = 511 candidats, et la perte vaut log(511) = 6,236. Ça correspond au cas où le réseau s'effondre et donne la même sortie pour toutes les images.

Pour mon entraînement, N = 512, donc log(2N-1) = log(1023) = 6,930. La perte à la première itération est de 6,900, soit presque la même valeur : le réseau n'est pas entraîné et ne sait pas retrouver le positif. Elle est légèrement plus basse, car deux vues de la même image se ressemblent déjà un peu, même avec des poids aléatoires.

### Question 2 : Matrice des logits et mémoire

Avec N = 512, il y a 2N = 1024 vues, donc la matrice des logits est de taille 1024 × 1024. Chaque ancre a 2N - 2 = 1022 négatifs, puisqu'on enlève l'ancre elle-même et son positif.

En fp32, la matrice prend 1024 × 1024 × 4 octets, soit environ 4,2 Mo. Le pic mesuré est de 2,64 Go, donc environ 600 fois plus. Ce n'est donc pas elle qui coûte cher.

La mémoire est surtout prise par les activations du ResNet-18, qu'il faut garder pour les 1024 vues jusqu'à la passe arrière. Comme on a enlevé le pas de 2 et le max-pooling, les premières couches travaillent sur des cartes de 64 × 32 × 32. Une seule de ces cartes en bf16 prend déjà 1024 × 64 × 32 × 32 × 2 octets, soit environ 134 Mo. Les poids du réseau (environ 11 millions de paramètres, soit 45 Mo) comptent peu à côté.

### Question 3 : Courbes de la perte et du k-NN

![Précision k-NN et perte dans TensorBoard](captures/tb_simclr.png)

Le step correspond au numéro de l'époque. La perte baisse très vite au début, de 5,47 à 3,96 en 5 époques, puis plus lentement jusqu'à 3,08. La précision k-NN passe de 62,3 % à l'époque 5 à 77,9 % à l'époque 30.

À la fin, la perte ne bouge presque plus : 3,0821 à l'époque 29 et 3,0820 à l'époque 30. Le k-NN progresse encore, mais moins vite : +2,7 points entre les époques 20 et 25, puis +1,1 point entre 25 et 30. C'est en partie parce que le taux d'apprentissage est presque à zéro à la fin du cosinus. Je pense donc que le modèle n'a pas atteint son maximum et qu'un entraînement plus long donnerait un meilleur encodeur.

### Question 4 : Proportion de faux négatifs

Les classes de CIFAR-10 sont équilibrées, donc chaque autre image du batch a environ 1 chance sur 10 d'être de la même classe que l'ancre. Environ 10 % des négatifs sont donc des faux négatifs, soit à peu près 102 sur 1022. Cette proportion ne dépend pas de N.

C'est gênant, car la perte éloigne des images qui devraient être proches, par exemple deux photos de chats. Mais 90 % des négatifs sont corrects, et l'entraînement marche quand même : sans aucune étiquette, le k-NN atteint 77,9 %. Le problème est plus fort avec une petite température, car les négatifs les plus ressemblants, qui sont souvent des faux négatifs, sont alors les plus repoussés.

### Question 5 : Si on oublie de masquer la diagonale

La diagonale contient la similarité d'un vecteur normalisé avec lui-même, donc s_ii = 1, la valeur maximale. Chaque ancre aurait un négatif de plus, toujours aussi ressemblant que le meilleur positif possible.

Comme s_ii vaut toujours 1, son gradient est nul : le réseau ne peut rien faire pour le diminuer. Avec tau = 0,2, il ajoute un terme constant e^5 ≈ 148 au dénominateur. La perte ne pourrait plus descendre sous log(2) ≈ 0,693, même avec un positif parfait et des négatifs très loin. Les vrais négatifs auraient aussi moins de poids dans le softmax, donc ils seraient moins repoussés. Le code tournerait sans erreur, mais le réseau apprendrait moins bien.

## Exercice 2 : Évaluer les représentations

### Étape 1 : Le script d'évaluation

Dans `evaluate.py`, il faut d'abord geler l'encodeur. Je désactive les gradients sur tous ses poids, car on veut mesurer ce qu'il a appris sans le modifier :

```python
seed_everything(args.seed)
device = get_device()
encoder, head = load_cifar_encoder(args.kind, args.ckpt)
encoder = encoder.to(device).to(memory_format=torch.channels_last)
encoder.requires_grad_(False)                       # encodeur gelé
if head is not None:
    head = head.to(device).requires_grad_(False)
```

La sonde linéaire est une seule couche, qui prend la dimension des embeddings en entrée (512 pour `h`, 128 pour `z`) et donne un score pour chacune des 10 classes :

```python
def linear_probe(f_tr, y_tr, f_te, y_te, epochs):
    """Régression logistique sur les embeddings mis en cache (standardisés)."""
    mu, sd = f_tr.mean(0), f_tr.std(0) + 1e-6
    f_tr, f_te = ((f_tr - mu) / sd).to(device), ((f_te - mu) / sd).to(device)
    y_tr, y_te = y_tr.to(device), y_te.to(device)
    clf = nn.Linear(f_tr.size(1), 10).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    for _ in range(epochs):
        perm = torch.randperm(len(f_tr), generator=g).to(device)
        for i in range(0, len(f_tr), 1024):
            idx = perm[i:i + 1024]
            loss = F.cross_entropy(clf(f_tr[idx]), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        return (clf(f_te).argmax(1) == y_te).float().mean().item()
```

### Étape 2 : La référence supervisée

Le script `train_sup.py` est fourni complet, je l'ai utilisé sans modification.

### Étape 3 : Les mesures

J'ai d'abord évalué mon propre SimCLR avec `ex2b.sh`, sur `h` et sur `z` :

![Évaluation de mon SimCLR](captures/ex2b_eval.png)

Le k-NN sur `h` est de 77,88 %, presque comme à la fin de l'entraînement (77,85 %).

J'ai ensuite lancé `ex2a.sh`, qui entraîne les deux références supervisées puis évalue les autres encodeurs :

![Évaluation des autres encodeurs](captures/ex2a_eval.png)

Les deux fichiers CSV regroupent tous les résultats :

![Contenu de results_sup.csv et results_eval.csv](captures/ex2_csv.png)

### Question 1 : Tableau des encodeurs

Les mesures sont faites sur `h`, avec 100 % des étiquettes.

| Encodeur | k-NN | Sonde linéaire |
|---|---|---|
| Aléatoire | 38,99 % | 42,65 % |
| Mon SimCLR (30 époques) | 77,88 % | 80,54 % |
| Enseignant, époque 10 | 66,90 % | 73,15 % |
| Enseignant, époque 25 | 70,36 % | 75,89 % |
| Enseignant, époque 50 | 72,62 % | 76,99 % |
| Enseignant, époque 100 | 71,40 % | 77,49 % |
| Enseignant, époque 200 | 75,03 % | 79,60 % |
| Enseignant, époque 500 | 87,56 % | 88,89 % |
| Supervisé (30 époques) | 92,90 % | 92,94 % |

La tête du modèle supervisé obtient 92,81 % sur le test. C'est presque la même valeur que la sonde et le k-NN, car son encodeur a été entraîné directement pour séparer ces 10 classes.

Sans étiquettes, mon SimCLR double presque la précision de l'encodeur aléatoire. Il reste à environ 12 points du supervisé avec la sonde, et l'enseignant à 500 époques à environ 4 points.

### Question 2 : Précision en fonction du nombre d'époques

J'ai tracé la courbe à partir de `results_eval.csv` avec un petit script, `plot_ex2.py` :

![Précision en fonction de l'époque](captures/courbe_epoques.png)

La précision de l'enseignant monte lentement pendant une grande partie de l'entraînement. Entre les époques 25 et 200, la sonde ne gagne que 3,7 points, et le k-NN baisse même un peu entre 50 et 100. Entre 200 et 500, la sonde gagne 9,3 points et le k-NN 12,5 points.

C'est lié au taux d'apprentissage. Avec le cosinus sur 500 époques, il est encore à environ 90 % de son maximum à l'époque 100, et aux deux tiers à l'époque 200. Les poids bougent donc encore beaucoup à chaque pas. C'est seulement quand il descend vers zéro que le modèle se stabilise et que la précision monte vraiment.

Mon run de 30 époques fait mieux que le checkpoint de l'époque 25 : +7,5 points en k-NN et +4,7 points avec la sonde. Il dépasse même légèrement celui de l'époque 200. Ça ne vient pas des 5 époques de plus, car même le checkpoint de l'époque 50 est moins bon que le mien. Mon run est allé au bout de son cosinus, alors que le checkpoint 25 est pris au début d'un long entraînement, avec un taux d'apprentissage presque maximal.

Pour le budget, je peux comparer les deux entraînements complets : avec 500 époques au lieu de 30, donc environ 17 fois plus, la sonde passe de 80,5 % à 88,9 %. 30 époques donnent déjà un encodeur correct, mais il en faut des centaines pour se rapprocher du supervisé. Par contre, la courbe ne dit pas ce que donnerait un entraînement prévu pour 50 ou 100 époques.

### Question 3 : Sonde linéaire sur h et sur z

| Encodeur | Étiquettes | Sonde sur h | Sonde sur z |
|---|---|---|---|
| Mon SimCLR | 100 % | 80,54 % | 75,94 % |
| Mon SimCLR | 10 % | 77,31 % | 74,52 % |
| Mon SimCLR | 1 % | 67,33 % | 66,19 % |
| Enseignant, époque 500 | 10 % | 87,32 % | 86,40 % |
| Enseignant, époque 500 | 1 % | 80,71 % | 79,61 % |

Le constat de l'article se vérifie : la sonde est meilleure sur `h` dans les cinq cas. L'écart est de 4,6 points pour mon SimCLR avec toutes les étiquettes, et d'environ 1 point pour l'enseignant.

La perte est calculée sur `z`, donc c'est `z` qui doit être le même pour deux vues de la même image. La tête de projection apprend à jeter ce qui change entre les vues, comme la couleur ou le cadrage. Or la couleur peut aider à reconnaître une classe. `h` est avant la tête et garde encore une partie de cette information.

Pour le k-NN, c'est moins net. `h` est meilleur avec toutes les étiquettes (77,88 % contre 76,54 %), mais `z` est très légèrement devant avec 10 % et 1 % des étiquettes. Le k-NN utilise la similarité cosinus, et c'est justement celle que la perte optimise sur `z`.

### Question 4 : Budget égal entre SimCLR et le supervisé

On peut définir un budget égal de trois façons : le même nombre d'époques, le même nombre d'images passées dans le réseau, ou le même temps GPU.

| | SimCLR | Supervisé |
|---|---|---|
| Époques | 30 | 30 |
| Images traitées par le réseau | environ 3 millions | 1,5 million |
| Durée totale | 9,1 min (H100) | 3,7 min (L4) |

En époques, les deux entraînements sont à égalité. En images, SimCLR en traite deux fois plus, car chaque image donne deux vues : 97 pas × 1024 vues × 30 époques, contre 50 000 × 30 pour le supervisé. À ce budget, il aurait fallu arrêter SimCLR à 15 époques.

En temps, SimCLR a pris environ 2,5 fois plus. Les deux durées ne viennent pas du même GPU, donc la comparaison n'est pas exacte. Avec 3,7 minutes, mon SimCLR n'aurait fait qu'environ 12 époques.

Donc avec 30 époques chacun, SimCLR a en fait eu plus de calcul, et le supervisé reste quand même devant (92,94 % contre 80,54 % avec la sonde). Par contre, SimCLR n'a utilisé aucune étiquette pour entraîner l'encodeur, et aucune des trois définitions n'en tient compte.

### Question 5 : Avec 10 % et 1 % des étiquettes

| Méthode | 100 % | 10 % | 1 % |
|---|---|---|---|
| SimCLR enseignant (500 époques) + sonde | 88,89 % | 87,32 % | 80,71 % |
| Mon SimCLR (30 époques) + sonde | 80,54 % | 77,31 % | 67,33 % |
| Supervisé (tête du modèle) | 92,81 % | 64,67 % | non mesuré |

Avec 10 % des étiquettes, la sonde sur le SimCLR de l'enseignant atteint 87,32 %, contre 64,67 % pour le supervisé, soit près de 23 points de plus. Même avec 1 % des étiquettes, donc 500 images annotées, elle est à 80,71 % et bat le supervisé qui en a 5 000. Mon SimCLR de 30 époques passe aussi devant dans les deux cas.

Le supervisé doit apprendre tout le ResNet-18 avec seulement 5 000 images, alors que SimCLR a déjà appris l'encodeur sur les 50 000 images sans étiquettes. Il ne reste que la couche linéaire à apprendre.

Avec toutes les étiquettes, le supervisé redevient meilleur. Le pré-entraînement auto-supervisé est donc le plus utile quand on a beaucoup d'images mais peu d'annotations.

### Question 6 : L'encodeur aléatoire

L'encodeur aléatoire donne 38,99 % en k-NN et 42,65 % avec la sonde. Ses poids n'ont rien appris, mais sa sortie dépend quand même de l'image. Les convolutions aléatoires se comportent comme des filtres quelconques, qui gardent une partie des couleurs et des textures. Deux images qui se ressemblent ont donc des représentations proches.

Sur CIFAR-10, ces indices simples aident déjà : un fond bleu correspond souvent à un avion ou à un bateau, un fond vert à un cerf ou à une grenouille. De plus, le k-NN et la sonde utilisent les vraies étiquettes d'entraînement. On aurait 10 % seulement si la sortie du réseau n'avait aucun lien avec l'image.

## Exercice 3 : Température et augmentations

J'ai lancé `ex3.sh` pour les six runs de 10 époques, puis `ex3bis.sh` pour les deux runs avec un batch de 64. Tous les résultats sont ajoutés à `results_simclr.csv` :

![Contenu de results_simclr.csv](captures/ex3_csv.png)

### Question 1 : Tableau des six runs

| Run | Ce qui change | k-NN | Alignement | Uniformité | Perte finale |
|---|---|---|---|---|---|
| abl-ref | référence (tau = 0,2) | 70,37 % | 0,3588 | -3,7010 | 2,6950 |
| abl-tau005 | tau = 0,05 | 66,92 % | 0,3804 | -3,4578 | 0,6952 |
| abl-tau05 | tau = 0,5 | 66,92 % | 0,2777 | -3,2851 | 4,6806 |
| abl-tau1 | tau = 1 | 61,86 % | 0,2431 | -2,8000 | 5,4332 |
| abl-nocolor | sans distorsion de couleur | 45,97 % | 0,1585 | -3,8421 | 2,0172 |
| abl-nocrop | sans recadrage | 42,93 % | 0,0204 | -3,9248 | 1,6043 |

La référence a le meilleur k-NN. `abl-tau005` et `abl-tau05` ont exactement le même k-NN, mais c'est un hasard : les autres colonnes sont différentes.

### Question 2 : Effet de la température

C'est tau = 0,2 qui marche le mieux. On perd 3,5 points avec 0,05 et avec 0,5, et 8,5 points avec 1.

Le poids d'un négatif dans le gradient est proportionnel à exp(s / tau). Avec tau = 0,05, presque tout le poids va aux négatifs les plus proches de l'ancre. Ce sont les plus difficiles, mais c'est aussi là qu'on trouve les faux négatifs : une autre photo de chat est souvent plus proche d'un chat qu'un camion. Le réseau passe donc une partie du temps à séparer des images de la même classe.

Avec tau = 1, tous les négatifs ont presque le même poids, même ceux qui sont déjà loin. Le réseau ne travaille pas assez sur les cas difficiles. On le voit dans le tableau : de 0,2 à 1, l'alignement s'améliore (0,3588 à 0,2431), mais l'uniformité se dégrade (-3,70 à -2,80). Les vecteurs sont moins bien répartis et les classes se séparent moins bien.

On ne peut pas comparer les pertes finales, car tau change l'échelle des logits. Si je prends un positif à 1 et tous les négatifs à 0, la perte vaut log(1 + 510 / e^(1/tau)). Ça fait environ 5,24 avec tau = 1, et presque 0 avec tau = 0,05. Pour les mêmes vecteurs, la perte n'est donc pas du tout la même. D'ailleurs `abl-tau005` finit à 0,70 et `abl-tau05` à 4,68, avec le même k-NN.

### Question 3 : Effet des augmentations

Sans distorsion de couleur, le k-NN tombe à 45,97 %, soit 24 points de moins que la référence. Sans recadrage, c'est encore pire : 42,93 %, donc 27 points de moins. L'encodeur aléatoire de l'exercice 2 était déjà à 38,99 %, donc ces deux réseaux n'ont presque rien appris d'utile. Les augmentations comptent beaucoup plus ici que la température.

Sans distorsion de couleur, le raccourci est l'histogramme des couleurs. Deux recadrages d'une même image gardent à peu près les mêmes couleurs, alors que les autres images du batch en ont d'autres. Le réseau peut retrouver le positif juste avec ça, sans regarder la forme de l'objet.

Sans recadrage, les deux vues montrent la même image entière, au même endroit, à un retournement près. Il suffit de comparer la disposition générale de l'image. Avec le recadrage, le réseau doit au contraire reconnaître deux morceaux différents du même objet.

Ces deux runs ont pourtant les pertes les plus basses à tau = 0,2, et aussi le meilleur alignement et la meilleure uniformité du tableau. La tâche est devenue trop facile. En plus, le script mesure l'alignement avec les augmentations du run, donc deux vues sans recadrage sont forcément plus proches. Ces deux mesures ne suffisent donc pas pour juger un encodeur quand on change les augmentations.

### Question 4 : Est-ce valable pour 500 époques ?

Pas forcément. Pour les augmentations, je pense que oui : l'écart est de plus de 20 points, et un entraînement plus long ne supprime pas le raccourci. Pour la température, je suis moins sûr. L'écart entre 0,05, 0,2 et 0,5 n'est que de 3,5 points, avec une seule graine, et la meilleure valeur pourrait changer avec un entraînement long.

Pour le vérifier, il faudrait relancer les six configurations pendant 500 époques, chacune avec un cosinus complet sur 500 époques, et si possible avec plusieurs graines. Mes six runs ont pris 17,1 minutes au total pour 10 époques. Pour 500 époques, il faudrait 50 fois plus, soit environ 14 heures de GPU pour une graine et 43 heures pour trois graines.

### Question 5 : Accumulation de gradients et grand batch

| Run | Batch | Négatifs par ancre | Pas par époque | k-NN | Pic mémoire |
|---|---|---|---|---|---|
| abl-b64 | 64 | 126 | 781 | 70,17 % | 0,83 Go |
| abl-b64-acc4 | 64 × 4 | 126 | 195 | 69,67 % | 0,87 Go |
| abl-ref | 256 | 510 | 195 | 70,37 % | 1,42 Go |

En théorie, non, l'accumulation ne remplace pas un vrai grand batch. Avec une entropie croisée classique, la perte de chaque image ne dépend que de cette image, donc additionner les gradients de 4 micro-batchs revient presque au même qu'un batch de 256. Avec InfoNCE, la perte d'une ancre dépend des autres images du batch. Chaque micro-batch calcule sa propre matrice de 128 × 128, et une ancre ne voit jamais les images des trois autres. Elle garde 126 négatifs au lieu de 510. On le voit aussi à la perte initiale de `abl-b64-acc4`, 4,840, qui est proche de log(127) = 4,844 et pas de log(511) = 6,236.

Dans mes résultats, la différence est très petite : 0,7 point entre `abl-b64-acc4` et `abl-ref`. La référence est bien devant, mais avec une seule graine je ne peux pas dire si c'est un vrai effet ou du bruit. L'accumulation fait surtout gagner de la mémoire.

### Question 6 : Durée d'une époque

La colonne `epoch_s` ne donne que la durée de la dernière époque, et elle varie beaucoup : `abl-tau05` est à 23,2 s et `abl-tau1` à 15,3 s, alors qu'ils font exactement le même calcul. J'ai donc regardé toutes les époques dans TensorBoard :

![Durée des époques dans TensorBoard](captures/tb_epoch_s.png)

Même dans un seul run, les durées changent d'une époque à l'autre. Si je compare les époques les plus rapides, j'ai environ 14,4 s pour la référence, 12,1 s sans recadrage et 7,2 s sans distorsion de couleur.

Le réseau, la taille des images et le nombre de pas sont les mêmes dans les trois cas, donc le GPU a le même travail. La seule différence est la préparation des images par les workers, sur le CPU. `ColorJitter` modifie tous les pixels plusieurs fois (luminosité, contraste, saturation, teinte), et il faut le faire pour les deux vues. C'est donc l'augmentation la plus chère, et le recadrage avec redimensionnement coûte un peu moins.

Comme enlever du travail au CPU divise la durée par deux, c'est le CPU qui limite l'entraînement et le GPU attend les batchs. Les 3 workers ne suivent pas. Comme à la séance 6, il faudrait agir sur le chargement des données, avec plus de workers ou en faisant les augmentations sur le GPU. Accélérer le réseau ne changerait presque rien.

## Exercice 4 : Recherche d'images sur CUB-200

### Étape 1 : Les pertes

Pour la triplet loss, `same` dit quelles images ont la même classe. Pour le positif le plus loin, je masque les autres classes et l'ancre elle-même avec moins l'infini avant de prendre le maximum. Pour le négatif le plus proche, je masque la même classe avec plus l'infini avant de prendre le minimum :

```python
def batch_hard_triplet(emb, labels, margin: float = 0.2):
    """Triplet batch-hard (Hermans et al., 2017), distances sans carré.
    Renvoie la perte et la proportion d'ancres actives (coût non nul)."""
    z = F.normalize(emb, dim=1)
    d = (2 - 2 * z @ z.T).clamp_min(1e-12).sqrt()               # (N, N), d² = 2 − 2s
    same = labels[:, None] == labels[None, :]                  # même classe ?
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    d_ap = d.masked_fill(~same | eye, float("-inf")).amax(dim=1)   # positif le plus loin
    d_an = d.masked_fill(same, float("inf")).amin(dim=1)           # négatif le plus proche
    losses = F.relu(d_ap - d_an + margin)
    return losses.mean(), (losses > 0).float().mean()
```

Pour ArcFace, les embeddings et les prototypes sont normalisés, donc leur produit donne les cosinus. Le `clamp` évite les valeurs -1 et 1, où la dérivée de l'arccosinus est infinie. La marge `m` est ajoutée seulement à l'angle de la bonne classe :

```python
class ArcFaceHead(nn.Module):
    """ArcFace (Deng et al., 2019) : un prototype par classe, marge additive m sur l'angle.
    À appeler HORS autocast, sur des embeddings en float32."""

    def __init__(self, dim: int, n_classes: int, s: float = 30.0, m: float = 0.3):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_classes, dim))
        nn.init.xavier_uniform_(self.W)
        self.s, self.m = s, m

    def forward(self, emb, labels):
        cos = F.linear(F.normalize(emb, dim=1), F.normalize(self.W, dim=1))   # (N, C) : cos θ_c
        theta = torch.acos(cos.clamp(-1 + 1e-7, 1 - 1e-7))                   # éviter acos(±1)
        target = F.one_hot(labels, cos.size(1)).bool()
        logits = torch.where(target, torch.cos(theta + self.m), cos)
        return F.cross_entropy(self.s * logits, labels)                       # s = 1/τ
```

Dans `common.py`, j'ai aussi complété `recall_at_k`. Une requête compte comme réussie si au moins un de ses k premiers voisins a la même étiquette :

```python
def recall_at_k(emb, labels, ks=(1, 2, 4, 8), device=None):
    """Recall@k : chaque image sert de requête contre toutes les autres."""
    device = device or get_device()
    emb, labels = emb.to(device), labels.to(device)
    idx = knn_indices(emb, emb, max(ks), exclude_self=True)
    hits = labels[idx] == labels[:, None]                 # (N, kmax)
    return {k: hits[:, :k].any(dim=1).float().mean().item() for k in ks}
```

J'ai testé les deux pertes avec le code du sujet :

![Test de la triplet loss et d'ArcFace](captures/test_triplet_arcface.png)

### Étape 2 : Le script d'entraînement

Dans `train_cub.py`, il fallait convertir les embeddings en fp32 avant de calculer la perte :

```python
        for x, y in loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                emb = model(x)
            emb = emb.float()                                  # pertes en fp32, hors autocast
            if args.loss == "triplet":
                loss, frac_active = batch_hard_triplet(emb, y, args.margin)
                active += frac_active.item()
            else:
                loss = head(emb, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
```

### Étape 3 : Les mesures

J'ai lancé `ex4.sh` :

![Les trois runs de ex4.sh](captures/ex4_cub.png)

Puis `ex4bis.sh`, pour la seconde graine, l'autre marge et le taux d'apprentissage plus faible. Voici tous les résultats :

![Contenu de results_cub.csv](captures/ex4_csv.png)

### Question 1 : Test des pertes et Recall@k

Dans le test, chaque classe est sur son propre axe. Les images d'une même classe sont au même point, donc d_ap = 0. Deux classes différentes sont orthogonales, donc d_an = racine(2) ≈ 1,414. La perte vaut max(0 ; 0 - 1,414 + 0,2) = 0 : les négatifs sont déjà plus loin que la marge, il n'y a plus rien à apprendre.

| Embedding | Recall@1 | Recall@2 | Recall@4 | Recall@8 |
|---|---|---|---|---|
| imagenet | 47,84 % | 60,58 % | 73,23 % | 83,83 % |
| triplet | 47,20 % | 60,04 % | 71,62 % | 81,48 % |
| arcface | 48,67 % | 61,78 % | 73,35 % | 82,80 % |

L'entraînement n'apporte presque rien ici. ArcFace gagne 0,8 point en Recall@1 par rapport à ImageNet, et le triplet en perd 0,6. En Recall@8, c'est même ImageNet qui est devant.

### Question 2 : Courbes d'entraînement

![Recall@1 de validation pour les deux pertes](captures/tb_cub_recall.png)

![Ancres actives et perte du triplet](captures/tb_cub_triplet.png)

![Perte d'ArcFace](captures/tb_cub_arcface.png)

Le meilleur modèle est atteint à l'époque 13 pour le triplet (85,91 %) et à l'époque 5 pour ArcFace (86,66 %). ArcFace monte vite puis redescend jusqu'à 84,31 %, alors que sa perte continue de baisser. Le triplet est plus irrégulier : il baisse à l'époque 9 puis remonte.

La proportion d'ancres actives reste à 100 % jusqu'à l'époque 8, puis descend à 69 % à la fin. Avec batch-hard, on prend pour chaque ancre le positif le plus loin et le négatif le plus proche, donc la condition est difficile à respecter. Pendant les premières époques, la perte est proche de 0,2, la valeur de la marge : en moyenne, le pire positif est donc à peu près aussi loin que le pire négatif. Ensuite les classes d'entraînement se séparent, et de plus en plus d'ancres respectent la marge. Elles ont une perte nulle et ne donnent plus de gradient.

### Question 3 : Classes d'entraînement, de validation et de test

| Embedding | R@1 entraînement (80 classes) | R@1 validation (20 classes) | R@1 test (100 classes) |
|---|---|---|---|
| imagenet | 60,98 % | 86,24 % | 47,84 % |
| triplet | 82,83 % | 85,91 % | 47,20 % |
| arcface | 87,48 % | 86,66 % | 48,67 % |

On ne peut pas comparer directement les trois colonnes. La validation n'a que 20 espèces, donc il y a beaucoup moins de mauvais voisins possibles que dans le test avec 100 espèces. On le voit avec `imagenet`, qui n'a rien appris sur CUB et qui passe quand même de 86,24 % à 47,84 %.

Il faut plutôt regarder ce que l'entraînement change par rapport à `imagenet`. Sur les classes d'entraînement, le gain est de 22 points pour le triplet et de 26 points pour ArcFace. Sur la validation et le test, il est de moins d'un point. L'écart entre les deux mesure le sur-apprentissage sur les espèces vues : le réseau a appris à reconnaître ces 80 espèces, mais pas à mieux comparer des oiseaux en général.

La perte d'entraînement ne voit que les 80 espèces d'entraînement. Pour ArcFace, elle passe de 3,78 à l'époque 5 à 1,62 à l'époque 15, alors que le Recall@1 de validation baisse de 86,66 % à 84,31 %. Si j'avais choisi l'époque avec la perte, j'aurais gardé un moins bon modèle.

### Question 4 : Recouvrement entre CUB et ImageNet

Oui, il peut y avoir un biais. Les trois embeddings partent du même ResNet-18 pré-entraîné, donc tous les Recall@k sont concernés, sur le test comme sur la validation et l'entraînement. Si le réseau a déjà vu certaines images, ces chiffres sont trop optimistes.

Entre le triplet et ArcFace, la comparaison reste correcte, car les deux ont le même point de départ. Elle est plus douteuse avec `imagenet` : cette référence utilise directement les représentations apprises sur ces images, donc elle peut être avantagée. Je ne peux pas dire de combien avec mes mesures.

Pour éviter ce biais, il faudrait retirer du test les images de CUB présentes dans ImageNet, ou pré-entraîner le réseau sur des données qui ne contiennent aucune image de CUB.

### Question 5 : Seconde graine et marge d'ArcFace

| Perte | R@1 test, graine 0 | R@1 test, graine 1 | Moyenne | Écart entre graines |
|---|---|---|---|---|
| triplet | 47,20 % | 47,69 % | 47,45 % | 0,49 point |
| arcface | 48,67 % | 47,75 % | 48,21 % | 0,92 point |

L'écart moyen entre ArcFace et le triplet est de 0,8 point. C'est moins que l'écart entre les deux graines d'ArcFace. Avec la graine 1, les deux méthodes sont presque à égalité (47,75 % contre 47,69 %). ArcFace est devant dans les deux cas, mais avec deux graines je ne peux pas conclure qu'il est meilleur.

Pour la marge, m = 0,3 et m = 0,5 donnent le même Recall@1 de validation, 86,66 %. La validation ne permet donc pas de les départager, et je garde 0,3. Sur le test, on a 48,67 % et 48,85 %, donc la marge n'a pas d'effet visible ici. De toute façon, je n'ai pas le droit de choisir d'après le test.

### Question 6 : Taux d'apprentissage plus faible

| Embedding | lr encodeur | R@1 validation | R@1 test | Écart avec imagenet (test) |
|---|---|---|---|---|
| imagenet | | 86,24 % | 47,84 % | |
| triplet | 1e-4 | 85,91 % | 47,20 % | -0,64 |
| triplet | 3e-5 | 86,41 % | 49,29 % | +1,45 |
| arcface | 1e-4 | 86,66 % | 48,67 % | +0,83 |
| arcface | 3e-5 | 87,50 % | 50,37 % | +2,53 |

Le réglage explique une partie du problème. Avec 3e-5, les deux pertes s'améliorent sur la validation et sur le test, et elles passent toutes les deux devant ImageNet. Je pense qu'avec 1e-4, l'encodeur s'éloignait trop des poids ImageNet, qui étaient déjà bons.

Mais le gain reste petit, 2,5 points au mieux, et je n'ai qu'une graine pour ce réglage. Je pense que ce qui limite surtout, c'est le peu de données : 4 672 images et seulement 80 espèces. Avec 3e-5, ArcFace est encore à 86,04 % sur les classes d'entraînement contre 50,37 % sur le test, donc le sur-apprentissage est toujours là.

J'essaierais d'abord d'avoir plus d'espèces à l'entraînement. Sinon, je pourrais geler les premières couches de l'encodeur, mettre des augmentations plus fortes, ou prendre un réseau pré-entraîné plus grand. À chaque fois, il faudrait choisir sur la validation et utiliser plusieurs graines.

## Exercice 5 : Visualiser et analyser les échecs

### Étape 1 : Le script de visualisation

Pour CIFAR-10, j'envoie au projector les représentations `h`, avec les vignettes `thumbs` :

```python
for spec in args.cifar:
    name, kind, path = (spec.split(":") + [None])[:3]
    encoder, _ = load_cifar_encoder(kind, path)
    h, _, y = extract(encoder.to(device), loader, device)
    writer.add_embedding(h,
                         metadata=[CIFAR10_CLASSES[c] for c in y.tolist()],
                         label_img=thumbs, tag=f"cifar_{name}")
    print("CIFAR-10 :", name)
```

Pour CUB, `failed` contient les requêtes dont le premier voisin n'a pas la même étiquette :

```python
    # Cas d'échec : requêtes dont le plus proche voisin n'est pas de la bonne espèce
    nn5 = knn_indices(emb, emb, 5, exclude_self=True)
    failed = [i for i in range(len(labels)) if labels[nn5[i, 0]] != labels[i]]
    chosen = random.Random(args.seed).sample(failed, min(args.n_failures, len(failed)))
```

J'ai lancé `ex5.sh` :

![Sortie de ex5.sh](captures/ex5_visualize.png)

Il y a 3 121 échecs sur 5 924 requêtes pour le triplet et 3 044 pour ArcFace, soit des Recall@1 de 47,3 % et 48,6 %. C'est presque pareil qu'à l'exercice 4.

### Étape 2 : TensorBoard

J'ai ouvert le projector et choisi UMAP en 2D avec les paramètres par défaut (15 voisins), en coloriant par étiquette. J'ai retiré les vignettes de l'affichage, car elles cachaient les couleurs.

### Question 1 : Projector pour CIFAR-10

Encodeur aléatoire :

![UMAP de l'encodeur aléatoire](captures/proj_random.png)

Mon SimCLR :

![UMAP de mon SimCLR](captures/proj_simclr.png)

SimCLR de l'enseignant (500 époques) :

![UMAP du SimCLR de l'enseignant](captures/proj_teacher.png)

Supervisé :

![UMAP du modèle supervisé](captures/proj_sup.png)

Avec l'encodeur aléatoire, toutes les classes sont mélangées. On voit deux groupes, mais chacun contient toutes les couleurs, donc ils ne correspondent pas aux classes.

Avec mon SimCLR, les autos, les camions, les bateaux et une partie des grenouilles forment déjà des zones nettes. Les animaux restent mélangés au milieu, surtout les chats, les chiens et les oiseaux. Les cerfs touchent les chevaux, et les avions touchent les bateaux.

Avec l'enseignant, l'organisation est la même mais plus propre. Les oiseaux, les cerfs et les chevaux ont maintenant leur zone. Les chats et les chiens sont encore mélangés.

Le supervisé donne un amas par classe. Il reste deux paires qui se touchent : chat et chien, auto et camion.

Les chiffres de l'exercice 2 donnaient une seule précision par encodeur. Ici, on voit où sont les erreurs : elles ne sont pas réparties au hasard, elles viennent surtout de classes qui se ressemblent. La paire chat et chien pose problème à tous les encodeurs, même au supervisé. On voit aussi que les autos et les camions se touchent avec SimCLR, donc certaines de leurs images sont voisines, alors qu'il n'a vu aucune étiquette.

### Question 2 : Projector pour CUB

Triplet :

![UMAP de CUB avec le triplet](captures/proj_cub_triplet.png)

ArcFace :

![UMAP de CUB avec ArcFace](captures/proj_cub_arcface.png)

Il y a 20 espèces mais seulement 10 couleurs, donc chaque couleur sert pour deux espèces.

Les deux espaces se ressemblent beaucoup. Dans les deux cas, les espèces faciles à reconnaître sont à part : White Pelican, Horned Puffin et American Redstart. Les deux corbeaux (Common Raven et White necked Raven) sont dans le même amas et se mélangent. Le gros amas contient surtout les moineaux (Sparrow), avec des voisins de couleurs différentes presque partout. Les deux pies-grièches (Loggerhead Shrike et Great Grey Shrike) sont aussi mélangées entre elles.

La seule différence que je vois est que Whip poor Will est séparé du gros amas avec ArcFace, alors qu'il y est relié par d'autres points avec le triplet. Je ne peux pas dire qu'une méthode sépare vraiment mieux les espèces. C'est aussi ce que disent les Recall@1, qui sont proches : 47,20 % pour le triplet et 48,67 % pour ArcFace.

### Question 3 : Cas d'échec

Triplet :

![Échecs du triplet](failures_triplet.png)

ArcFace :

![Échecs d'ArcFace](failures_arcface.png)

La requête est en bleu, les voisins de la même espèce en vert et les autres en rouge. J'ai classé les 16 requêtes en regardant surtout le premier voisin.

| Catégorie | Nombre | Exemples |
|---|---|---|
| Espèces très proches | 10 | Red eyed Vireo et Warbling Vireo, White crowned Sparrow et White throated Sparrow, Bank Swallow et Tree Swallow |
| Pose ou cadrage | 4 | Black Tern et White necked Raven, Sage Thrasher |
| Mâle et femelle différents | 1 | American Redstart |
| Occultation et arrière-plan | 1 | Geococcyx |

Les espèces très proches sont le cas le plus fréquent. Pour le Red eyed Vireo, les 5 voisins du triplet sont tous des Warbling Vireo. La différence se joue sur de petits détails, comme un trait sur la tête, et le réseau ne les voit pas. Je pense qu'il faudrait des images en plus haute résolution et plus d'espèces proches à l'entraînement.

Pour la pose, le Black Tern a les ailes ouvertes, et son premier voisin est un corbeau qui vole aussi les ailes ouvertes. Le Sage Thrasher a 5 voisins de 5 espèces différentes, mais ce sont tous des oiseaux ternes, posés et vus de côté. Dans ces deux cas, les voisins ont la même silhouette mais pas le même plumage. On pourrait essayer des augmentations plus fortes, ou mettre dans les batchs des poses variées de la même espèce.

L'American Redstart mâle est noir et orange. La requête est grise et jaune, donc c'est une femelle ou un jeune, et ses voisins sont des oiseaux gris et jaunes d'autres espèces. Une même étiquette regroupe donc deux apparences. Dans le projector, cette espèce semblait facile, mais il n'y avait que 20 espèces et pas celles qui ressemblent à la femelle. Il faudrait que les K images d'une espèce dans un batch contiennent les deux, ou utiliser plusieurs prototypes par classe avec ArcFace.

Pour le Geococcyx, l'oiseau est à moitié caché par un rocher et il a la même couleur que le sol. L'image contient surtout du décor, et aucun des 5 voisins n'est bon. On pourrait recadrer les images autour de l'oiseau avant de calculer l'embedding.

Il n'y a que 8 requêtes tirées au hasard par méthode, donc ces proportions donnent seulement une idée.

### Question 4 : Limites de t-SNE et UMAP

Ces méthodes gardent surtout les voisinages. La taille des amas et la distance entre deux amas ne veulent presque rien dire. Par exemple, sur la capture du supervisé, je ne peux pas conclure que les bateaux sont plus loin des grenouilles que des chiens, ni que les petits amas sont plus compacts.

Le résultat dépend aussi des paramètres, comme le nombre de voisins, et la disposition change quand on relance le calcul. Enfin, on passe de 512 ou 128 dimensions à 2, donc on perd forcément de l'information, et deux classes qui se touchent à l'écran peuvent être séparables dans l'espace de départ. Il faut donc s'appuyer sur des mesures comme le k-NN ou le Recall@k, et utiliser ces images seulement pour comprendre.

## Rapport final

J'ai lancé `python summarize.py` pour afficher mes fichiers CSV en Markdown, puis j'ai regroupé les résultats dans deux tableaux.

### Tableaux comparatifs

Encodeurs CIFAR-10 :

| Encodeur | Espace | Étiquettes | k-NN | Sonde linéaire | Temps GPU |
|---|---|---|---|---|---|
| aléatoire | h | 100 % | 38,99 % | 42,65 % | 0 |
| aléatoire | h | 10 % | 32,41 % | 37,68 % | 0 |
| aléatoire | h | 1 % | 24,88 % | 26,48 % | 0 |
| enseignant, époque 10 | h | 100 % | 66,90 % | 73,15 % | 1,0 min |
| enseignant, époque 25 | h | 100 % | 70,36 % | 75,89 % | 2,6 min |
| mon SimCLR (30 époques) | h | 100 % | 77,88 % | 80,54 % | 9,1 min |
| mon SimCLR (30 époques) | h | 10 % | 73,00 % | 77,31 % | 9,1 min |
| mon SimCLR (30 époques) | h | 1 % | 68,11 % | 67,33 % | 9,1 min |
| mon SimCLR (30 époques) | z | 100 % | 76,54 % | 75,94 % | 9,1 min |
| mon SimCLR (30 époques) | z | 10 % | 73,47 % | 74,52 % | 9,1 min |
| mon SimCLR (30 époques) | z | 1 % | 69,04 % | 66,19 % | 9,1 min |
| enseignant, époque 50 | h | 100 % | 72,62 % | 76,99 % | 5,1 min |
| enseignant, époque 100 | h | 100 % | 71,40 % | 77,49 % | 10,2 min |
| enseignant, époque 200 | h | 100 % | 75,03 % | 79,60 % | 20,4 min |
| enseignant, époque 500 | h | 100 % | 87,56 % | 88,89 % | 51 min |
| enseignant, époque 500 | h | 10 % | 85,76 % | 87,32 % | 51 min |
| enseignant, époque 500 | h | 1 % | 80,87 % | 80,71 % | 51 min |
| enseignant, époque 500 | z | 10 % | 85,80 % | 86,40 % | 51 min |
| enseignant, époque 500 | z | 1 % | 81,08 % | 79,61 % | 51 min |
| supervisé sur 10 % (30 époques) | h | 10 % | 63,33 % | 64,47 % | 0,7 min |
| supervisé (30 époques) | h | 100 % | 92,90 % | 92,94 % | 3,7 min |

Le temps est celui de l'entraînement de l'encodeur. Pour l'enseignant, le sujet donne 51 minutes pour 500 époques, et j'ai calculé les autres temps en proportion. Les durées ne viennent pas toutes du même GPU : une H100 pour mon SimCLR, une L4 pour le supervisé, et un GPU entier pour l'enseignant.

Configurations CUB-200 :

| Run | Graine | Marge | lr encodeur | R@1 val | R@1 test | R@2 test | R@4 test | R@8 test |
|---|---|---|---|---|---|---|---|---|
| imagenet |  |  |  | 86,24 % | 47,84 % | 60,58 % | 73,23 % | 83,83 % |
| triplet | 0 | 0,2 | 1e-4 | 85,91 % | 47,20 % | 60,04 % | 71,62 % | 81,48 % |
| arcface | 0 | 0,3 | 1e-4 | 86,66 % | 48,67 % | 61,78 % | 73,35 % | 82,80 % |
| triplet-s1 | 1 | 0,2 | 1e-4 | 86,58 % | 47,69 % | 60,50 % | 72,11 % | 82,49 % |
| arcface-s1 | 1 | 0,3 | 1e-4 | 87,08 % | 47,75 % | 59,64 % | 71,69 % | 82,01 % |
| arcface-m05 | 0 | 0,5 | 1e-4 | 86,66 % | 48,85 % | 61,23 % | 72,42 % | 82,07 % |
| triplet-lr3e5 | 0 | 0,2 | 3e-5 | 86,41 % | 49,29 % | 62,37 % | 74,36 % | 84,20 % |
| arcface-lr3e5 | 0 | 0,3 | 3e-5 | 87,50 % | 50,37 % | 63,08 % | 74,51 % | 84,25 % |

### Analyse des courbes et des visualisations

SimCLR converge lentement. Sur mes courbes de l'exercice 1, la perte ne bouge presque plus à la fin (3,082), mais le k-NN gagne encore 1,1 point entre les époques 25 et 30. Sur la courbe de l'exercice 2, la sonde de l'enseignant passe de 79,60 % à 88,89 % entre les époques 200 et 500, quand le taux d'apprentissage descend.

Les augmentations comptent plus que la température. Enlever la distorsion de couleur fait perdre 24 points de k-NN, et enlever le recadrage 27 points. Entre la meilleure température (0,2) et la pire (1), l'écart est de 8,5 points. Dans les deux cas, la perte finale ne permet pas de dire quel encodeur est le meilleur.

Pour le triplet, toutes les ancres sont actives jusqu'à l'époque 8, puis la proportion descend à 69 %. Le modèle sépare donc de mieux en mieux les espèces d'entraînement. Mais le Recall@1 de validation reste entre 82 % et 86 %, donc ça ne sert presque pas aux nouvelles espèces.

Dans le projector, les classes de CIFAR-10 sont mélangées avec l'encodeur aléatoire, en partie séparées avec mon SimCLR, et bien séparées avec le supervisé. C'est le même ordre que le k-NN : 38,99 %, 77,88 % et 92,90 %. Sur CUB, les moineaux restent mélangés avec les deux pertes, et 10 des 16 échecs que j'ai regardés viennent d'espèces très proches.

### Recommandation

Pour l'entreprise qui a un million d'images non annotées et 5 000 annotées, je recommande le pré-entraînement auto-supervisé si elle n'a pas les moyens d'annoter beaucoup plus d'images. C'est presque la situation de l'exercice 2 avec 10 % des étiquettes, soit 5 000 images : la sonde sur le SimCLR de l'enseignant donne 87,32 %, contre 64,67 % pour le supervisé.

Il faut par contre prévoir assez de calcul. Les 500 époques de l'enseignant ont pris 51 minutes pour 50 000 images. Avec un million d'images, donc 20 fois plus, ça ferait environ 17 heures pour le même nombre d'époques, et plus si les images sont plus grandes que 32 × 32. Il faut aussi choisir des augmentations adaptées aux images de l'entreprise, vu leur effet dans l'exercice 3.

Je ne le recommanderais pas si presque toutes les images étaient annotées, car le supervisé est alors meilleur (92,94 % contre 88,89 %) et moins cher. Si les images ressemblent à celles d'ImageNet, je testerais d'abord un réseau déjà pré-entraîné : sur CUB, il donne 47,84 % de Recall@1 sans aucun entraînement, et mes meilleurs réglages n'ajoutent que 2,5 points.

Pour le moteur de recherche de produits similaires, je choisirais ArcFace si chaque image annotée a une référence de produit. Il n'a pas besoin de choisir des triplets, et c'est lui qui a le meilleur Recall@1 de validation (87,50 % avec un taux d'apprentissage de 3e-5). L'écart avec le triplet est petit et je n'ai que deux graines, donc ce n'est pas un choix très sûr. Si l'entreprise sait seulement que deux images se ressemblent ou non, sans référence de produit, il faut prendre le triplet.

Le coût n'aide pas à choisir : les deux pertes prennent environ 1,4 minute pour 15 époques sur 4 672 images. Pour 5 000 images, ce serait donc du même ordre. Avec ArcFace, il faut seulement penser que le nombre de prototypes augmente avec le nombre de produits. Dans les deux cas, je partirais d'un encodeur pré-entraîné, et je vérifierais le Recall@k sur des produits jamais vus pendant l'entraînement.
