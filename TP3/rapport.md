# TP3 : MLP vs CNN sur ImageNet

## Exercice 1 : Préparation d'ImageNet et augmentation de données

J'ai créé `train_imagenet.py` et j'ai complété les trous :

```python
# 1. Pipeline d'entraînement (avec Data Augmentation)
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(227),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# 2. Pipeline de validation (déterministe)
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(227),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

def get_dataloaders(batch_size=256, n_workers=8, subset_size=None):
    print("Chargement d'ImageNet...")
    train_dataset = ImageNet(root=data_dir, split="train", transform=train_transform)
    val_dataset   = ImageNet(root=data_dir, split="val",   transform=val_transform)

    # Optionnel : sous-ensemble pour tester rapidement le code en séance
    if subset_size is not None:
         generator = torch.Generator().manual_seed(42)
         train_indices = torch.randperm(len(train_dataset), generator=generator)[:subset_size]
         val_indices   = torch.randperm(len(val_dataset), generator=generator)[:subset_size // 4]
         train_dataset = Subset(train_dataset, train_indices)
         val_dataset   = Subset(val_dataset, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=n_workers, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=n_workers, pin_memory=True)
    return train_loader, val_loader
```

J'ai mis `shuffle=True` pour le train pour que les batchs ne soient pas toujours les mêmes d'une époque à l'autre, et `shuffle=False` pour la validation car l'ordre ne change rien quand on évalue.

### Question 1 : Que se passe-t-il si on oublie `transforms.Normalize` ? Pourquoi calculer les statistiques seulement sur le train ?

Sans `Normalize`, les pixels restent entre 0 et 1, donc ils sont tous positifs. Mathématiquement, pour un neurone z = somme(w_i * x_i) + b, le gradient d'un poids vaut dL/dw_i = dL/dz * x_i. Comme tous les x_i sont positifs, ces gradients ont tous le même signe : tous les poids d'un même neurone sont modifiés dans le même sens à chaque itération. La descente de gradient avance alors en zigzag et met plus de temps à converger.

Numériquement, les entrées ne sont pas centrées en 0 et n'ont pas une variance de 1, alors que l'initialisation des poids est prévue pour ce cas-là. Les activations et les gradients peuvent donc devenir trop grands ou trop petits au fil des couches, et il devient plus difficile de choisir un learning rate qui marche bien. L'entraînement est moins stable.

Il faut calculer la moyenne et l'écart-type seulement sur le train, parce que la validation doit représenter des données que le modèle n'a jamais vues. Si on les utilise pour calculer les statistiques, on fait une fuite de données et le résultat en validation n'est plus fiable. Les valeurs `IMAGENET_MEAN` et `IMAGENET_STD` du code sont d'ailleurs calculées sur le train d'ImageNet.

### Question 2 : Pourquoi `RandomResizedCrop` et `RandomHorizontalFlip` sur le train, mais `Resize` + `CenterCrop` sur la validation ?

Sur le train, on fait de l'augmentation de données. À chaque époque, le modèle voit une version un peu différente de chaque image (un autre recadrage, parfois en miroir). Il ne peut donc pas apprendre les images par cœur, et il apprend à reconnaître les objets même s'ils sont plus gros, décalés ou retournés. Ça limite le sur-apprentissage.

Sur la validation, on n'entraîne pas le modèle, on veut juste mesurer ses performances. L'augmentation ne sert donc à rien, et il faut que ce soit toujours la même image qui soit évaluée, sinon les résultats changeraient d'une époque à l'autre à cause du hasard et on ne pourrait pas les comparer. C'est pour ça qu'on n'utilise pas de flip. `Resize(256)` puis `CenterCrop(227)` donnent toujours le même résultat, à la même taille que les images du train, et gardent le centre de l'image, là où se trouve en général l'objet.

### Question 3 : Exemple où `RandomHorizontalFlip` serait néfaste

Si on veut classer des photos de mains en « main gauche » ou « main droite », le flip transforme une main gauche en main droite, mais l'étiquette reste « main gauche ». Environ la moitié des images d'entraînement aurait donc une étiquette fausse, et le modèle ne pourrait pas apprendre à distinguer les deux classes. C'est le même problème pour toute tâche où la classe dépend du sens gauche/droite, comme la reconnaissance de lettres (« b » et « d »).

## Exercice 2 : MLP vs AlexNet

### Étape 1 : Implémentation du MLP

J'ai complété la classe `MLP`. La première couche prend l'image aplatie, la deuxième reste en taille 256, et la dernière donne les 1000 classes :

```python
class MLP(nn.Module):
    def __init__(self, input_size=3 * 227 * 227, hidden_size=256, num_classes=1000):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        x = torch.flatten(x, 1)
        return self.classifier(x)
```

#### Question 1 : Nombre de paramètres du MLP

L'entrée fait 3 × 227 × 227 = 154 587 valeurs. Une couche `Linear(n_in, n_out)` a n_in × n_out poids et n_out biais.

| Couche | Poids | Biais | Total |
|---|---|---|---|
| Linear(154 587, 256) | 39 574 272 | 256 | 39 574 528 |
| Linear(256, 256) | 65 536 | 256 | 65 792 |
| Linear(256, 1000) | 256 000 | 1 000 | 257 000 |
| Total | 39 895 808 | 1 512 | 39 897 320 |

Le MLP a donc 39 897 320 paramètres avec les biais et 39 895 808 sans les biais. C'est la première couche qui en concentre plus de 99 % : 39 574 528 / 39 897 320 ≈ 99,2 %. Chaque pixel de l'image est relié à chacun des 256 neurones.

#### Question 2 : Défaut structurel du MLP avec une image aplatie

Quand on aplatit l'image, on perd sa structure spatiale. Le MLP reçoit une liste de 154 587 nombres et ne sait pas quels pixels sont voisins. Chaque poids correspond à une position précise dans l'image. Si le même objet apparaît un peu plus à gauche, ce ne sont plus les mêmes poids qui le voient, donc le MLP doit apprendre le même motif séparément à chaque position. Il n'est pas invariant par translation, contrairement à une convolution qui applique le même filtre partout.

### Étape 2 : Analyse et implémentation d'AlexNet

Pour remplir le tableau, j'ai utilisé :

- taille de sortie : H_out = (H_in + 2P - K) / S + 1, arrondi à l'entier inférieur ;
- paramètres d'une convolution : C_out × C_in × K × K + C_out ; d'une couche linéaire : n_in × n_out + n_out ;
- mémoire de sortie : C × H × W × 4 / 1024 KB.

#### Question 1 : Tableau complet

| Couche | Taille entrée (C, H×W) | Hyperparamètres (Filtres/Neurones, K, S, P) | Taille sortie (C, H×W) | # Paramètres (avec biais) | Mémoire sortie (KB) |
|---|---|---|---|---|---|
| Conv1 + ReLU | 3, 227×227 | 64, 11×11, S=4, P=2 | 64, 56×56 | 23 296 | 784 |
| MaxPool1 | 64, 56×56 | -, 3×3, S=2, P=0 | 64, 27×27 | 0 | 182,25 |
| Conv2 + ReLU | 64, 27×27 | 192, 5×5, S=1, P=2 | 192, 27×27 | 307 392 | 546,75 |
| MaxPool2 | 192, 27×27 | -, 3×3, S=2, P=0 | 192, 13×13 | 0 | 126,75 |
| Conv3 + ReLU | 192, 13×13 | 384, 3×3, S=1, P=1 | 384, 13×13 | 663 936 | 253,5 |
| Conv4 + ReLU | 384, 13×13 | 256, 3×3, S=1, P=1 | 256, 13×13 | 884 992 | 169 |
| Conv5 + ReLU | 256, 13×13 | 256, 3×3, S=1, P=1 | 256, 13×13 | 590 080 | 169 |
| MaxPool3 | 256, 13×13 | -, 3×3, S=2, P=0 | 256, 6×6 | 0 | 36 |
| Flatten + Dropout | 256, 6×6 | p = 0.5 | 9216 (1D) | 0 | 36 |
| Linear1 + ReLU + Dropout | 9216 | 4096 neurones (p = 0.5) | 4096 | 37 752 832 | 16 |
| Linear2 + ReLU | 4096 | 4096 neurones | 4096 | 16 781 312 | 16 |
| Linear3 (Sortie) | 4096 | 1000 classes | 1000 | 4 097 000 | 3,91 |
| Total | | | | 61 100 840 | 2339,16 |

Par exemple, pour Conv1 : (227 + 2 × 2 - 11) / 4 + 1 = 56, avec 64 × 3 × 11 × 11 + 64 = 23 296 paramètres et 64 × 56 × 56 × 4 / 1024 = 784 KB. Pour MaxPool1 : (56 - 3) / 2 = 26,5, arrondi à 26, puis 26 + 1 = 27. Après MaxPool3, il reste 256 × 6 × 6 = 9216 valeurs, c'est pour ça que la première couche linéaire prend `256 * 6 * 6` en entrée.

#### Question 2 : Où sont les paramètres et où est la mémoire des activations ?

Les paramètres sont surtout dans les couches linéaires : elles en ont 58 631 144 sur 61 100 840, soit environ 96 %. Linear1 en a à elle seule 37,8 millions. Les cinq convolutions n'ont que 2 469 696 paramètres, car leurs filtres sont petits.

Pour la mémoire des activations, c'est l'inverse : elle est surtout dans la partie convolutive, et surtout au début du réseau. Les couches de Conv1 à MaxPool3 occupent 2267,25 KB sur 2339,16 KB, soit environ 97 %. Conv1 (784 KB) et Conv2 (546,75 KB) sont les plus lourdes, car leurs cartes de caractéristiques sont encore grandes (56×56 et 27×27). Les couches linéaires ne sortent que des vecteurs de 4096 ou 1000 valeurs.

#### Question 3 : Comparaison de la mémoire des activations avec le MLP

Pour le MLP, les sorties des trois couches font 256 + 256 + 1000 = 1512 valeurs, donc 1512 × 4 / 1024 ≈ 5,9 KB par image. AlexNet en demande environ 2339 KB, soit à peu près 400 fois plus, alors qu'il n'a qu'environ 1,5 fois plus de paramètres (61,1 millions contre 39,9 millions).

Ce n'est pas contradictoire, car les paramètres et les activations ne dépendent pas des mêmes choses. Dans une convolution, le même filtre est appliqué à toutes les positions de l'image : il y a peu de poids, mais chaque position donne une valeur de sortie à garder en mémoire. Conv1 a seulement 23 296 paramètres, mais elle produit 64 × 56 × 56 = 200 704 valeurs. Dans le MLP, c'est l'inverse : la première couche a énormément de poids, mais elle réduit tout de suite l'image à 256 valeurs. Pour l'entraînement, c'est donc AlexNet qui demandera beaucoup plus de VRAM par image, surtout avec des batchs de 256.

#### Implémentation d'AlexNet et vérification

J'ai complété AlexNet avec les valeurs du tableau :

```python
class AlexNet(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
```

Pour vérifier mes calculs, j'ai ajouté à la fin du script l'affichage de `count_parameters` pour les deux modèles :

```python
print("MLP :", count_parameters(MLP()))
print("AlexNet :", count_parameters(AlexNet()))
```

![Nombre de paramètres](captures/count_parameters.png)

J'obtiens 39 897 320 paramètres pour le MLP et 61 100 840 pour AlexNet, ce qui correspond exactement à ce que j'avais calculé à la main.

## Exercice 3 : Boucle d'entraînement, Early Stopping et comparaison rapide

### Étape 1 : Boucle d'entraînement et comparaison MLP / AlexNet

J'ai complété la fonction `evaluate` :

```python
@torch.no_grad()
def evaluate(loader, model, criterion):
    model.eval() # Désactive le Dropout !
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total
```

Dans `train_model`, j'ai complété le début de la boucle sur les époques et l'Early Stopping :

```python
    for epoch in range(num_epochs):
        model.train() # Active le Dropout !
```

```python
        # --- EARLY STOPPING ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), f"best_{run_tag}.pth")
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print("Early stopping déclenché !")
                break
```

Quand la val loss s'améliore, je garde la nouvelle meilleure valeur, je remets le compteur à 0 et je sauvegarde le modèle. Sinon, le compteur augmente, et on s'arrête quand il atteint `patience` (5 époques).

Pour lancer les deux entraînements de 10 époques sur 20 000 images, j'ai ajouté à la fin du script :

```python
train_model(model_name="mlp", num_epochs=10)
train_model(model_name="alexnet", num_epochs=10)
```

Au premier lancement, le script a planté avant même de démarrer :

![Erreur de syntaxe sur run_tag](captures/erreur_run_tag.png)

La ligne `run_ tag = f"{model_name}_sub{subset_size}_lr{lr}"` du sujet contient un espace dans le nom de la variable, ce qui donne une `SyntaxError`. Je l'ai corrigée en `run_tag = f"{model_name}_sub{subset_size}_lr{lr}"`, puis j'ai relancé.

![Entraînement du MLP](captures/train_mlp.png)

![Entraînement d'AlexNet](captures/train_alexnet.png)

Les deux modèles ont fait les 10 époques, et l'Early Stopping ne s'est pas déclenché : la val loss n'est jamais restée plus d'une époque sans battre sa meilleure valeur, alors qu'il en aurait fallu 5.

| Époque | MLP Train Loss | MLP Val Loss | MLP Val Acc | AlexNet Train Loss | AlexNet Val Loss | AlexNet Val Acc |
|---|---|---|---|---|---|---|
| 1 | 7,1556 | 6,9937 | 0,24 % | 6,9065 | 6,8946 | 0,12 % |
| 2 | 6,9497 | 6,9433 | 0,18 % | 6,8667 | 6,8392 | 0,18 % |
| 3 | 6,9192 | 6,9291 | 0,22 % | 6,8000 | 6,8095 | 0,20 % |
| 4 | 6,9007 | 6,9242 | 0,42 % | 6,7619 | 6,7782 | 0,24 % |
| 5 | 6,8812 | 6,9198 | 0,24 % | 6,7057 | 6,7056 | 0,42 % |
| 6 | 6,8662 | 6,9002 | 0,36 % | 6,6077 | 6,5983 | 0,46 % |
| 7 | 6,8490 | 6,8757 | 0,46 % | 6,5245 | 6,6152 | 0,62 % |
| 8 | 6,8247 | 6,8700 | 0,60 % | 6,4387 | 6,4896 | 0,66 % |
| 9 | 6,8056 | 6,8741 | 0,28 % | 6,3698 | 6,4497 | 1,08 % |
| 10 | 6,7812 | 6,8616 | 0,50 % | 6,2904 | 6,3637 | 0,90 % |

#### Question 1 : Rôle de `model.train()` et `model.eval()` pour le Dropout

`model.train()` met le modèle en mode entraînement. Dans ce mode, chaque couche `nn.Dropout` d'AlexNet met à zéro au hasard 50 % des neurones à chaque passage, et multiplie les autres par 2 pour garder le même ordre de grandeur en sortie. Ça oblige le réseau à ne pas dépendre de quelques neurones en particulier, et ça limite le sur-apprentissage.

`model.eval()` met le modèle en mode évaluation : le Dropout ne fait plus rien et tous les neurones sont utilisés. Le modèle donne alors toujours la même prédiction pour une même image.

Si on oubliait `model.eval()` dans `evaluate`, le Dropout resterait actif pendant la validation. La moitié des neurones serait coupée au hasard, donc les prédictions seraient moins bonnes et changeraient à chaque évaluation. La val loss serait plus haute qu'en réalité et bruitée, et l'Early Stopping ainsi que la sauvegarde du meilleur modèle se baseraient sur une mesure faussée.

#### Question 2 : Valeurs théoriques à l'initialisation

Si le modèle choisit au hasard parmi 1000 classes équilibrées, il a une chance sur 1000 de tomber juste, donc une accuracy de 1/1000 = 0,1 %. S'il donne la même probabilité 1/1000 à chaque classe, la CrossEntropyLoss vaut -ln(1/1000) = ln(1000) ≈ 6,908.

Pour AlexNet, c'est très cohérent : à la première époque, la train loss vaut 6,9065 et la val loss 6,8946, presque exactement ln(1000), avec 0,12 % d'accuracy en train et en validation.

Pour le MLP, l'accuracy est aussi au niveau du hasard (0,10 % en train, 0,24 % en validation, ce qui ne fait que 12 images bien classées sur 5000). Par contre, sa train loss de la première époque vaut 7,1556, un peu au-dessus de ln(1000). Je pense que c'est parce que sa première couche a 154 587 entrées : au début de l'entraînement, chaque mise à jour fait beaucoup bouger ses sorties, et le modèle devient trop confiant sur de mauvaises classes. Comme la train loss est une moyenne sur toute l'époque, ces premiers batchs la font monter. Dès la deuxième époque, elle redescend à 6,9497, proche de ln(1000).

#### Question 3 : Comparaison du MLP et d'AlexNet sur 20 000 images

![Courbes de loss dans TensorBoard](captures/tensorboard_loss.png)

![Courbes d'accuracy dans TensorBoard](captures/tensorboard_accuracy.png)

J'ai mis le smoothing à 0 pour voir les vraies valeurs. Dans TensorBoard, l'axe horizontal commence à 0, donc le step 0 correspond à l'époque 1 du tableau. AlexNet est en bleu clair et le MLP en bleu foncé.

C'est AlexNet qui apprend le mieux. Sa val loss passe de 6,8946 à 6,3637 en 10 époques, alors que celle du MLP ne descend que de 6,9937 à 6,8616 et reste presque collée à ln(1000). AlexNet atteint 1,08 % de val accuracy à l'époque 9 (10 fois le hasard), contre 0,60 % au mieux pour le MLP. Les courbes d'AlexNet descendent nettement à partir de l'époque 5, alors que celles du MLP sont presque plates. Les convolutions utilisent la structure de l'image et réutilisent les mêmes filtres partout, ce qui leur permet d'apprendre des motifs utiles même avec peu d'images.

C'est le MLP qui sur-apprend le plus vite. Sa val loss passe au-dessus de sa train loss dès l'époque 3, et l'écart grandit à chaque époque jusqu'à +0,08 à l'époque 10. Sa train loss continue de baisser, mais sa val loss ne bouge presque plus. Sa val accuracy est aussi très irrégulière (0,60 % à l'époque 8, puis 0,28 % à l'époque 9). Pour AlexNet, la train loss et la val loss restent presque égales jusqu'à l'époque 6, et l'écart n'apparaît qu'à partir de l'époque 7.

Le MLP a 39,9 millions de paramètres, dont presque tous dans la première couche, et aucune régularisation à part le weight decay. Avec seulement 20 images par classe en moyenne, il a assez de poids pour retenir les pixels des images d'entraînement, mais pas de quoi apprendre des motifs qui généralisent. AlexNet sur-apprend plus tard grâce au Dropout dans son classifieur et aux convolutions, qui partagent leurs poids sur toute l'image. Les deux modèles restent quand même loin d'un vrai sur-apprentissage après 10 époques, car leurs losses sont encore proches de 6,9.

### Étape 2 : Impact de la profondeur (modification d'architecture)

J'ai créé une classe `DeepAlexNet`, qui est une copie d'AlexNet avec 3 convolutions en plus juste après Conv5. Le classifieur est le même que celui d'AlexNet, seule la partie `features` change (les trois dernières `Conv2d(256, 256, kernel_size=3, padding=1)` avant le dernier `MaxPool2d` sont les nouvelles) :

```python
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
```

Avec un padding de 1 et un noyau 3×3, ces couches gardent la taille 256 × 13 × 13, donc le classifieur ne change pas. Chaque couche ajoute 256 × 256 × 3 × 3 + 256 = 590 080 paramètres, soit 61 100 840 + 3 × 590 080 = 62 871 080 au total. J'ai ajouté le cas `"deep_alexnet"` dans `train_model` :

```python
    if model_name == "alexnet":
        model = AlexNet(num_classes=1000).to(device)
    elif model_name == "mlp":
        model = MLP(num_classes=1000).to(device)
    elif model_name == "deep_alexnet":
        model = DeepAlexNet(num_classes=1000).to(device)
    else:
        raise ValueError("Modèle inconnu")
```

Puis j'ai remplacé les deux appels de l'étape 1 par un entraînement de 10 époques sur le même sous-ensemble :

```python
train_model(model_name="deep_alexnet", num_epochs=10)
```

![Entraînement d'AlexNet profond](captures/train_deep_alexnet.png)

Le nombre de paramètres affiché (62 871 080) correspond bien au calcul.

| Époque | AlexNet Train Loss | AlexNet Val Loss | Profond Train Loss | Profond Val Loss | Profond Val Acc |
|---|---|---|---|---|---|
| 1 | 6,9065 | 6,8946 | 6,9082 | 6,9076 | 0,08 % |
| 2 | 6,8667 | 6,8392 | 6,9029 | 6,9100 | 0,08 % |
| 3 | 6,8000 | 6,8095 | 6,8968 | 6,9108 | 0,08 % |
| 4 | 6,7619 | 6,7782 | 6,8937 | 6,9132 | 0,08 % |
| 5 | 6,7057 | 6,7056 | 6,8895 | 6,9064 | 0,08 % |
| 6 | 6,6077 | 6,5983 | 6,8608 | 6,9238 | 0,08 % |
| 7 | 6,5245 | 6,6152 | 6,8059 | 6,8246 | 0,18 % |
| 8 | 6,4387 | 6,4896 | 6,7751 | 6,8033 | 0,18 % |
| 9 | 6,3698 | 6,4497 | 6,7632 | 6,8041 | 0,16 % |
| 10 | 6,2904 | 6,3637 | 6,7435 | 6,7938 | 0,14 % |

![Loss d'AlexNet et d'AlexNet profond](captures/tensorboard_deep_loss.png)

![Accuracy d'AlexNet et d'AlexNet profond](captures/tensorboard_deep_accuracy.png)

#### Question : Sur-apprentissage ou sous-apprentissage ? Explication par la propagation du gradient

Le réseau profond a beaucoup de mal à démarrer. Pendant les 5 premières époques, sa train loss ne baisse que de 0,02 (de 6,9082 à 6,8895) et reste collée à ln(1000), alors que celle d'AlexNet baisse de 0,20 sur la même période. Sa val loss ne bouge pas du tout (entre 6,906 et 6,924), et sa val accuracy reste exactement à 0,08 % pendant 6 époques, ce qui fait 4 images sur 5000. Le réseau donne donc sans doute presque la même prédiction pour toutes les images. Il ne décolle qu'à l'époque 7, et il finit à 6,74 en train contre 6,29 pour AlexNet. Sa val loss ne s'est d'ailleurs pas améliorée de l'époque 2 à l'époque 4.

C'est du sous-apprentissage. C'est la train loss elle-même qui reste haute : le réseau n'arrive pas à apprendre les images qu'il voit, alors qu'il a plus de paramètres qu'AlexNet. En cas de sur-apprentissage, on verrait l'inverse : une train loss qui baisse bien et une val loss qui remonte. Ici, l'écart entre validation et train reste faible (+0,05 à l'époque 10, contre +0,07 pour AlexNet).

Du point de vue du gradient, la rétropropagation applique la règle de la chaîne : le gradient qui arrive aux premières couches est un produit de termes venant de toutes les couches traversées, poids et dérivées de ReLU. Avec 8 convolutions et 3 couches linéaires, ce produit a beaucoup de facteurs. S'ils sont souvent plus petits que 1, le gradient devient très petit dans les premières couches : c'est le problème de disparition du gradient (vanishing gradient). Les ReLU l'aggravent, car leur dérivée vaut 0 pour toutes les entrées négatives. Les premières couches apprennent donc très lentement, et le réseau reste longtemps proche de son initialisation, d'où le plateau autour de 6,91. Il n'y a ni BatchNorm ni connexions résiduelles (comme dans ResNet) pour éviter ce problème.

## Exercice 4 : Entraînement long sur ImageNet complet via sbatch

Le sujet parle d'un bloc `if __name__ == "__main__":`, que mon script n'avait pas encore. Je l'ai ajouté à la fin de `train_imagenet.py`, à la place de l'appel de l'exercice 3, pour entraîner AlexNet sur tout ImageNet :

```python
if __name__ == "__main__":
    train_model(model_name="alexnet", subset_size=None, num_epochs=50)
```

J'ai créé `run_imagenet.sh` à partir du script du sujet. J'ai seulement ajouté deux lignes, `#SBATCH --account=csc_8607` et `#SBATCH --qos=normal`, que le cluster demande pour accepter les jobs. Avant de soumettre, j'ai créé le dossier `logs/` à la main, parce que Slurm ouvre le fichier `logs/%x-%j.out` avant d'exécuter le script : le `mkdir -p logs` du script arriverait trop tard la première fois.

![Soumission du job et squeue](captures/sbatch_squeue.png)

Le job 54485 est bien passé en état `R` sur le nœud `starfighter-slurm-node-01-1`. Au début du fichier de sortie, `nvidia-smi` montre que le job a reçu une NVIDIA L4 avec 23 034 MiB de mémoire, et le modèle est bien initialisé avec 61 100 840 paramètres :

![Début du fichier de sortie du job](captures/job_debut.png)

Pendant la première époque, j'ai suivi la barre de progression dans le fichier `.err`, car `tqdm` écrit sur la sortie d'erreur :

![Progression de la première époque](captures/progression_epoque1.png)

Le job a été arrêté par Slurm au bout de 4 h, à cause de la limite `--time=04:00:00` :

![sacct du job](captures/sacct_job.png)

Il a eu le temps de faire 9 époques complètes :

![Résultats des 9 époques](captures/epoques_imagenet.png)

### Question 1 : Durée d'une époque et temps pour 100 époques

Pour avoir la durée exacte de la partie entraînement, j'ai récupéré la barre `tqdm` terminée de chaque époque dans le fichier `.err` (la barre de l'époque 1 apparaît deux fois, avec la même durée) :

![Durée de chaque époque](captures/duree_epoques.png)

La partie entraînement (5005 batchs de 256 images) dure entre 24 min 25 s et 24 min 46 s, soit 24 min 32 s en moyenne, à environ 3,4 batchs par seconde (à peu près 870 images par seconde). Il faut y ajouter la validation sur les 50 000 images du split val. Pour avoir la durée totale, j'ai utilisé la colonne « Relative » de TensorBoard (captures de la question 2) : il y a 3,424 h entre la fin de l'époque 1 et la fin de l'époque 9, donc 3,424 × 60 / 8 ≈ 25,7 min par époque, soit environ 25 min 40 s pour une époque complète (entraînement + validation). La validation prend donc un peu plus d'une minute.

À cette vitesse, 100 époques sans Early Stopping prendraient 100 × 25,7 min ≈ 2570 min, soit environ 43 heures. Avec la limite de 4 h par job, il faudrait donc relancer une dizaine de jobs à la suite.

### Question 2 : Courbes sur le dataset complet

![Loss sur ImageNet complet](captures/tensorboard_full_loss.png)

![Accuracy sur ImageNet complet](captures/tensorboard_full_accuracy.png)

| Époque | Train Loss | Val Loss | Val - Train | Train Acc | Val Acc |
|---|---|---|---|---|---|
| 1 | 5,7101 | 4,7588 | -0,951 | 4,43 % | 11,18 % |
| 2 | 4,7462 | 4,1366 | -0,610 | 11,98 % | 18,38 % |
| 3 | 4,3241 | 3,7444 | -0,580 | 17,07 % | 24,15 % |
| 4 | 4,0485 | 3,5337 | -0,515 | 20,64 % | 27,15 % |
| 5 | 3,8473 | 3,3102 | -0,537 | 23,45 % | 30,61 % |
| 6 | 3,6950 | 3,1847 | -0,510 | 25,69 % | 32,48 % |
| 7 | 3,5774 | 3,0701 | -0,507 | 27,40 % | 34,48 % |
| 8 | 3,4745 | 3,0050 | -0,470 | 28,98 % | 35,63 % |
| 9 | 3,3923 | 2,9160 | -0,476 | 30,22 % | 37,29 % |

Les quatre courbes s'améliorent à chaque époque. Après 9 époques, AlexNet atteint 37,29 % de val accuracy, alors qu'il n'arrivait qu'à 1,08 % au mieux sur 20 000 images.

Sur le dataset complet, la val loss reste toujours en dessous de la train loss, d'environ 0,5 à partir de l'époque 4. À l'exercice 3, sur 20 000 images, c'était l'inverse : la val loss d'AlexNet passait au-dessus de la train loss à partir de l'époque 7, avec un écart entre +0,05 et +0,09, et celle du MLP dès l'époque 3, avec un écart qui grandissait jusqu'à +0,08. Ici, on ne voit aucun signe de sur-apprentissage.

Le sur-apprentissage est beaucoup plus faible parce qu'il y a beaucoup plus de données : environ 1280 images par classe au lieu de 20. Avec autant d'images, le réseau ne peut pas les retenir par cœur avec ses 61 millions de paramètres, il est obligé d'apprendre des caractéristiques qui marchent sur toutes les images. En plus, en 9 époques, chaque image n'a été vue que 9 fois, et à chaque fois avec un recadrage et un flip différents grâce à l'augmentation de données. Le modèle ne voit donc presque jamais deux fois exactement la même image. Le Dropout et le weight decay continuent aussi de régulariser. Avec 37 % de val accuracy, le modèle est encore en train d'apprendre et loin d'avoir atteint ses limites.

### Question 3 : Pourquoi la val loss est-elle plus basse que la train loss ?

Je l'observe à toutes les époques, et c'est encore plus net au début : à l'époque 1, la val loss vaut 4,7588 contre 5,7101 en train. La val accuracy est aussi toujours environ 7 points au-dessus de la train accuracy.

La première raison est le Dropout. Pendant l'entraînement, le modèle est en mode `model.train()`, et les deux couches Dropout du classifieur coupent au hasard la moitié des neurones. Le modèle prédit donc moins bien, et la train loss est plus haute. Pendant l'évaluation, `model.eval()` désactive le Dropout, et le modèle complet est utilisé, ce qui donne une meilleure loss.

La deuxième raison est l'augmentation de données. Les images d'entraînement passent par `RandomResizedCrop`, qui peut ne garder qu'une petite partie de l'image, parfois sans l'objet en entier, et la déformer. Ce sont donc des images plus difficiles à classer. Les images de validation ne passent que par `Resize` et `CenterCrop`, qui gardent l'image entière centrée sur l'objet, et sont donc plus faciles.
