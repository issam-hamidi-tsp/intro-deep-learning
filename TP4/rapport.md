# TP4 : Réseaux récurrents et génération de séquences

## Exercice 1 : Exploration et prétraitement des partitions ABC

### Étape 1 : Chargement et découverte du jeu de données

J'ai créé le dossier `TP4` et commencé le script `train_music.py` avec le code du sujet. Le seul trou était dans `load_data` : comme le fichier est déjà ouvert, j'ai utilisé `json.load(f)`, qui lit directement un objet fichier (`json.loads` attend une chaîne de caractères).

```python
DATA_DIR = "/mnt/ssd/irishman"

def load_data(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

train_data = load_data(os.path.join(DATA_DIR, "train.json"))
val_data   = load_data(os.path.join(DATA_DIR, "validation.json"))

print(f"Nombre de chansons (Train) : {len(train_data)}")
print(f"Nombre de chansons (Val)   : {len(val_data)}")
print("\n--- Exemple de partition (Train[0]) ---")
print(train_data[0]["abc notation"])
```

J'ai lancé le script sur le cluster. La sortie contient aussi les résultats de l'étape 2, que je commente plus bas.

![Sortie du script pour l'exercice 1](captures/ex1_output.png)

### Question 1 : Nombre de partitions

Le fichier `train.json` contient 214122 partitions et `validation.json` en contient 2162. La validation représente donc à peu près 1 % des données.

### Question 2 : Rôle des métadonnées d'en-tête

Voici la première partition du jeu d'entraînement :

```
X:1
L:1/8
M:4/4
K:Emin
|: E2 EF E2 EF | DEFG AFDF | E2 EF E2 B2 |1 efe^d e2 e2 :|2 efe^d e3 B |: e2 ef g2 fe | 
 defg afdf |1 e2 ef g2 fe | efe^d e3 B :|2 g2 bg f2 af | efe^d e2 e2 ||
```

Je l'ai collée dans l'ABC Player pour la voir et l'écouter :

![Partition Train[0] dans l'ABC Player](captures/abc_player.png)

Les quatre premières lignes sont l'en-tête. Elles ne contiennent pas de notes, mais elles disent comment lire les notes qui suivent.

`X:1` est le numéro de référence du morceau dans le fichier. Il sert seulement à identifier la partition et ne change rien à la musique.

`L:1/8` fixe la durée par défaut d'une note à une croche. Une lettre seule comme `E` dure donc une croche, `E2` dure deux croches (une noire) et `e3` dure trois croches (une noire pointée). Sans cette ligne, on ne saurait pas interpréter les chiffres après les notes.

`M:4/4` donne la métrique : quatre temps de noire par mesure, soit 8 croches. On le vérifie dans la première mesure `E2 EF E2 EF` : 2 + 1 + 1 + 2 + 1 + 1 = 8 croches. Sur la partition, on voit le 4/4 au début de la portée.

`K:Emin` donne la tonalité, mi mineur. Elle fixe l'armure : on voit un dièse (fa dièse) au début de chaque portée dans le lecteur. Toutes les notes F sont donc jouées en fa dièse sans qu'il soit écrit dans le texte. Les altérations qui ne sont pas dans l'armure sont écrites à la main, comme `^d` (ré dièse) dans `efe^d`.

Après l'en-tête viennent les notes : les majuscules et les minuscules correspondent à deux octaves différentes, `|` sépare les mesures, `|:` et `:|` encadrent les reprises, et `|1` / `|2` marquent la première et la deuxième fin (les crochets 1 et 2 sur la partition).

### Étape 2 : Construction du vocabulaire et padding

J'ai complété le code à la suite dans le même script :

```python
# 1. Extraction déterministe (triée) des caractères uniques
all_text = "".join(song["abc notation"] for song in train_data + val_data)
unique_chars = sorted(list(set(all_text)))
vocab_size = len(unique_chars)
print(f"Taille du vocabulaire : {vocab_size} caractères uniques")

# 2. Mappings caractère <-> index
char_to_index = {char: idx for idx, char in enumerate(unique_chars)}
index_to_char = {idx: char for idx, char in enumerate(unique_chars)}

def vectorize_string(s):
    return [char_to_index[char] for char in s]

# 3. Statistiques de longueur et Padding
lengths = [len(song["abc notation"]) for song in train_data]
max_len = max(lengths)
avg_len = sum(lengths) / len(lengths)
print(f"Longueur moyenne : {avg_len:.1f} | Longueur max : {max_len}")

SEQ_LENGTH = 500  # Longueur fixe choisie (environ 2x la longueur moyenne)

def pad_or_truncate(sequence, max_length=SEQ_LENGTH):
    if len(sequence) < max_length:
        return sequence + " " * (max_length - len(sequence))
    else:
        return sequence[:max_length]
```

`set(all_text)` garde chaque caractère une seule fois, puis `sorted` les range dans l'ordre. Les deux dictionnaires sont construits à partir de cette liste triée, ce qui donne le même indice à un caractère dans les deux sens. `vectorize_string` utilise `char_to_index` pour passer du texte aux indices. Dans `pad_or_truncate`, j'ai utilisé `max_length` (et pas directement `SEQ_LENGTH`) pour que la fonction respecte la longueur qu'on lui passe en argument.

### Question 3 : Taille du vocabulaire et longueurs

D'après la sortie du script (capture plus haut), le vocabulaire contient 95 caractères uniques. Dans le jeu d'entraînement, une partition fait en moyenne 290,1 caractères et la plus longue en fait 2968.

### Question 4 : Pourquoi trier les caractères avec sorted()

Un `set` en Python n'a pas d'ordre garanti. Pour des chaînes de caractères, cet ordre peut changer d'une exécution à l'autre. Sans `sorted`, la liste `unique_chars` pourrait donc être dans un ordre différent à chaque lancement du script, et un même caractère n'aurait pas toujours le même indice.

Le modèle n'apprend que des indices : la ligne i de la couche d'embedding et la sortie i de la dernière couche correspondent au caractère qui avait l'indice i pendant l'entraînement. Si je sauvegarde les poids aujourd'hui et que je relance le script demain sans `sorted`, le nouveau `char_to_index` ne sera plus le même. Le prompt de départ serait converti avec les mauvais indices, et les indices prédits par le modèle seraient retraduits en mauvais caractères avec `index_to_char`. Le script ne planterait pas, puisqu'il y a toujours 95 caractères, mais la musique générée serait une suite de symboles sans sens, et même pas du texte ABC valide. Avec `sorted`, l'ordre ne dépend que des caractères présents dans les données, donc le dictionnaire est identique à chaque lancement.

### Question 5 : Pourquoi SEQ_LENGTH = 500 et pas max_len

La longueur moyenne est de 290,1 caractères, mais la plus longue partition en fait 2968. Si on alignait tout sur `max_len`, chaque séquence ferait 2968 caractères alors qu'une partition moyenne n'en a que 290. Environ 90 % de chaque séquence serait alors des espaces de padding.

Pour le temps de calcul, un RNN traite les caractères un par un, et le pas t a besoin du résultat du pas t-1. On ne peut donc pas paralléliser sur la longueur, et le temps d'un batch augmente proportionnellement à la longueur. Passer de 500 à 2968 rendrait chaque époque environ 6 fois plus lente (2968 / 500 ≈ 5,9), alors que la plupart de ces calculs se feraient sur des espaces.

Pour la mémoire GPU, la backpropagation through time doit garder les états cachés de chaque pas de temps pour calculer les gradients. La mémoire utilisée est donc elle aussi à peu près proportionnelle à la longueur. Il faudrait réduire beaucoup la taille de batch pour que ça tienne.

Pour l'apprentissage, le modèle passerait la majorité de son temps à apprendre qu'après des espaces vient encore un espace. La loss serait dominée par ce padding facile à prédire, et le modèle apprendrait moins bien la structure de la musique. En plus, des séquences de près de 3000 pas rendent la BPTT plus longue, et les problèmes de gradients qui disparaissent ou qui explosent sont plus forts quand la chaîne de multiplications est longue.

Avec 500, on garde en entier la grande majorité des partitions, puisque 500 est presque deux fois la moyenne. Seules les plus longues sont coupées, et on perd seulement leur fin, ce qui coûte peu par rapport au gain en temps et en mémoire.

## Exercice 2 : Dataset PyTorch auto-régressif et modélisation

### Étape 1 : Création du MusicDataset

J'ai complété `__getitem__` avec deux tranches de la même séquence. L'entrée `x` prend tous les caractères sauf le dernier (`seq[:-1]`) et la cible `y` tous sauf le premier (`seq[1:]`). Ainsi `y[t]` est le caractère qui suit `x[t]`, ce qui est exactement ce que le modèle doit prédire.

```python
class MusicDataset(Dataset):
    def __init__(self, raw_data, seq_length=SEQ_LENGTH, subset_size=None):
        if subset_size is not None:
            raw_data = raw_data[:subset_size]
        
        self.data = [
            vectorize_string(pad_or_truncate(song["abc notation"], seq_length))
            for song in raw_data
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = self.data[idx]
        # Entrée : tous les caractères sauf le dernier
        x = torch.tensor(seq[:-1], dtype=torch.long)
        # Cible : tous les caractères sauf le premier (décalage de +1)
        y = torch.tensor(seq[1:], dtype=torch.long)
        return x, y
```

### Question 6 : Dimensions de x et y, et type torch.long

Avec `SEQ_LENGTH = 500` et `BATCH_SIZE = 128`, un batch du DataLoader donne `x` de forme (128, 499) et `y` de forme (128, 499). Je l'ai vérifié avec le petit bloc de test de l'étape 2 (première ligne de la capture plus bas). Chaque séquence fait 500 caractères après le padding, et on en retire un pour faire le décalage : l'entrée perd le dernier caractère et la cible perd le premier, donc il en reste 499 dans les deux.

Les tenseurs contiennent des indices de caractères, pas des valeurs numériques. `nn.Embedding` s'en sert pour choisir une ligne de sa matrice, et il n'accepte que des entiers (on ne peut pas prendre la ligne 12,0 ou 12,5). De même, la cross-entropy de PyTorch attend en cible l'indice de la bonne classe sous forme d'entier `long`. En `float32`, on traiterait ces indices comme des quantités continues, alors qu'il s'agit de catégories : le caractère d'indice 40 n'est pas « deux fois » celui d'indice 20.

### Étape 2 : Architecture récurrente (RNN vs LSTM)

Pour `MusicModel`, l'embedding transforme les `vocab_size` indices en vecteurs de taille `embedding_dim`. La couche récurrente reçoit ces vecteurs (`embedding_dim` en entrée) et produit des états cachés de taille `hidden_size`. La couche linéaire projette chaque état caché vers les `vocab_size` scores.

```python
class MusicModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=256, hidden_size=512, rnn_type="lstm"):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        if self.rnn_type == "lstm":
            self.rnn = nn.LSTM(embedding_dim, hidden_size, batch_first=True)
        elif self.rnn_type == "rnn":
            self.rnn = nn.RNN(embedding_dim, hidden_size, batch_first=True)
        else:
            raise ValueError("rnn_type doit être 'rnn' ou 'lstm'")
            
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden_state=None):
        # x : (batch_size, seq_len)
        embeds = self.embedding(x)               # -> (batch_size, seq_len, embedding_dim)
        out, hidden_state = self.rnn(embeds, hidden_state) # -> out : (batch_size, seq_len, hidden_size)
        logits = self.fc(out)                    # -> (batch_size, seq_len, vocab_size)
        return logits, hidden_state

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
```

Le sujet ne donne pas de code pour utiliser ces classes. Pour répondre aux questions, j'ai donc ajouté ce bloc à la fin du script. Il crée un DataLoader sur 10000 partitions avec un batch de 128 et affiche la forme d'un batch. Ensuite, il construit les deux modèles, affiche leurs paramètres couche par couche et fait passer le batch dedans pour voir ce que contient `hidden_state`.

```python
BATCH_SIZE = 128
train_dataset = MusicDataset(train_data, subset_size=10000)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
x, y = next(iter(train_loader))
print(f"x : {x.shape} {x.dtype} | y : {y.shape} {y.dtype}")

for rnn_type in ["rnn", "lstm"]:
    model = MusicModel(vocab_size, rnn_type=rnn_type).to(device)
    print(f"{rnn_type} : embedding {count_parameters(model.embedding)} | rnn {count_parameters(model.rnn)} | fc {count_parameters(model.fc)} | total {count_parameters(model)}")
    logits, hidden_state = model(x.to(device))
    if rnn_type == "lstm":
        h_n, c_n = hidden_state
        print(f"logits : {logits.shape} | h_n : {h_n.shape} | c_n : {c_n.shape}")
    else:
        print(f"logits : {logits.shape} | h_n : {hidden_state.shape}")
```

![Sortie du script pour l'exercice 2](captures/ex2_output.png)

### Question 7 : Calcul du nombre de paramètres

L'embedding est une matrice de V lignes et embedding_dim colonnes, sans biais : 95 × 256 = 24320 paramètres, pour les deux modèles.

Pour le RNN, on a une matrice W_ih de taille hidden × embedding, une matrice W_hh de taille hidden × hidden et deux biais b_ih et b_hh de taille hidden :
512 × 256 + 512 × 512 + 512 + 512 = 131072 + 262144 + 1024 = 394240 paramètres.

Le LSTM a les mêmes matrices et les mêmes biais, mais pour chacune de ses 4 portes :
4 × (512 × 256 + 512 × 512 + 512 + 512) = 4 × 394240 = 1576960 paramètres.

La couche de sortie a une matrice hidden × V et un biais de taille V : 512 × 95 + 95 = 48640 + 95 = 48735 paramètres, pour les deux modèles.

Au total, cela donne 24320 + 394240 + 48735 = 467295 paramètres pour le modèle RNN et 24320 + 1576960 + 48735 = 1650015 pour le modèle LSTM. `count_parameters` donne exactement ces valeurs, couche par couche, sur la capture.

Le bloc LSTM a exactement 4 fois plus de paramètres parce que, là où le RNN calcule une seule transformation `tanh(W_ih x_t + b_ih + W_hh h_(t-1) + b_hh)`, le LSTM calcule 4 transformations de la même forme : la porte d'entrée i, la porte d'oubli f, la porte de sortie o et la mémoire candidate g. Chacune a ses propres W_ih, W_hh, b_ih et b_hh, de mêmes tailles que ceux du RNN. Les portes servent ensuite à mettre à jour la cellule, mais ces opérations (multiplications élément par élément) n'ajoutent pas de paramètres.

### Question 8 : Pourquoi une couche nn.Embedding

Si on passait directement l'indice i dans une couche linéaire 1 -> embedding_dim, la sortie serait `i × w + b`. Tous les caractères seraient alors sur une même droite, dans la direction w, et ne différeraient que par un facteur multiplicatif. Cela imposerait un ordre et des distances qui n'ont aucun sens : le caractère 41 serait presque identique au caractère 40, et le caractère 80 serait « deux fois » le caractère 40. Or ces indices viennent juste de l'ordre alphabétique de `sorted`, ils ne disent rien sur la musique.

`nn.Embedding` donne au contraire à chaque caractère son propre vecteur de 256 valeurs, appris indépendamment des autres. Cela revient à faire un one-hot suivi d'une couche linéaire, sans construire le vecteur one-hot. Pendant l'entraînement, le modèle peut ainsi rapprocher les caractères qui jouent un rôle proche (par exemple des notes, ou les symboles de barre `|` et `:`) et éloigner les autres.

### Question 9 : Structure de hidden_state pour RNN et LSTM

Avec `nn.RNN`, `hidden_state` est un seul tenseur h_n de forme (1, 128, 512), c'est-à-dire (nombre de couches, batch, hidden_size). Il contient le dernier état caché de chaque séquence du batch.

Avec `nn.LSTM`, `hidden_state` est un tuple de deux tenseurs (h_n, c_n), tous les deux de forme (1, 128, 512), comme on le voit sur la capture.

h_n est l'état caché : c'est ce que le LSTM renvoie à chaque pas de temps (dans `out`) et ce que la couche `fc` utilise pour prédire le caractère suivant. Il joue le rôle de mémoire à court terme. c_n est l'état de la cellule, la mémoire à long terme. Il est mis à jour par une addition contrôlée par les portes, `c_t = f × c_(t-1) + i × g` : la porte d'oubli décide ce qu'on garde et la porte d'entrée ce qu'on ajoute. Grâce à cette mise à jour additive, une information peut rester longtemps dans c sans être écrasée, et le gradient passe mieux à travers les pas de temps qu'avec le RNN simple. h_t est ensuite calculé à partir de la cellule avec la porte de sortie : `h_t = o × tanh(c_t)`.

Dans les deux cas, le premier 1 de la forme correspond au nombre de couches récurrentes : ici, il n'y en a qu'une.

## Exercice 3 : Entraînement, dynamique des gradients et comparaison RNN vs LSTM

J'ai complété `evaluate_model` et `train_model`. Dans les deux fonctions, les logits sont aplatis avec `reshape(-1, vocab_size)`, car la dernière dimension doit être le nombre de classes. Quand `max_grad_norm` est donné, il est passé à `clip_grad_norm_` comme `max_norm`. Enfin, c'est `optimizer.step()` qui met à jour les poids, juste après le calcul de la norme et le clipping.

```python
@torch.no_grad()
def evaluate_model(model, val_loader, loss_fn, vocab_size):
    model.eval()
    total_loss, total_correct, total_tokens = 0.0, 0, 0

    for x, y in val_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits, _ = model(x)
        
        # Aplatissement des dimensions (batch_size * seq_len, vocab_size) pour CrossEntropyLoss
        loss = loss_fn(logits.reshape(-1, vocab_size), y.reshape(-1))
        
        total_loss += loss.item() * y.numel()
        preds = logits.argmax(dim=-1)
        total_correct += (preds == y).sum().item()
        total_tokens  += y.numel()

    return total_loss / total_tokens, total_correct / total_tokens


def train_model(
    rnn_type="lstm",
    subset_size=10000,
    num_epochs=15,
    batch_size=128,
    lr=5e-3,
    embedding_dim=256,
    hidden_size=512,
    max_grad_norm=None,
    patience=5,
):
    train_dataset = MusicDataset(train_data, subset_size=subset_size)
    val_dataset   = MusicDataset(val_data)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = MusicModel(vocab_size, embedding_dim, hidden_size, rnn_type=rnn_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    clip_tag = f"clip{max_grad_norm}" if max_grad_norm is not None else "noclip"
    run_name = f"{rnn_type}_sub{subset_size}_lr{lr}_{clip_tag}_{time.strftime('%H%M%S')}"
    writer = SummaryWriter(log_dir=f"runs_rnn/{run_name}")
    save_path = f"best_{rnn_type}.pth"

    best_val_loss = float("inf")
    patience_counter = 0
    global_step = 0

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_train_loss, total_train_tokens = 0.0, 0
        epoch_grad_norms = []

        for x, y in tqdm(train_loader, desc=f"[{run_name}] Epoch {epoch}/{num_epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            
            logits, _ = model(x)
            loss = loss_fn(logits.reshape(-1, vocab_size), y.reshape(-1))
            loss.backward()

            # Calcul de la norme des gradients (et clipping éventuel AVANT optimizer.step())
            if max_grad_norm is not None:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            else:
                # Calcul de la norme sans modifier les gradients (max_norm=inf)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf"))

            epoch_grad_norms.append(grad_norm.item())
            if global_step % 20 == 0:
                writer.add_scalar("GradNorm/step", grad_norm.item(), global_step)

            optimizer.step()

            total_train_loss += loss.item() * y.numel()
            total_train_tokens += y.numel()
            global_step += 1

        avg_train_loss = total_train_loss / total_train_tokens
        avg_grad_norm  = sum(epoch_grad_norms) / len(epoch_grad_norms)
        val_loss, val_acc = evaluate_model(model, val_loader, loss_fn, vocab_size)

        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Validation", val_loss, epoch)
        writer.add_scalar("Accuracy/Validation", val_acc, epoch)
        writer.add_scalar("GradNorm/Epoch_Avg", avg_grad_norm, epoch)
        writer.flush()

        print(f"Epoch {epoch:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | Avg GradNorm: {avg_grad_norm:.3f}")

        # Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping déclenché à l'époque {epoch}.")
                break

    writer.close()
    return model
```

Le bloc de test de l'exercice 2 était un ajout de ma part. Je l'ai remplacé par les trois lancements demandés, qui s'exécutent l'un après l'autre :

```python
train_model(rnn_type="rnn", max_grad_norm=None)
train_model(rnn_type="rnn", max_grad_norm=1.0)
train_model(rnn_type="lstm", max_grad_norm=1.0)
```

J'ai lancé le script sur le cluster. Les trois runs ont fait leurs 15 époques sans que l'early stopping se déclenche.

Run 1 (RNN sans clipping) :

![Run 1 : RNN sans clipping](captures/train_run1.png)

Run 2 (RNN avec clipping à 1.0) :

![Run 2 : RNN avec clipping](captures/train_run2.png)

Run 3 (LSTM avec clipping à 1.0) :

![Run 3 : LSTM avec clipping](captures/train_run3.png)

J'ai ensuite récupéré le dossier `runs_rnn/` et ouvert TensorBoard, avec le smoothing à 0 et l'option « Ignore outliers in chart scaling » décochée. Pour toutes les courbes, la couleur rose correspond au LSTM (run 3), le bleu clair au RNN avec clipping (run 2) et le gris foncé au RNN sans clipping (run 1). Pour les courbes par époque, l'axe des abscisses est directement le numéro de l'époque (step 1 = époque 1), puisque le script enregistre avec `epoch`, qui commence à 1. Pour `GradNorm/step`, l'axe est le numéro du batch : il y a 79 batches par époque, et une valeur est enregistrée tous les 20 batches.

![Loss Train et Validation des 3 runs](captures/tb_loss.png)

![Accuracy de validation des 3 runs](captures/tb_accuracy.png)

![Norme des gradients des 3 runs](captures/tb_gradnorm.png)

### Question 10 : Pourquoi reshape(-1, vocab_size) et y.reshape(-1)

Les logits ont la forme (batch_size, seq_len, vocab_size), soit (128, 499, 95), et `y` a la forme (128, 499). `nn.CrossEntropyLoss` attend en entrée un tableau (N, C), avec une ligne de C scores par exemple, et une cible (N) qui contient la bonne classe de chaque exemple. Avec ces formes 3D, elle chercherait les classes dans la dimension 1, c'est-à-dire la dimension du temps, ce qui serait faux.

On aplatit donc le batch et le temps ensemble. Chaque position de chaque séquence devient un exemple de classification indépendant : « quel est le caractère suivant parmi les 95 ? ». `logits.reshape(-1, vocab_size)` donne un tenseur (N, 95) et `y.reshape(-1)` un vecteur de N cibles, dans le même ordre.

La valeur qui remplace le -1 est N = batch_size × seq_len, le nombre total de caractères à prédire dans le batch. Pour un batch complet, cela fait 128 × 499 = 63872. Pour le dernier batch d'entraînement, qui est plus petit (10000 = 78 × 128 + 16, donc 16 séquences), on a 16 × 499 = 7984. C'est pour cela qu'on écrit -1 et pas une valeur fixe.

### Question 11 : Pourquoi clip_grad_norm_ entre backward() et step()

C'est `loss.backward()` qui calcule les gradients et les range dans le `.grad` de chaque paramètre. Avant cet appel, il n'y a rien à mesurer ni à couper, puisque `zero_grad` vient de les remettre à zéro. Le clipping doit donc venir après.

`optimizer.step()` utilise ensuite ces `.grad` pour mettre à jour les poids. Si on faisait le clipping après le step, la mise à jour aurait déjà été faite avec le gradient trop grand, et réduire `.grad` ensuite ne servirait à rien. Le seul moment utile est donc entre les deux : on calcule les gradients, on les réduit si leur norme dépasse `max_norm` (en les multipliant par `max_norm / norme`, ce qui garde leur direction), puis on met à jour les poids avec ces gradients réduits.

`clip_grad_norm_` renvoie la norme totale calculée avant le clipping. C'est elle qu'on enregistre dans TensorBoard, donc pour le run 2 on voit la norme réelle du gradient et pas la valeur limitée à 1.

### Question 12 : Analyse expérimentale

#### Run 1 contre Run 2 : norme des gradients et stabilité

Sur `GradNorm/step`, les deux RNN partent d'une norme très grande au tout début, environ 6 au premier batch, contre environ 2,5 pour le LSTM. La norme tombe ensuite très vite sous 1 et reste entre 0,2 et 0,6 environ jusqu'à la fin. Le clipping à 1.0 n'agit donc vraiment qu'aux premiers batches et sur les batches où la norme fait un pic.

La différence se voit surtout sur la stabilité de la perte. Le run 1 a deux sauts nets. À l'époque 6, la loss de validation remonte de 0,7839 à 0,8510. À l'époque 14, c'est plus grave : la loss d'entraînement passe de 0,7136 à 0,8877, la loss de validation de 0,7460 à 0,8973 et l'accuracy de validation de 0,7659 à 0,7268. Le modèle perd d'un coup ce qu'il avait appris pendant plusieurs époques. À cette même époque, `GradNorm/Epoch_Avg` monte à 0,428 alors qu'elle était autour de 0,25 avant. Comme `GradNorm/step` n'enregistre qu'un batch sur 20, ce pic n'apparaît pas sur la courbe par batch, mais la moyenne montre que quelques batches ont eu un gradient beaucoup plus grand que les autres. Une seule mise à jour avec un gradient énorme suffit à envoyer les poids loin de là où ils étaient.

Le run 2 n'a pas ce genre de saut. Ses courbes de loss sont plus régulières, avec seulement une petite remontée à la dernière époque (0,7460 à 0,7676 en validation). À la fin, il est meilleur que le run 1 (val loss 0,7676 contre 0,8196, accuracy 0,7630 contre 0,7496). Par contre, les meilleures valeurs atteintes sont proches (0,7339 à l'époque 11 pour le run 1, 0,7395 à l'époque 12 pour le run 2). Le clipping n'aide donc pas le RNN à apprendre mieux, il l'empêche surtout de se dérégler.

Le problème corrigé est l'explosion du gradient. Dans un RNN, `h_t = tanh(W_hh h_(t-1) + W_ih x_t + b)`. Pendant la BPTT, le gradient qui remonte de t à t-1 est multiplié par `dh_t/dh_(t-1) = diag(1 - h_t²) W_hh`. Sur une séquence de 499 pas, on multiplie donc jusqu'à 499 fois par la même matrice W_hh. Si ces facteurs sont plus grands que 1 dans une direction, le gradient grandit de façon exponentielle et une seule mise à jour peut tout casser. Le clipping limite la taille du pas, mais garde la direction du gradient. Il ne règle pas le problème inverse, le gradient qui disparaît.

#### Run 2 contre Run 3 : RNN contre LSTM

Le LSTM est meilleur sur tous les points. Il converge plus vite : dès l'époque 1, sa loss de validation (0,7993) est meilleure que celle du RNN (0,9424), et dès l'époque 2 (0,6787), il fait déjà mieux que le meilleur résultat du RNN sur les 15 époques (0,7395). À la fin, il atteint une loss de validation de 0,5574 et une accuracy de 0,8198, contre 0,7676 et 0,7630 pour le RNN avec clipping. Ses courbes sont aussi très régulières. Sa loss de validation baisse encore légèrement à l'époque 15, et l'écart avec la loss d'entraînement (0,4951) reste petit, donc il ne sur-apprend pas encore. Le RNN, lui, stagne autour de 0,74 à 0,77 dès l'époque 7 environ. La norme des gradients du LSTM est aussi plus basse et plus stable (autour de 0,1 par époque). La contrepartie est le temps : d'après la colonne « Relative » de TensorBoard, le LSTM a mis 1,136 min contre environ 36 s pour chaque RNN, ce qui est cohérent avec ses 4 fois plus de paramètres récurrents.

L'explication vient de la mise à jour de la cellule. Dans le LSTM, on calcule à chaque pas trois portes avec une sigmoïde (valeurs entre 0 et 1) et une mémoire candidate :

```
f_t = sigmoid(W_f x_t + U_f h_(t-1) + b_f)    porte d'oubli
i_t = sigmoid(W_i x_t + U_i h_(t-1) + b_i)    porte d'entrée
o_t = sigmoid(W_o x_t + U_o h_(t-1) + b_o)    porte de sortie
g_t = tanh(W_g x_t + U_g h_(t-1) + b_g)       mémoire candidate
c_t = f_t * c_(t-1) + i_t * g_t
h_t = o_t * tanh(c_t)
```

où `*` est le produit élément par élément. Ce qui compte, c'est que c_t dépend de c_(t-1) par une simple multiplication par f_t, suivie d'une addition. Sur ce chemin, la dérivée vaut `dc_t/dc_(t-1) = f_t` : il n'y a ni multiplication par une matrice W_hh, ni dérivée de tanh. Sur k pas, le gradient est multiplié par le produit `f_t × f_(t-1) × ... × f_(t-k+1)`. Si le réseau apprend à mettre la porte d'oubli proche de 1 pour une information, cette information et son gradient traversent beaucoup de pas sans être écrasés. C'est le contraire du RNN, où le gradient est multiplié à chaque pas par `diag(1 - h_t²) W_hh` et devient vite minuscule.

Les portes sont en plus calculées à partir de l'entrée. Le LSTM choisit donc lui-même quand écrire dans la cellule (i_t), quand l'effacer (f_t) et quand la lire (o_t). Dans une partition, c'est utile pour garder par exemple la tonalité `K:` ou la métrique `M:` de l'en-tête pendant des centaines de caractères, ou pour savoir qu'une reprise `|:` a été ouverte et doit être fermée plus tard par `:|`. Un RNN simple a du mal à garder ces informations aussi longtemps.

### Question 13 : Réflexion sur la métrique

Avec `SEQ_LENGTH = 500`, une partition de 250 caractères est suivie de 250 espaces de padding. Environ la moitié des 499 cibles sont donc des espaces qui suivent d'autres espaces. Une fois que le modèle est dans cette zone, prédire « encore un espace » est trivial, et il le réussit presque à chaque fois. Ces positions faciles comptent dans `total_correct` et `total_tokens` exactement comme les vraies notes. Comme la longueur moyenne est de 290 caractères, une grande partie des positions de chaque séquence est du padding. L'accuracy de 0,82 du LSTM mélange donc la vraie prédiction de musique et ce padding facile, et le taux de bonnes prédictions sur les notes seules est forcément plus bas. Il en va de même pour la loss, qui est tirée vers le bas par ces positions.

Pour ne pas compter le padding dans la perte, il suffit d'utiliser l'argument `ignore_index` de la loss : `nn.CrossEntropyLoss(ignore_index=PAD_IDX)`. Les positions dont la cible vaut `PAD_IDX` ne comptent alors ni dans la loss ni dans le gradient. Ici, il y a un problème : le padding est l'espace, qui est aussi un vrai caractère de la musique (entre les groupes de notes, par exemple dans `E2 EF E2 EF`). Mettre `ignore_index=char_to_index[" "]` ignorerait aussi ces vrais espaces. Le plus propre est donc d'ajouter un caractère spécial réservé au padding, avec son propre indice (par exemple `vocab_size`), et de mettre cet indice dans `ignore_index`. Il faudrait aussi appliquer le même masque dans le calcul de l'accuracy.

## Exercice 4 : Génération musicale, température et job Slurm

### Étape 1 : Génération avec propagation de l'état caché

J'ai complété `generate_music` avec trois trous. On divise les logits du dernier pas par `temperature`, puis `F.softmax` transforme ces scores en probabilités. Enfin, on redonne `hidden_state` au modèle à chaque tour de boucle : le modèle repart ainsi de la mémoire accumulée sur tout ce qui a déjà été lu ou généré, alors qu'on ne lui donne qu'un seul nouveau caractère.

```python
@torch.no_grad()
def generate_music(model, start_sequence, output_length=300, temperature=1.0):
    model.eval()
    generated_seq = start_sequence

    # 1. Phase de pré-remplissage (lecture de l'amorce)
    input_indices = [char_to_index[c] for c in start_sequence]
    input_tensor = torch.tensor(input_indices, dtype=torch.long, device=device).unsqueeze(0) # (1, len_prompt)
    
    # On récupère les logits et l'état caché (h, c) à la fin de l'amorce
    logits, hidden_state = model(input_tensor, hidden_state=None)

    # 2. Boucle de génération auto-régressive caractère par caractère
    for _ in range(output_length):
        # Logits du dernier pas de temps divisés par la température
        last_logits = logits[:, -1, :] / temperature
        probs = F.softmax(last_logits, dim=-1).squeeze(0)

        # Tirage aléatoire selon la distribution de probabilité
        next_index = torch.multinomial(probs, num_samples=1).item()
        next_char = index_to_char[next_index]
        generated_seq += next_char

        # Le caractère généré devient la seule entrée (1, 1) du pas de temps suivant !
        input_tensor = torch.tensor([[next_index]], dtype=torch.long, device=device)
        logits, hidden_state = model(input_tensor, hidden_state=hidden_state)

    return generated_seq
```

### Question 14 : Efficacité algorithmique

Un pas de LSTM coûte toujours le même temps, quelle que soit la position dans la séquence, puisque ce sont les mêmes multiplications matricielles avec les mêmes tailles. On peut donc compter le coût en nombre de pas de LSTM. On note P la longueur de l'amorce.

Si on repassait toute la séquence à `model(full_seq, None)` à chaque itération, le modèle devrait relire depuis le début P + 1 caractères au premier tour, P + 2 au deuxième, et ainsi de suite jusqu'à P + N. Au total, cela fait N × P + (1 + 2 + ... + N) = N × P + N(N + 1)/2 pas, donc une complexité en O(N²) pour générer N caractères. Pour 300 caractères, cela ferait déjà plus de 45000 pas au lieu d'environ 300.

Avec notre méthode, l'amorce est lue une seule fois (P pas), puis chaque nouveau caractère ne demande qu'un seul pas, puisque `hidden_state` résume déjà tout le passé. Le total est de P + N pas, soit O(N). C'est possible parce que, dans un réseau récurrent, l'état caché contient justement tout ce dont le modèle a besoin du passé.

### Question 15 : Rôle mathématique de la température

On calcule `P(c) = exp(z_c / T) / somme sur c' de exp(z_c' / T)`. Pour deux caractères a et b, le rapport des probabilités vaut `P(a) / P(b) = exp((z_a - z_b) / T)`. Diviser par T revient donc à multiplier tous les écarts entre logits par 1/T.

Quand T tend vers 0 (par valeurs positives), 1/T devient énorme. Pour le caractère au plus grand logit, l'écart avec tous les autres est positif, donc chaque rapport `P(max) / P(autre)` tend vers l'infini. La probabilité du caractère au logit maximal tend vers 1 et toutes les autres vers 0 : la distribution devient un vecteur one-hot sur l'argmax. Le tirage avec `multinomial` choisit alors toujours le caractère le plus probable, ce qui correspond au décodage glouton (greedy decoding, argmax).

Quand T tend vers l'infini, tous les `z_c / T` tendent vers 0, donc tous les `exp(z_c / T)` tendent vers 1. La distribution devient uniforme : chaque caractère a une probabilité de 1/95. Le modèle n'a plus aucune influence, et on tire les caractères complètement au hasard.

Entre les deux, T = 1 redonne la distribution apprise par le modèle. T < 1 la rend plus « pointue » (plus de cohérence, moins de diversité) et T > 1 la rend plus plate (plus de diversité, plus d'erreurs).

### Question 16 : Écoute et analyse qualitative

Pour cette question, j'ai utilisé le LSTM entraîné plus longtemps avec le job sbatch de l'étape 2 (expliqué juste après). Le job génère les trois partitions à la fin de l'entraînement, à partir de l'amorce `X:1\nT:Irish Reel\nM:4/4\nL:1/8\nK:D\n` :

![Les trois générations](captures/sbatch_generation.png)

#### T = 0.2

```
X:1
T:Irish Reel
M:4/4
L:1/8
K:D
|:"^Strathspey." vD2 (FA) d2 (ef) | (gf)(ed) (cd) e2 |
 (dc)(BA) (GF)(ED) | (DF)(AF) (ED)(DE) | (FA)(FA) (BG)(FE) | D2 (FA) d2 (cd) | (ef)(ge) (dc)(BA) |
 (Bc)(dB) (AF)(ED) | (DF)(AF) (DF)(AF) | (DF)(AF) (DF)(AF) | (BG)(BG) (FA)(FA) | (dc)(BA) (BG) G2 |
 (FA)(dF) (AF)(DF) | (AF)(DF) (ED) (FG) | A
```

![Génération à T = 0.2 dans l'ABC Player](captures/abc_t02.png)

La syntaxe est parfaitement valide, et le lecteur affiche et joue la partition sans problème. Le modèle a même ajouté une annotation entre guillemets (« Strathspey. »), qui s'affiche au-dessus de la portée, comme dans certaines partitions du jeu de données. Toutes les mesures complètes font bien 8 croches, ce qui respecte `M:4/4` et `L:1/8`, et les notes restent dans la gamme de ré majeur. Par contre, c'est très répétitif : le motif `(DF)(AF)` revient 5 fois, dont quatre fois de suite sur deux mesures. On reconnaît bien le problème des basses températures : le modèle prend presque toujours le caractère le plus probable et tourne en boucle sur ce qu'il connaît le mieux. La partition s'arrête au milieu d'une mesure (`| A`), parce qu'on a demandé exactement 300 caractères. La reprise `|:` du début n'est jamais fermée.

#### T = 0.8

```
X:1
T:Irish Reel
M:4/4
L:1/8
K:D
 A3/2 F/ A3/2 F3/2 | G3/2 F/ E2 B,2 | A,3/2 B,/ A,2 d2 |
 e2 e2 e2 f2 | g2 f2 e2 d2 | B3/2 c/ d3/2 e/ d2 :: z d | e3 f e2 d2 | e2 B2 B3 c |
 d2 B2 c2 d2 | e3 d c2 B2 | g2 f2 e2 A2 | d2 B2 B2 F2 | B2 d2 B2 A2 | G2 F2 E2 D2 |
 E2 F2 G2 F2 | E2 F2 D4 :|
```

![Génération à T = 0.8 dans l'ABC Player](captures/abc_t08.png)

C'est la plus réussie. La syntaxe est valide, et la partition a une vraie structure en deux parties séparées par `::`, avec une levée `z d` au début de la deuxième partie et une fin propre sur `:|`. Les rythmes sont plus variés (notes pointées `A3/2 F/`, noires, blanche finale `D4`). La mélodie reste en ré majeur et se termine sur un ré, la tonique, ce qui sonne comme une vraie fin. Il y a quelques défauts : les trois premières mesures sont trop courtes (5 et 6 croches au lieu de 8), et le morceau sonne plus comme une suite de gammes descendantes (`g2 f2 e2 d2`, `G2 F2 E2 D2`) que comme un reel, qui serait plutôt fait de croches rapides.

#### T = 2.0

```
X:1
T:Irish Reel
M:4/4
L:1/8
K:D
|: D2d^c d2 D>G | Agaf efdF |1,2 C>"A"CF"Eb" EG"^#b..b\*TA" AG ::
g3"Fm a!xjDEr,bB x[GEe1:2S]:[aIn-Q:2!2eruwcta!13]2|q3umbeV\a3e
\"MRC-LavetuokrfC2B]/Ls9O" B4"F$" D8 |]
"B/DE" F5 AB"A/CE"FAqFB22E c3 |"Bbmoddo F" BBdim e2#a"Bb" bab2b2 BA(cB) d4(u |
 d/e/e/A/cg8) d{e}{gec(dA}B/c/d/ |{f} B3)(e{g}f>a)
```

![Génération à T = 2.0 dans l'ABC Player](captures/abc_t20.png)

Les deux premières mesures sont encore correctes (`D2d^c d2 D>G` fait bien 8 croches), mais tout se dégrade ensuite très vite. On voit apparaître des accords entre guillemets qui n'ont aucun sens (« Bbmoddo F », « MRC-LavetuokrfC2B] », « #b..b\*TA »), des lettres qui ne sont pas des notes (`q`, `w`, `j`), un champ `[aIn-Q:2!...]` mal formé, et des durées qui ne respectent plus la métrique (`D8` remplit une mesure entière à lui seul, `F5`, `b2b2`). L'ABC Player arrive encore à afficher quelque chose, mais les accords absurdes sont écrits au-dessus de la portée et la musique saute dans tous les sens. Avec un T grand, la distribution devient presque uniforme, les caractères rares et absurdes ont presque autant de chances que les bons, et une fois qu'une erreur est faite, le modèle continue à partir d'un contexte qu'il n'a jamais vu.

Pour moi, T = 0.8 est le meilleur réglage : T = 0.2 donne une partition correcte mais monotone, et T = 2.0 donne surtout du bruit.

### Étape 2 : Entraînement à plus grande échelle via sbatch

Le sujet permet d'utiliser le modèle de l'étape 2 pour les écoutes de la question 16, j'ai donc tout fait dans un seul job. À la fin de `train_music.py`, j'ai remplacé les trois lancements de l'exercice 3 par l'entraînement demandé (LSTM, `hidden_size=1024`, `subset_size=50000`, `max_grad_norm=1.0`, 30 époques), suivi de la génération des trois partitions. Avant de générer, je recharge `best_lstm.pth`, le meilleur modèle sauvegardé par l'early stopping, car le modèle de la dernière époque n'est pas forcément le meilleur.

```python
model = train_model(rnn_type="lstm", subset_size=50000, num_epochs=30, hidden_size=1024, max_grad_norm=1.0)
model.load_state_dict(torch.load("best_lstm.pth"))

start_sequence = "X:1\nT:Irish Reel\nM:4/4\nL:1/8\nK:D\n"
for temperature in [0.2, 0.8, 2.0]:
    print(f"\n--- Température {temperature} ---")
    print(generate_music(model, start_sequence, output_length=300, temperature=temperature))
```

J'ai pris `subset_size=50000` plutôt que `None`. Avec les 214122 partitions, une époque serait environ 4 fois plus longue, et 30 époques risquaient de ne pas tenir dans les 2 h du job.

Le script Slurm est celui du sujet. J'ai seulement ajouté les deux lignes `--account` et `--qos`, que le cluster demande pour accepter le job :

```bash
#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --account=csc_8607
#SBATCH --qos=normal
#SBATCH -J music-lstm
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
mkdir -p logs

source ~/miniforge3/etc/profile.d/conda.sh
conda activate deeplearning

echo "Job $SLURM_JOB_ID sur $SLURM_NODELIST"
nvidia-smi

python -u train_music.py
```

J'ai créé le dossier `logs/` avant de soumettre, puis lancé le job :

![Soumission du job](captures/sbatch_submit.png)

Voici les époques, récupérées dans le fichier de log :

![Entraînement du job sbatch](captures/sbatch_train.png)

L'early stopping s'est déclenché à l'époque 12. La meilleure loss de validation est 0,4958, atteinte à l'époque 7 (accuracy 0,8385). Les 5 époques suivantes n'ont pas fait mieux (0,4960 à l'époque 12, très proche mais pas inférieur), donc l'entraînement s'est arrêté avec la patience de 5. C'est ce modèle de l'époque 7 que j'ai rechargé pour la génération. Par rapport au run 3 de l'exercice 3 (0,5574 et 0,8198 après 15 époques), le modèle plus grand entraîné sur 5 fois plus de données est nettement meilleur, et il dépasse déjà le résultat final du run 3 dès la deuxième époque (0,5387 de loss pour 0,8235 d'accuracy).

Les courbes TensorBoard de ce run (step 1 = époque 1) :

![Loss du job sbatch](captures/tb_sbatch_loss.png)

![Accuracy et norme des gradients du job sbatch](captures/tb_sbatch_acc_grad.png)

La loss de validation n'est pas régulière : elle remonte aux époques 6 et 8, et la loss d'entraînement remonte aussi à l'époque 9 (de 0,4902 à 0,5153). La norme moyenne des gradients reste pourtant très basse (environ 0,06), donc ce n'est pas une explosion du gradient. Je pense plutôt que le pas d'apprentissage de 5e-3 est un peu grand pour ce modèle plus gros, et une baisse du learning rate au fil des époques aiderait sûrement. D'après la colonne « Relative », le job a duré environ 10 minutes. Les trois partitions générées à la fin de ce job sont celles commentées à la question 16.

### Bonus : augmentation de données par transposition

Pour transposer une partition, je parcourrais les notes après la ligne `K:` et je décalerais chacune du même nombre de demi-tons, par exemple +2 : `D` devient `E`, `F` devient `G`, etc. Il faudrait aussi changer la tonalité dans l'en-tête (`K:D` devient `K:E`) et gérer les altérations (`^`, `_`) quand une note tombe entre deux lettres. Les durées, les barres de mesure et les autres lignes d'en-tête ne changent pas. On pourrait faire ça à la volée dans `__getitem__`, avec un décalage tiré au hasard, pour que chaque époque voie une version différente de chaque morceau.

Cela réduirait le sur-apprentissage, parce que le modèle verrait la même mélodie écrite avec des lettres différentes. Il ne pourrait plus apprendre par cœur les suites exactes de caractères et devrait plutôt apprendre ce qui reste pareil d'une tonalité à l'autre : les intervalles, le rythme et la structure du morceau. En plus, on obtient beaucoup plus de données d'entraînement sans en collecter de nouvelles.
