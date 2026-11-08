# TP5 : Image Captioning avec RNN et Attention sur ResNet

## Exercice 1 : Chargement des données et Embeddings

### Chargement de Flickr30k

J'ai créé le script `dataset.py` avec le code du sujet et j'ai rempli les trous. Pour les transformations, j'ai mis `Resize((224, 224))` pour avoir la taille attendue par le ResNet, puis `ToTensor()` pour passer de l'image PIL à un tenseur avec des valeurs entre 0 et 1. Cette étape doit venir avant `Normalize`, qui travaille sur un tenseur. Le dataset reçoit ce `transform`, le découpage se fait avec 0.8 pour avoir 80 % d'entraînement, et seul le `train_loader` mélange les données. Pour le test, l'ordre n'a pas d'importance.

```python
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 1. Transformations des images (ResNet attend des images 224x224 normalisées)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    # Normalisation standard ImageNet
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. Chargement du dataset Flickr30k
dataset = datasets.Flickr30k(
    root='/mnt/ssd/flickr30k/flickr30k-images',
    ann_file='/mnt/ssd/flickr30k/results_20130124.token',
    transform=transform
)

# 3. Séparation Train (80%) / Test (20%)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size], generator=torch.Generator().manual_seed(42))

# 4. DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
```

Pour vérifier le chargement, j'ai ajouté à la fin du script un bloc `if __name__ == "__main__":` qui affiche la taille des ensembles, la forme d'un batch et les légendes de la première image. Comme ces lignes sont dans ce bloc, elles ne s'exécuteront pas quand j'importerai `dataset.py` dans les autres scripts.

```python
if __name__ == "__main__":
    print("Nombre d'images (total) :", len(dataset))
    print("Nombre d'images (train) :", len(train_dataset))
    print("Nombre d'images (test)  :", len(test_dataset))
    images, captions = next(iter(train_loader))
    print("Taille d'un batch d'images :", images.shape)
    print("Légendes de la première image :")
    for caption in captions:
        print(" -", caption[0])
```

![Sortie de dataset.py](captures/dataset_output.png)

Le dataset contient 31783 images. 80 % de 31783 donne 25426,4, arrondi à l'entier inférieur : 25426 images pour l'entraînement. Il en reste 6357 pour le test. Un batch a la forme `[32, 3, 224, 224]` : 32 images RGB de 224×224 pixels. Chaque image est associée à 5 légendes écrites par des personnes différentes. On le voit sur la première image du batch, décrite cinq fois de manières différentes (« Two young women are smiling... », « Two girls eat lunch in a cafeteria . », etc.).

### Question 1 : Pourquoi redimensionner toutes les images à une taille fixe de (224, 224) ?

Les images de Flickr30k n'ont pas toutes la même taille. Or le DataLoader empile les images d'un batch dans un seul tenseur de forme `[32, 3, H, W]`, ce qui n'est possible que si elles ont toutes la même hauteur et la même largeur. Sans redimensionnement, on ne pourrait pas former de batch.

La deuxième raison vient du transfer learning. Le ResNet50 pré-entraîné a appris ses filtres sur des images ImageNet de 224×224. En lui donnant des images de la même taille, les objets ont à peu près la même échelle que pendant son entraînement, et ses filtres restent adaptés. La taille d'entrée fixe aussi celle des feature maps en sortie : avec 224×224, la dernière couche convolutionnelle donne toujours une grille de 7×7. L'attention travaillera sur ces régions, il faut donc que leur nombre soit le même pour toutes les images.

Enfin, les images d'origine sont plus grandes que 224×224. Les réduire limite le calcul et la mémoire GPU.

### Embeddings Word2Vec

J'ai copié le code du sujet sans modification dans `text_utils.py`. Le script construit d'abord le vocabulaire de Flickr30k en découpant toutes les légendes sur les espaces. Il parcourt ensuite le fichier binaire Word2Vec de Google (des vecteurs de dimension 300) et ne garde que les mots présents dans ce vocabulaire. Le premier mot du fichier est toujours gardé, pour servir d'indice 0. Avec ces vecteurs, il crée une couche `nn.Embedding` et les deux dictionnaires `idx2word` et `word2idx`. La fonction `tokenize` transforme une légende en une liste de 20 indices, qui commence par 0 et est complétée par des 0. `untokenize` fait l'inverse.

![Sortie de text_utils.py](captures/text_utils_output.png)

Les légendes contiennent 23461 mots différents, mais seulement 20226 ont un vecteur dans Word2Vec. Le vocabulaire est construit avec un simple découpage sur les espaces : il garde donc la ponctuation, les majuscules et les fautes de frappe des légendes. Une partie de ces « mots » n'existe pas dans Word2Vec. Ils n'ont pas d'indice et `tokenize` les ignore.

## Exercice 2 : Extraction de caractéristiques et Transfer Learning

J'ai créé le script `model.py`. Pour retirer les deux dernières couches du ResNet50 (`avgpool` et `fc`), j'ai pris la liste de ses sous-modules jusqu'à `[:-2]` et je l'ai mise dans un `nn.Sequential`. Pour geler les poids, on met `requires_grad` à `False` sur chaque paramètre. PyTorch ne calcule alors plus leur gradient. J'ai aussi ajouté `import torch`, qui manquait.

```python
import torch
import torch.nn as nn
from torchvision import models

# 1. Chargement de ResNet50 pré-entraîné
resnet_pretrained = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

# 2. Suppression des deux dernières couches (AdaptiveAvgPool2d et Linear)
# On veut conserver les dimensions spatiales pour l'attention (pas un vecteur 1D global)
cnn_features = nn.Sequential(*list(resnet_pretrained.children())[:-2])

# 3. Gel des poids (Transfer Learning)
for param in cnn_features.parameters():
    param.requires_grad = False
```

Pour vérifier le gel et répondre à la question sur la forme de sortie, j'ai ajouté un bloc `if __name__ == "__main__":`. Il compte les paramètres et passe un tenseur aléatoire de forme `(32, 3, 224, 224)` dans `cnn_features`.

```python
if __name__ == "__main__":
    n_params = sum(p.numel() for p in cnn_features.parameters())
    n_trainable = sum(p.numel() for p in cnn_features.parameters() if p.requires_grad)
    print("Paramètres de cnn_features :", n_params)
    print("Paramètres entraînables    :", n_trainable)
    x = torch.randn(32, 3, 224, 224)
    out = cnn_features(x)
    print("Entrée :", x.shape)
    print("Sortie :", out.shape)
```

![Sortie de model.py](captures/model_output.png)

Au premier lancement, PyTorch a téléchargé les poids pré-entraînés (97,8 Mo). Il reste 23508032 paramètres dans `cnn_features` et aucun n'est entraînable : le gel a bien marché.

### Question 1 : Pourquoi geler les poids du ResNet ?

Raison matérielle : sans gel, il faudrait calculer et stocker les gradients des 23,5 millions de paramètres du ResNet, plus les états de l'optimiseur pour chacun (Adam garde deux valeurs par paramètre). La rétropropagation devrait aussi traverser les 50 couches et garder toutes leurs activations en mémoire. En gelant, le ResNet ne sert qu'en passe avant. L'entraînement est beaucoup plus rapide, prend moins de mémoire GPU et permet des batchs plus grands.

Raison algorithmique : le ResNet a déjà appris sur les 1,2 million d'images d'ImageNet à détecter des formes, des textures et des objets. Ces caractéristiques sont assez générales pour décrire les images de Flickr30k. Au début de l'entraînement, le LSTM et l'attention sont initialisés au hasard, donc les gradients qu'ils renvoient n'ont pas de sens. S'ils remontaient dans le ResNet, ils abîmeraient ces bons filtres. De plus, avec seulement 25426 images d'entraînement, réentraîner 23,5 millions de paramètres en plus ferait vite sur-apprendre le modèle. En gelant, on n'entraîne que la partie texte, qui a beaucoup moins de paramètres.

### Question 2 : Forme exacte de la sortie de cnn_features

Pour une entrée de forme `(32, 3, 224, 224)`, la sortie a la forme `(32, 2048, 7, 7)`, comme on le voit sur la capture. La taille du batch ne change pas. Le nombre de canaux vaut 2048, le nombre de filtres de la dernière couche du ResNet50 (`layer4`). Pour les dimensions spatiales, le ResNet divise la taille de l'image par 2 à cinq reprises (avec des strides de 2 et le max pooling), soit par 32 au total : 224 / 32 = 7. Chaque image est ainsi décrite par une grille de 7 × 7 = 49 régions, chacune représentée par un vecteur de 2048 valeurs. C'est sur ces 49 régions que l'attention va travailler.

## Exercice 3 : Module d'Attention et LSTM Personnalisé

### Module d'attention

J'ai ajouté le module d'attention dans `model.py`, à la suite du ResNet. L'état caché est d'abord recopié sur toute la grille 7×7. Je le concatène ensuite aux features avec `torch.cat` sur `dim=1`, la dimension des canaux, ce qui donne 2048 + hidden_dim canaux sur chaque case. La convolution 1×1 calcule un score par case. Le `F.softmax` sur les 49 scores aplatis les transforme en poids positifs dont la somme vaut 1. Enfin, je multiplie les features par ces poids et je fais la somme sur W (`dim=3`) puis sur H (`dim=2`) avec deux `torch.sum`. Il reste un vecteur de 2048 valeurs par image.

```python
import torch.nn.functional as F

class AttentionModule(nn.Module):
    def __init__(self, feature_dim, hidden_dim):
        super(AttentionModule, self).__init__()
        # Couche pour calculer le score d'attention
        self.attention_layer = nn.Conv2d(feature_dim + hidden_dim, 1, 1)

    def forward(self, features, hidden_state):
        # features shape: (batch_size, 2048, 7, 7)
        # hidden_state shape: (batch_size, hidden_dim)

        # On "étale" l'état caché sur la grille spatiale 7x7
        hidden_state_expanded = hidden_state.unsqueeze(2).unsqueeze(3).repeat(1, 1, features.size(2), features.size(3))
        
        # Concaténation des caractéristiques de l'image et de l'état du RNN (sur la dimension des canaux)
        concat_features = torch.cat((features, hidden_state_expanded), dim=1)
        
        # Calcul des scores (batch_size, 1, 7, 7) -> on retire la dimension de taille 1
        attention_scores = self.attention_layer(concat_features).squeeze(1)
        
        # Application du Softmax sur les 49 régions (7x7)
        attention_weights = F.softmax(attention_scores.view(attention_scores.size(0), -1), dim=1)
        attention_weights = attention_weights.view(attention_scores.size(0), 1, attention_scores.size(1), attention_scores.size(2))
        
        # Calcul du vecteur de contexte par somme pondérée sur les dimensions H et W (dim 2 et 3)
        context_vector = torch.sum(torch.sum(features * attention_weights, dim=3), dim=2)
        
        return context_vector, attention_weights
```

Les poids ont la forme `(batch_size, 1, 7, 7)`. Grâce au broadcasting, le même poids est donc appliqué aux 2048 canaux d'une case.

### Question 1 : Rôle du vecteur de contexte

Le `context_vector` est un résumé de la partie de l'image utile pour prédire le prochain mot : c'est la moyenne des 49 régions, pondérée par des poids d'attention qui dépendent de l'état caché du LSTM, donc de ce qui a déjà été écrit.

Dans un Seq2Seq de base, l'encodeur compresse toute l'entrée dans un seul vecteur de taille fixe, et le décodeur ne voit que ce vecteur pour générer toute la séquence. C'est un goulot d'étranglement : toute l'information doit tenir dans ce seul vecteur, une partie est perdue, et c'est encore plus vrai quand la séquence de sortie est longue. Ici, on aurait par exemple un seul vecteur global obtenu par l'`avgpool` du ResNet, identique pour tous les mots. Avec l'attention, le décodeur garde accès aux 49 régions et calcule un nouveau contexte à chaque pas de temps. Il peut regarder la personne quand il écrit « man », puis la zone du chien quand il écrit « dog ».

### LSTM avec attention

Pour la cellule LSTM, les portes d'entrée, d'oubli et de sortie utilisent une `sigmoid`. Elles donnent des coefficients entre 0 et 1, qui disent quelle part de l'information on laisse passer. Le candidat `g_t` utilise une `tanh`, car c'est une nouvelle valeur à écrire dans la mémoire, entre -1 et 1. La mémoire est mise à jour avec `c_t = f_t * c_t + i_t * g_t` : on oublie une partie de l'ancienne mémoire et on ajoute une partie du candidat. L'état caché vaut `h_t = o_t * tanh(c_t)`. La différence avec un LSTM classique, c'est qu'à chaque pas de temps, on recalcule le contexte d'attention à partir de `h_t` et on le met dans l'entrée des portes, avec le mot courant.

```python
import math

class LSTMWithAttention(nn.Module):
    def __init__(self, input_size, hidden_size, attention_module, attention_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.attention_module = attention_module

        # Dimensions d'entrée des portes : input(mot) + hidden_prev + context(attention)
        total_dim = input_size + hidden_size + attention_size
        
        self.lin_i = nn.Linear(total_dim, hidden_size) # Input gate
        self.lin_f = nn.Linear(total_dim, hidden_size) # Forget gate
        self.lin_c = nn.Linear(total_dim, hidden_size) # Cell gate (candidat)
        self.lin_o = nn.Linear(total_dim, hidden_size) # Output gate
        self.init_weights()

    def init_weights(self):
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def forward(self, x, features, init_states=None):
        # x : (batch_size, sequence_size, input_size)
        bs, seq_sz, _ = x.size()
        hidden_seq = []

        if init_states is None:
            h_t = torch.zeros(bs, self.hidden_size).to(x.device)
            c_t = torch.zeros(bs, self.hidden_size).to(x.device)
        else:
            h_t, c_t = init_states

        for t in range(seq_sz):
            x_t = x[:, t, :]
            
            # Calcul du vecteur d'attention contextuel
            att_t, _ = self.attention_module(features, h_t)
            
            # Concaténation de l'attention, du mot actuel, et de l'état caché précédent
            concat = torch.cat((att_t, x_t, h_t), dim=1)

            # Équations du LSTM
            i_t = torch.sigmoid(self.lin_i(concat))
            f_t = torch.sigmoid(self.lin_f(concat))
            g_t = torch.tanh(self.lin_c(concat))
            o_t = torch.sigmoid(self.lin_o(concat))
            
            # Mise à jour de l'état mémoire et de l'état caché
            c_t = f_t * c_t + i_t * g_t
            h_t = o_t * torch.tanh(c_t)

            hidden_seq.append(h_t.unsqueeze(1))

        hidden_seq = torch.cat(hidden_seq, dim=1)
        return hidden_seq, (h_t, c_t)
```

### Test des dimensions

Pour vérifier les dimensions, j'ai remplacé le bloc `if __name__ == "__main__":` de l'exercice 2 par un nouveau test. Je passe 32 images aléatoires dans le ResNet. J'envoie les features obtenues dans l'attention avec un état caché aléatoire de taille 512, puis je fais tourner le LSTM sur une séquence de 20 vecteurs de dimension 300, la taille des embeddings Word2Vec.

```python
if __name__ == "__main__":
    images = torch.randn(32, 3, 224, 224)
    features = cnn_features(images)
    print("Features :", features.shape)

    attention = AttentionModule(2048, 512)
    hidden_state = torch.randn(32, 512)
    context_vector, attention_weights = attention(features, hidden_state)
    print("Vecteur de contexte :", context_vector.shape)
    print("Poids d'attention   :", attention_weights.shape)
    print("Somme des poids (image 0) :", attention_weights[0].sum().item())

    lstm = LSTMWithAttention(300, 512, attention, 2048)
    x = torch.randn(32, 20, 300)
    hidden_seq, (h_t, c_t) = lstm(x, features)
    print("Entrée du LSTM :", x.shape)
    print("Sortie du LSTM :", hidden_seq.shape)
    print("h_t :", h_t.shape, "c_t :", c_t.shape)
```

![Test de l'attention et du LSTM](captures/attention_lstm_output.png)

Toutes les dimensions sont correctes. Le vecteur de contexte a la forme `[32, 2048]` : un vecteur par image, de la même taille qu'une région de la feature map. Les poids d'attention ont la forme `[32, 1, 7, 7]`, et leur somme vaut 1.0 pour une image, ce qui montre que le softmax est bien appliqué sur les 49 régions. Le LSTM renvoie un état caché de taille 512 pour chacun des 20 pas de temps (`[32, 20, 512]`), et les états finaux `h_t` et `c_t` ont la forme `[32, 512]`.

## Exercice 4 : Modèle Global et Boucle d'Entraînement

### Modèle complet

J'ai ajouté la classe `ImageCaptioningModel` dans `model.py`, après le LSTM. Le seul trou est la couche de sortie. Elle reçoit l'état caché du LSTM à chaque pas de temps et doit donner un score pour chaque mot du vocabulaire, d'où `nn.Linear(lstm_hidden_dim, vocab_size)`.

```python
class ImageCaptioningModel(nn.Module):
    def __init__(self, cnn_model, embedding_model, lstm_hidden_dim):
        super(ImageCaptioningModel, self).__init__()
        # Extrait le backbone de ResNet
        self.cnn = nn.Sequential(*list(cnn_model.children())[:-2])
        self.attention = AttentionModule(feature_dim=2048, hidden_dim=lstm_hidden_dim)
        self.embeddings = embedding_model
        vocab_size = embedding_model.weight.shape[0]

        # L'entrée du LSTM est la dimension de l'embedding word2vec (ex: 300)
        emb_dim = embedding_model.weight.shape[1]
        self.lstm = LSTMWithAttention(emb_dim, lstm_hidden_dim, self.attention, 2048)
        
        # Couche de projection finale pour prédire le mot dans le vocabulaire
        # Entrée: LSTM hidden_dim -> Sortie: vocab_size
        self.fc_out = nn.Linear(lstm_hidden_dim, vocab_size)

    def forward(self, images, captions):
        cnn_features = self.cnn(images)
        emb = self.embeddings(captions)
        lstm_outputs, (hidden_state, _) = self.lstm(emb, cnn_features)
        
        output = self.fc_out(lstm_outputs)
        return output
```

La sortie a donc la forme `(batch_size, 19, 20226)` : un score pour chacun des 20226 mots du vocabulaire, à chacune des 19 positions.

### Boucle d'entraînement

J'ai écrit `train.py` à partir du code du sujet. Dans la partie « Initialisation », j'ai remplacé les lignes en commentaire par le vrai code, avec les hyperparamètres suggérés (Adam, lr = 0.001, StepLR avec step_size=5 et gamma=0.1) et un état caché de taille 512. J'ai aussi ajouté en haut les imports des trois fichiers précédents. Je passe au modèle `resnet_pretrained`, qui est déjà gelé. Le `nn.Sequential` de l'exercice 2 réutilise les mêmes couches que le ResNet, donc le `requires_grad = False` fait sur `cnn_features` s'applique aussi à `resnet_pretrained`.

Dans la boucle, j'ai rempli les trous avec les quatre appels habituels : `zero_grad` pour remettre les gradients à zéro avant chaque batch, `backward` pour les calculer, `optimizer.step` pour mettre à jour les poids, puis `scheduler.step` une fois par époque pour faire avancer le planificateur. J'ai ajouté `writer.close()` à la fin pour être sûr que les dernières valeurs soient bien écrites dans le fichier TensorBoard.

```python
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from dataset import train_loader, test_loader
from text_utils import pretrained_embeddings, idx2word, word2idx, tokenize, untokenize
from model import resnet_pretrained, ImageCaptioningModel

# --- Initialisation ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ImageCaptioningModel(resnet_pretrained, pretrained_embeddings, 512).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss(ignore_index=0)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
writer = SummaryWriter("runs/captioning")

num_epochs = 15

for epoch in range(num_epochs):
    model.train()
    total_loss = 0

    for i, (images, captions) in enumerate(train_loader):
        optimizer.zero_grad(set_to_none=True)
        images = images.to(device)
        
        # Tokenisation manuelle du batch (simplifiée)
        caps = torch.LongTensor([tokenize(x, word2idx) for x in captions[0]]).to(device)
        
        # On fournit toutes les séquences sauf le dernier mot en entrée
        outputs = model(images, caps[:, :-1])
        
        # On s'attend à prédire la séquence décalée d'un cran (captions[:, 1:])
        # Reshape pour la Loss : (batch_size * seq_len, vocab_size)
        loss = criterion(outputs.reshape(-1, outputs.shape[-1]), caps[:, 1:].reshape(-1))
        
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        
        if (i + 1) % 10 == 0:
            writer.add_scalar('Loss/Train_Step', total_loss / 10, epoch * len(train_loader) + i)
            total_loss = 0

    # --- Évaluation et Génération ---
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for images, captions in test_loader:
            images = images.to(device)
            caps = torch.LongTensor([tokenize(x, word2idx) for x in captions[0]]).to(device)
            
            outputs = model(images, caps[:, :-1])
            loss = criterion(outputs.reshape(-1, outputs.shape[-1]), caps[:, 1:].reshape(-1))
            val_loss += loss.item()

            # --- Visualisation d'une prédiction ---
            predictions = outputs[-1].argmax(dim=-1)
            pred_text = " ".join(untokenize(predictions.cpu().numpy(), idx2word))
            true_text = " ".join(untokenize(caps[-1][1:].cpu().numpy(), idx2word))
            
    print(f"Epoch {epoch + 1}")
    print(f"Prediction : {pred_text}")
    print(f"Target     : {true_text}")
    
    writer.add_scalar('Loss/Validation', val_loss / len(test_loader), epoch)
    
    scheduler.step()
    writer.add_scalar('LR', scheduler.get_last_lr()[0], epoch)

writer.close()
```

### Question 1 : Lancement de l'entraînement sur Slurm

J'ai lancé l'entraînement complet (15 époques sur les 25426 images d'entraînement) avec ce script sbatch :

```bash
#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --account=csc_8607
#SBATCH --qos=normal
#SBATCH -J captioning
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

source ~/miniforge3/etc/profile.d/conda.sh
conda activate deeplearning

echo "Job $SLURM_JOB_ID sur $SLURM_NODELIST"
nvidia-smi

python -u train.py
```

Le job s'est terminé sans erreur (le fichier `.err` est vide). Voici le fichier de sortie, sur deux captures :

![Log de l'entraînement, époques 1 à 10](captures/train_log_1.png)

![Log de l'entraînement, époques 11 à 15](captures/train_log_2.png)

À chaque époque, le script affiche la prédiction pour la dernière image du dernier batch de test. Comme le `test_loader` ne mélange pas les données, c'est toujours la même image, ce qui permet de comparer les époques. La légende cible est coupée après « you can only », car `tokenize` limite les légendes à 20 indices.

J'ai ensuite récupéré le dossier `runs/` et ouvert TensorBoard, avec le smoothing à 0. Pour `Loss/Validation` et `LR`, le step 0 correspond à l'époque 1. Pour `Loss/Train_Step`, l'axe compte les batchs : il y a 795 batchs par époque (25426 / 32, arrondi à l'entier supérieur), donc l'époque 6 commence au step 3975. D'après TensorBoard, l'entraînement complet a pris environ 20 minutes.

![Loss d'entraînement par batch](captures/tb_train_loss.png)

![Loss de validation par époque](captures/tb_val_loss.png)

![Learning rate (échelle log)](captures/tb_lr.png)

Pour la courbe du LR, j'ai mis l'axe Y en échelle log, sinon les petites valeurs sont toutes collées à 0. Le LR est enregistré après `scheduler.step()`, donc la valeur au step `e` est celle qui servira à l'époque suivante. Le LR vaut 0.001 pendant les époques 1 à 5, 1e-4 pendant les époques 6 à 10 et 1e-5 pendant les époques 11 à 15. Le dernier point à 1e-6 n'a servi à rien, puisque l'entraînement s'arrête après l'époque 15.

### Question 2 : Évolution des légendes entre l'époque 1 et l'époque 10

Il faut d'abord noter que ces prédictions sont faites avec la vraie légende en entrée : à chaque position, le modèle reçoit les vrais mots précédents et prédit seulement le mot suivant (teacher forcing). Ce n'est pas une phrase générée librement, mais ça montre bien ce que le modèle a appris.

À l'époque 1, la prédiction est « two men are sitting in in the in with men in in man in other man in on be ». Le début ressemble à une phrase, mais ce sont surtout des mots très courants dans les légendes (« two », « men », « are », « in », « the »). Le modèle ne parle pas de plongée alors que l'image montre des plongeurs dans une piscine, et il répète beaucoup « in ».

À l'époque 10, la prédiction est « two scuba in sitting underwater underwater scuba pool with whom in in man in other is is can be ». Le vocabulaire est beaucoup plus lié à l'image : « scuba », « underwater », « pool ». Le modèle utilise donc mieux l'information visuelle. Par contre, la syntaxe reste mauvaise : « two scuba in sitting » n'est pas correct, il y a des répétitions (« underwater underwater », « is is »), et la fin de la phrase, plus longue et inhabituelle, est toujours mal prédite. Le modèle met aussi « two » au lieu de « four », sans doute parce que « two » est beaucoup plus fréquent en début de légende.

La légende s'améliore donc, mais surtout pendant les 5 premières époques. À partir de l'époque 5, la prédiction ne change presque plus : celle de l'époque 15 est identique à celle de l'époque 11, et presque identique à celle de l'époque 10. Ça correspond à la courbe de validation, qui atteint son minimum (environ 4,19) au step 3, donc à l'époque 4, puis remonte un peu jusqu'à 4,2507 à la fin.

### Question 3 : Impact du planificateur StepLR

On voit bien l'effet du StepLR sur la loss d'entraînement. Au début de l'époque 6 (step 3975), quand le LR passe de 0.001 à 1e-4, la loss chute d'un coup d'environ 3,2 à environ 2,8. Ensuite, elle ne baisse presque plus et finit à 2,5145. Le passage à 1e-5 à l'époque 11 ne se voit presque pas.

Sur la loss de validation, le modèle commence à sur-apprendre après l'époque 4 : la loss d'entraînement continue de baisser alors que la validation remonte un peu. On voit aussi sur la courbe d'entraînement une petite marche au début de chaque époque. Le modèle revoit les mêmes images avec la même légende (on prend toujours `captions[0]`), et il commence à les apprendre par cœur. Après la baisse du LR, la validation ne remonte que très lentement.

Si on gardait lr = 0.001 jusqu'à la fin, les pas resteraient grands même près du minimum. Les poids oscilleraient autour du minimum sans arriver à s'y poser, et la loss resterait plus bruitée. De plus, avec des grands pas, le modèle continuerait d'apprendre par cœur les légendes d'entraînement au même rythme : la loss d'entraînement baisserait encore, mais la loss de validation remonterait plus vite. Réduire le LR permet d'affiner les poids autour d'un bon minimum et de stabiliser le modèle en fin d'entraînement.

C'est encore plus important avec Adam. Adam divise chaque mise à jour par la racine de la moyenne des gradients au carré (la partie RMSProp). La taille du pas est donc à peu près égale au lr, même quand les gradients deviennent petits en fin d'entraînement. Avec une SGD simple, les pas diminuent naturellement près du minimum, parce que le gradient diminue. Avec Adam, ce n'est pas le cas, et le momentum accumule en plus les gradients passés, ce qui peut faire dépasser le minimum. Le seul moyen de faire des pas plus petits à la fin est donc de baisser le lr nous-mêmes, et c'est ce que fait le StepLR.
