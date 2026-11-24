# TP6 : Accélérer un ResNet

## Exercice 0 : Mise en place

J'ai créé le dossier `TP6/logs` sur le cluster, activé l'environnement `deeplearning` et installé `torchao==0.18.0`. J'ai ensuite créé `tp6_env.sh`, `check_env.py` et `ex0.sh`. Comme `check_env.py` importe `common.py`, j'ai aussi envoyé ce fichier dès cette étape.

J'ai soumis le script avec `sbatch ex0.sh`, puis affiché le journal une fois le job terminé :

![Sortie de check_env.py](captures/ex0_check_env.png)

### Question 1 : Sortie de check_env.py

Le job a tourné sur `arcadia-slurm-node-2`. Le GPU est une NVIDIA H100 NVL avec 95 321 Mio de mémoire au total (94 795 Mio libres), et le bf16 est supporté. J'ai 4 CPU alloués, avec les drapeaux `avx512f`, `avx512_vnni` et `avx512_bf16`. Il n'y a pas d'AMX : `amx_bf16` et `amx_int8` sont absents.

Côté versions, j'ai Python 3.10.21, torch 2.11.0+cu128 (CUDA 12.8), torchvision 0.26.0+cu128 et torchao 0.18.0. Les données sont bien accessibles : 12 894 images d'entraînement et 500 de validation, pour `raw` comme pour la copie locale `small`.

`nvidia-smi -L` montre une H100 NVL entière et pas une instance MIG, donc j'ai 95 Go de mémoire au lieu des 12 Go d'un MIG 1g.12gb.

### Question 2 : Conséquence de 4 CPU pour un septième de H100

Avec 4 CPU, on a au plus 3 workers pour le DataLoader, le dernier cœur servant au processus principal qui lance les calculs sur le GPU. Chaque image doit être lue, décodée puis transformée sur le CPU avant d'aller sur le GPU, et le GPU calcule un pas de ResNet-50 plus vite que 3 cœurs ne préparent 64 images. Je m'attends donc à ce que le chargement des données soit le goulot : le GPU va attendre les batchs, et le débit avec de vraies images sera plus faible qu'avec des données synthétiques. Comme j'ai une H100 entière pour les mêmes 4 CPU, ça devrait être encore plus marqué.

## Exercice 1 : Mesure de référence

### Le module commun

Dans `common.py`, j'ai complété les paramètres du DataLoader. `num_workers` et `pin_memory` reprennent les arguments de la fonction. `persistent_workers` vaut `num_workers > 0`, car on ne peut garder les workers vivants entre deux époques que s'il y en a :

```python
def make_loader(dataset, batch_size=64, num_workers=3, pin_memory=True,
                train=True, seed=0, sampler=None):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        drop_last=train,  # batchs de taille fixe : pas de recompilation, pas de BatchNorm sur 1 image
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
        worker_init_fn=seed_worker,
        generator=g,
    )
```

Pour `benchmark`, j'ai appliqué les trois règles du cours. On fait `n_warmup` pas de chauffe, puis on synchronise pour partir d'une file GPU vide. Ensuite on synchronise après chaque pas chronométré, pour mesurer la fin réelle du calcul :

```python
def benchmark(step, device, n_warmup=10, n_iter=30):
    """Durées (en s) de n_iter appels à step(), mesurées après n_warmup appels de chauffe."""
    for _ in range(n_warmup):
        step()
    synchronize(device)
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        step()
        synchronize(device)  # attendre la fin des noyaux lancés par step()
        times.append(time.perf_counter() - t0)
    return times
```

### Le script de mesure

Dans `bench.py`, j'ai mis `non_blocking=True` pour la copie des images vers le GPU. Avec la mémoire épinglée, la copie peut alors se faire pendant que le GPU calcule :

```python
def batch_source(args, batch_size, device):
    """Renvoie (next_batch, loader) : next_batch() fournit le prochain batch sur le device."""
    mf = torch.channels_last if args.channels_last else torch.contiguous_format
    if args.data == "synthetic":
        x = torch.randn(batch_size, 3, args.image_size, args.image_size, device=device)
        x = x.contiguous(memory_format=mf)
        y = torch.randint(0, 10, (batch_size,), device=device)
        return (lambda: (x, y)), None

    dataset = make_dataset(args.data, "train")
    loader = make_loader(dataset, batch_size, args.workers,
                         pin_memory=not args.no_pin, seed=args.seed)

    def forever():  # on reboucle sur le DataLoader sans stocker les batchs
        while True:
            yield from loader

    it = forever()

    def next_batch():
        x, y = next(it)
        x = x.to(device, non_blocking=True, memory_format=mf)
        y = y.to(device, non_blocking=True)
        return x, y

    return next_batch, loader
```

Dans `run`, le débit d'une répétition est la taille du batch divisée par la médiane des durées d'un pas. La médiane est moins sensible qu'une moyenne à un pas ralenti par hasard :

```python
def run(args, device):
    step = setup(args, device)
    next_batch, loader = batch_source(args, args.batch_size, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    compile_s = float("nan")
    if args.compile:  # la 1re itération déclenche la compilation : on la chronomètre à part
        t0 = time.perf_counter()
        step(*next_batch())
        synchronize(device)
        compile_s = time.perf_counter() - t0

    rates = []
    for r in range(args.repeat):
        times = benchmark(lambda: step(*next_batch()), device,
                          n_warmup=args.warmup if r == 0 else 2,
                          n_iter=args.steps)
        rates.append(args.batch_size / median(times))

    epoch_s = float("nan")
    if args.epoch and loader is not None:
        mf = torch.channels_last if args.channels_last else torch.contiguous_format
        synchronize(device)
        t0 = time.perf_counter()
        for x, y in loader:
            step(x.to(device, non_blocking=True, memory_format=mf),
                 y.to(device, non_blocking=True))
        synchronize(device)
        epoch_s = time.perf_counter() - t0

    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
    return {
        "tag": args.tag, "materiel": device_name(device), "arch": args.arch,
        "precision": args.precision, "channels_last": args.channels_last,
        "compile": args.compile, "donnees": args.data,
        "workers": args.workers if args.data != "synthetic" else "",
        "pin_memory": (not args.no_pin) if args.data != "synthetic" else "",
        "batch": args.batch_size,
        "img_s": round(median(rates), 1), "img_s_min": round(min(rates), 1),
        "img_s_max": round(max(rates), 1), "pic_memoire_go": round(peak, 2),
        "compilation_s": round(compile_s, 1), "epoque_s": round(epoch_s, 1),
    }
```

Dans `async_demo`, le trou est la synchronisation entre les deux chronos. `t_cpu` est pris juste après l'appel, `t_gpu` après `synchronize` :

```python
def async_demo(args, device):
    """Un même pas chronométré deux fois : au retour de l'appel côté CPU, puis après synchronisation."""
    step = setup(args, device)
    next_batch, _ = batch_source(args, args.batch_size, device)
    for _ in range(3):  # chauffe
        step(*next_batch())
    x, y = next_batch()
    synchronize(device)  # file d'attente du GPU vide au départ
    t0 = time.perf_counter()
    step(x, y)
    t_cpu = time.perf_counter() - t0  # le CPU a fini de LANCER les noyaux
    synchronize(device)
    t_gpu = time.perf_counter() - t0  # le GPU a fini de les EXÉCUTER
    return t_cpu, t_gpu
```

### Les mesures

J'ai soumis `ex1.sh` :

![Sortie de ex1.sh](captures/ex1_bench.png)

### Question 1 : Débit, mémoire et temps d'époque

| Mesure | Données | Débit (img/s) | Pic mémoire (Go) | Époque (s) |
|---|---|---|---|---|
| ref-synth | synthétiques | 724,1 | 5,93 | |
| ref-raw | JPEG d'origine, 3 workers | 716,6 | 5,93 | 18,4 |

Les trois répétitions sont très proches : de 723,5 à 727,0 img/s pour `ref-synth`, et de 716,5 à 716,7 img/s pour `ref-raw`.

### Question 2 : Estimation du pic mémoire

Avec la méthode du cours, en fp32 (4 octets par valeur), les poids prennent 23,5 M × 4 = 94 Mo et les gradients aussi 94 Mo. AdamW garde deux moments par paramètre, soit 2 × 94 = 188 Mo. Les activations prennent 64 × 84 = 5 376 Mo pour un batch de 64.

Au total, ça fait 94 + 94 + 188 + 5 376 = 5 752 Mo, soit environ 5,75 Go. La mesure donne 5,93 Go, donc l'estimation est assez bonne : il manque environ 0,18 Go (3 %). L'estimation ne compte pas tout. Il y a le batch d'entrée lui-même (64 × 3 × 224 × 224 × 4 octets, soit environ 38 Mo), les tampons temporaires pendant le backward (gradients des activations), l'espace de travail de cuDNN pour les convolutions, et l'arrondi des blocs par l'allocateur de PyTorch.

### Question 3 : Ce que montre ref-async

Le même pas d'entraînement donne 12,7 ms au retour de l'appel, mais 86,5 ms une fois le GPU synchronisé. Le GPU travaille de façon asynchrone : l'appel Python rend la main dès que le CPU a mis les noyaux dans la file du GPU, pas quand ils ont fini de s'exécuter. Sans `torch.cuda.synchronize()`, on mesure donc seulement le temps de lancement. Ici, on croirait faire 64 / 0,0127 ≈ 5 040 img/s au lieu de 64 / 0,0865 ≈ 740 img/s, soit presque 7 fois trop. En plus, le temps non compté se reporte sur l'opération suivante qui attend le GPU (un `.item()` par exemple), donc la mesure est fausse dans les deux sens.

### Question 4 : Batch maximal en fp32

Le batch maximal trouvé est 1 128 (la recherche est précise à 8 près), alors que le cours annonçait de l'ordre de 120. L'écart vient du matériel. Le cours raisonnait sur un MIG 1g.12gb avec environ 12 Go, alors que j'ai eu une H100 entière avec 95 321 Mio, soit environ 100 Go. Avec la mesure de la question 2, une image coûte environ (5,93 - 0,38) / 64 ≈ 0,087 Go. On peut donc en mettre environ (100 - 0,38) / 0,087 ≈ 1 150, ce qui est proche des 1 128 trouvés. La mémoire est environ 8 fois plus grande que sur le MIG, et le batch maximal est environ 9 fois plus grand. Le raisonnement du cours reste donc valable, c'est seulement la taille de la mémoire qui change.

### Question 5 : ref-raw comparé à ref-synth

Avec les vraies images, le débit est de 716,6 img/s contre 724,1 img/s en synthétique, soit 99 % du débit synthétique. Contrairement à ce que j'attendais à l'exercice 0, les 3 workers arrivent à suivre. En fp32, un pas prend environ 88 ms sur le GPU, et c'est assez long pour que les workers préparent le batch suivant pendant ce temps. Chaque worker fournit donc au moins 716,6 / 3 ≈ 240 img/s. Le temps d'époque va dans le même sens : 201 pas × 64 images / 18,4 s ≈ 700 img/s. Pour l'instant, c'est le calcul en fp32 qui limite, pas le chargement. Mais la marge est faible : dès qu'on accélérera le GPU (TF32, bf16, compile), le chargement risque de devenir le goulot.

## Exercice 2 : Chargement des données et profilage

### Le script de profilage

Dans `profile_run.py`, j'ai ajouté `ProfilerActivity.CUDA` pour enregistrer aussi les noyaux GPU. Le planning suit l'énoncé : on ignore 1 itération (`wait=1`), on chauffe sur 2 (`warmup=2`) et on enregistre les 5 suivantes (`active=5`). `prof.step()` à la fin de chaque itération fait avancer ce planning :

```python
def main():
    args = parse_args()
    seed_everything(0)
    set_fp32_mode(tf32=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    amp = torch.bfloat16 if args.precision == "bf16" else None
    step = make_train_step(model, opt, nn.CrossEntropyLoss(), amp)
    loader = make_loader(make_dataset(args.data, "train"), args.batch_size, args.workers)

    os.makedirs("traces", exist_ok=True)
    sort_key = "cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"

    def on_ready(p):
        print(p.key_averages().table(sort_by=sort_key, row_limit=12), flush=True)
        p.export_chrome_trace(f"traces/{args.tag}.json")  # à ouvrir dans ui.perfetto.dev

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities,
                 schedule=schedule(wait=1, warmup=2, active=5, repeat=1),
                 on_trace_ready=on_ready, record_shapes=True) as prof:
        for i, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            step(x, y)
            prof.step()  # signale au profiler la fin d'une itération
            if i + 1 == 8:
                break
```

### Les mesures

J'ai soumis `ex2.sh`. Voici les débits obtenus :

![Débits de ex2.sh](captures/ex2_bench.png)

Puis les tableaux du profiler pour `raw-w3` et `small-w3` :

![Profiler raw-w3](captures/ex2_profile_raw.png)

![Profiler small-w3](captures/ex2_profile_small.png)

Dans les deux cas, les noyaux qui prennent le plus de temps GPU sont ceux des convolutions. Le backward des convolutions (`aten::convolution_backward`) représente à lui seul environ 245 ms de temps CUDA, soit 43 à 45 % du total.

### Question 1 : Tableau des débits

| Mesure | Données | Workers | pin_memory | Débit (img/s) | min | max |
|---|---|---|---|---|---|---|
| raw-w0 | raw | 0 | oui | 193,0 | 182,4 | 203,7 |
| raw-w1 | raw | 1 | oui | 305,1 | 265,6 | 344,5 |
| raw-w2 | raw | 2 | oui | 623,7 | 542,2 | 705,3 |
| raw-w3 | raw | 3 | oui | 719,0 | 716,8 | 721,1 |
| raw-w3-nopin | raw | 3 | non | 619,5 | 616,8 | 622,1 |
| small-w0 | small | 0 | oui | 270,2 | 269,9 | 270,5 |
| small-w3 | small | 3 | oui | 718,3 | 717,3 | 719,3 |

### Question 2 : Évolution avec le nombre de workers

Le débit augmente nettement avec le nombre de workers : 193,0 img/s sans worker, 305,1 avec 1, 623,7 avec 2 et 719,0 avec 3. À 3 workers, on retrouve presque le débit synthétique (724,1 img/s) : le chargement n'est plus le facteur limitant, c'est le GPU qui l'est. Avec 1 et 2 workers, l'écart entre min et max est grand (de 542,2 à 705,3 img/s pour 2 workers). Le chargement limite encore, et il dépend du CPU, qui est partagé avec d'autres jobs.

On ne peut pas dépasser 3 workers utiles avec `--cpus-per-task=4`, parce que chaque worker est un processus qui occupe un cœur pour décoder les images. Le processus principal a aussi besoin d'un cœur pour lancer les calculs sur le GPU et copier les batchs. Avec 4 workers ou plus, ils se partageraient les 4 cœurs avec le processus principal, et on ne gagnerait rien. On risquerait même de ralentir le lancement des noyaux.

### Question 3 : Effet de pin_memory

Sans `pin_memory`, le débit tombe de 719,0 à 619,5 img/s, soit environ 14 % de moins. `pin_memory` place les batchs dans une mémoire « épinglée » (page-locked) côté CPU, que le système ne peut pas déplacer. Le GPU peut alors la lire directement par DMA, et la copie vers le GPU avec `non_blocking=True` devient vraiment asynchrone. Sans elle, CUDA doit d'abord recopier les données dans un tampon épinglé, et la copie bloque le processus principal pendant ce temps.

### Question 4 : Pourquoi small se charge plus vite

Les images `small` ont été redimensionnées une fois pour toutes à 256 pixels de côté court. Les JPEG sont donc plus petits, il y a moins de pixels à décoder et le recadrage travaille sur une image plus petite. Le gain est net sans worker : 270,2 img/s pour `small` contre 193,0 pour `raw`.

Le modèle voit presque les mêmes images, puisque dans les deux cas on finit à 224 × 224 après le `RandomResizedCrop` (ou `Resize(256)` puis `CenterCrop(224)` pour la validation). La seule différence est qu'avec `small`, l'image a été réduite une première fois avant le recadrage. Le recadrage aléatoire part donc d'une image un peu moins détaillée, surtout quand il zoome sur une petite zone.

### Question 5 : Temps de décodage d'une image

Avec 0 worker, on a 1/D_w0 ≈ t_d + 1/D_synth, donc t_d ≈ 1/D_w0 - 1/D_synth, avec D_synth = 724,1 img/s (ref-synth).

Pour `raw` : t_d ≈ 1/193,0 - 1/724,1 = 5,18 ms - 1,38 ms ≈ 3,8 ms par image. Un worker peut donc fournir environ 1 / 0,0038 ≈ 263 img/s.

Pour `small` : t_d ≈ 1/270,2 - 1/724,1 = 3,70 ms - 1,38 ms ≈ 2,3 ms par image, soit environ 431 img/s par worker.

Avec 3 workers, on peut donc fournir environ 3 × 263 ≈ 790 img/s avec `raw` et 3 × 431 ≈ 1 290 img/s avec `small`. Dès que le GPU dépasse ces débits, 3 workers ne suffiront plus. En fp32, le GPU fait 724 img/s, juste en dessous de la limite `raw`, ce qui explique que `raw-w3` et `small-w3` donnent le même débit. Les mesures à 1 et 2 workers (305,1 et 623,7 img/s) sont un peu au-dessus de 263 et 526. L'estimation reste grossière, parce qu'avec des workers le processus principal ne fait plus le décodage et peut faire autre chose en parallèle.

### Question 6 : Lecture des traces

J'ai rapatrié `traces/raw-w3.json` et `traces/small-w3.json` avec `scp`, puis je les ai ouvertes dans ui.perfetto.dev. En haut, on voit le thread Python principal avec les 5 pas enregistrés (`ProfilerStep#3` à `ProfilerStep#7`) et le thread du backward (`pt_autograd_0`). En bas, on voit les flux du GPU, dont `stream 7` qui porte les noyaux de calcul.

Trace `raw-w3` :

![Trace raw-w3 dans Perfetto](captures/trace_raw_w3.png)

Trace `small-w3` :

![Trace small-w3 dans Perfetto](captures/trace_small_w3.png)

Les deux traces ont le même profil : elles sont limitées par le calcul. La ligne `stream 7` est remplie de noyaux presque sans trous du début à la fin, donc le GPU ne s'arrête pas pour attendre. Côté CPU, le thread principal a fini de lancer le dernier pas vers 420 ms dans la trace `raw` (vers 460 ms pour `small`), puis il passe le reste du temps dans un long `cudaDeviceSynchronize` (en orange) à attendre que le GPU termine. Le CPU est donc en avance sur le GPU. Ce n'est pas un profil limité par le lancement, sinon on verrait des trous sur le GPU entre les petits noyaux. Ce n'est pas non plus un profil limité par les données : les événements `enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__` sont si courts qu'on ne les voit pas à cette échelle, parce que les 3 workers ont toujours un batch prêt. Les copies `Memcpy HtoD` sont elles aussi très courtes sur `stream 7`. Les traces `raw` et `small` se ressemblent beaucoup, comme les débits (719,0 et 718,3 img/s).

### Question 7 : Fraction du débit synthétique

La meilleure configuration de chargement est `raw-w3` avec 719,0 img/s (`small-w3` est pratiquement au même niveau avec 718,3 img/s). Cela fait 719,0 / 724,1 ≈ 99 % du débit synthétique. En fp32, le chargement ne coûte donc presque plus rien avec 3 workers et `pin_memory`.

## Exercice 3 : Précision mixte, channels_last et torch.compile

### Compléter setup

J'ai complété les trois trous de `setup` dans `bench.py`. Le format mémoire est `torch.channels_last` (disposition NHWC), le type de la précision mixte est `torch.bfloat16`, et la compilation se fait avec `torch.compile` :

```python
def setup(args, device):
    """Construit le modèle et la fonction d'un pas d'entraînement selon la configuration."""
    seed_everything(args.seed)
    set_fp32_mode(tf32=(args.precision == "tf32"))
    model = build_model(args.arch).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else None
    fwd = torch.compile(model) if args.compile else model
    return make_train_step(fwd, opt, nn.CrossEntropyLoss(), amp_dtype)
```

### Les mesures

J'ai soumis `ex3.sh` :

![Sortie de ex3.sh](captures/ex3_bench.png)

Au milieu du journal, il y a un message de gcc (`warning: '_POSIX_C_SOURCE' redefined`). Ce n'est qu'un avertissement, affiché quand Triton compile un petit fichier C à la première compilation. Il n'empêche pas la mesure.

### Question 1 : Tableau des mesures

| Configuration | Données | Débit (img/s) | min | max | Pic mémoire (Go) | Compilation (s) |
|---|---|---|---|---|---|---|
| fp32 | synthétiques | 730,4 | 727,2 | 736,7 | 5,93 | |
| tf32 | synthétiques | 1 661,4 | 1 648,0 | 1 685,2 | 5,92 | |
| bf16 | synthétiques | 1 983,3 | 1 983,0 | 1 983,9 | 3,29 | |
| bf16-cl | synthétiques | 3 397,9 | 3 289,5 | 3 408,1 | 3,29 | |
| bf16-cl-compile | synthétiques | 4 251,3 | 4 008,0 | 4 293,8 | 3,18 | 34,3 |
| bf16-cl | raw, 1 worker | 317,6 | 303,7 | 334,0 | 3,29 | |
| bf16-cl-compile | raw, 1 worker | 323,1 | 299,7 | 335,7 | 3,19 | 3,4 |
| bf16-cl | raw, 3 workers | 2 962,4 | 1 872,9 | 3 263,6 | 3,29 | |
| bf16-cl-compile | raw, 3 workers | 2 033,5 | 1 737,0 | 2 708,2 | 3,19 | 4,3 |
| bf16-cl | small, 1 worker | 489,7 | 483,2 | 492,4 | 3,29 | |
| bf16-cl-compile | small, 1 worker | 491,0 | 490,1 | 497,4 | 3,19 | 4,2 |
| bf16-cl | small, 3 workers | 2 051,1 | 2 002,2 | 3 241,2 | 3,29 | |
| bf16-cl-compile | small, 3 workers | 4 225,3 | 2 304,2 | 4 244,3 | 3,19 | 3,5 |

### Question 2 : fp32-synthetic comparé à ref-synth

`fp32-synthetic` donne 730,4 img/s et `ref-synth` 724,1 img/s, pour la même configuration. L'écart relatif est de (730,4 - 724,1) / 724,1 ≈ 0,9 %. Mes mesures sont donc reproductibles à environ 1 % près. Un écart de cet ordre entre deux configurations ne veut rien dire, mais les gains de cet exercice sont beaucoup plus grands (facteur 1,2 à 2,3 par étape), donc ils sont bien réels.

### Question 3 : Gain de chaque étape en synthétique

| Étape | Débit avant → après (img/s) | Facteur |
|---|---|---|
| fp32 → TF32 | 730,4 → 1 661,4 | × 2,27 |
| TF32 → bf16 | 1 661,4 → 1 983,3 | × 1,19 |
| bf16 → bf16 + channels_last | 1 983,3 → 3 397,9 | × 1,71 |
| + compile | 3 397,9 → 4 251,3 | × 1,25 |
| total fp32 → bf16-cl-compile | 730,4 → 4 251,3 | × 5,82 |

TF32 donne le plus gros gain, parce que les convolutions et les produits matriciels passent sur les Tensor Cores au lieu des cœurs fp32 classiques. On garde l'exposant du fp32, mais avec une mantisse réduite à 10 bits, ce qui suffit pour l'entraînement.

Le bf16 n'apporte que × 1,19 de plus. Les Tensor Cores sont deux fois plus rapides en bf16 qu'en TF32, et le trafic mémoire est divisé par deux, comme on le voit sur le pic mémoire qui passe de 5,92 à 3,29 Go. Mais en format NCHW, cuDNN doit transposer les tenseurs en NHWC avant les noyaux Tensor Core, et ces transpositions coûtent du temps et de la mémoire.

C'est pour ça que `channels_last` donne ensuite × 1,71 : les tenseurs sont déjà en NHWC, le format préféré des Tensor Cores, et les transpositions disparaissent. Le pic mémoire ne change pas (3,29 Go), puisqu'on stocke les mêmes valeurs dans un autre ordre.

Enfin, `torch.compile` donne × 1,25 grâce à la fusion. Les opérations élément par élément (BatchNorm, ReLU, additions des blocs résiduels) sont regroupées dans un même noyau. On relit moins souvent les activations en mémoire et on lance moins de noyaux. Le pic mémoire baisse un peu (3,18 Go), parce que moins de tenseurs intermédiaires sont gardés.

### Question 4 : Synthétique, raw et small avec 1 et 3 workers

Avec 1 worker, l'estimation de l'exercice 2 marche bien. J'avais prévu environ 263 img/s pour `raw` et 431 img/s pour `small`, et je mesure 317,6 et 489,7 img/s sans compile. C'est 10 fois moins que le débit synthétique (3 397,9 img/s) : le goulot est clairement le chargement. `compile` ne rapporte presque rien : 323,1 contre 317,6 img/s en `raw`, et 491,0 contre 489,7 en `small`. C'est la loi d'Amdahl : `compile` n'accélère que la partie GPU d'un pas. Avec 1 worker en `raw`, un batch met environ 64 / 317,6 ≈ 200 ms à arriver, alors que le calcul GPU prend environ 64 / 3 397,9 ≈ 19 ms. Le GPU ne représente qu'environ 10 % du temps, donc l'accélérer de 25 % ne fait gagner que 2 % au total. La dispersion à 1 worker vient du CPU : de 299,7 à 335,7 img/s en `raw`, soit plus de 10 % d'écart. Le décodage dépend du CPU, partagé avec les autres jobs du nœud, et de la taille des JPEG, alors que le temps GPU est très stable.

Avec 3 workers, l'estimation prévoyait au plus 3 × 263 ≈ 790 img/s pour `raw` et 3 × 431 ≈ 1 290 img/s pour `small`, donc un goulot sur le chargement dans tous les cas. Pourtant les médianes sont beaucoup plus hautes (2 962,4 img/s pour `bf16-cl-raw-w3`, 4 225,3 pour `bf16-cl-compile-small-w3`) et très dispersées (de 2 304,2 à 4 244,3 pour ce dernier). En moyenne, ces débits sont impossibles : même en prenant les 317,6 img/s mesurés pour un worker, 3 workers ne fournissent pas plus d'environ 950 img/s en `raw`. Je pense que ça vient de la façon de mesurer. `bench.py` prend la médiane des temps par pas, et les 3 workers livrent leurs batchs presque en même temps. La plupart des pas trouvent donc un batch déjà prêt et vont à la vitesse du GPU, et les pas qui attendent les workers, moins nombreux, ne changent pas la médiane. Avec 3 workers, le goulot reste donc le chargement, mais cette mesure le cache, et il faut un temps d'époque complet pour voir le vrai débit (question 8). C'est aussi pour ça que `compile` semble donner un résultat au hasard ici : moins bien en `raw` (2 033,5 contre 2 962,4) et mieux en `small` (4 225,3 contre 2 051,1).

### Question 5 : Workers nécessaires pour une H100 entière

Dans mon cas, j'ai justement eu une H100 entière : la meilleure configuration fait 4 251,3 img/s en synthétique. Pour l'alimenter, il faudrait environ 4 251,3 / 263 ≈ 16 workers avec `raw` et 4 251,3 / 431 ≈ 10 workers avec `small`, plus un cœur pour le processus principal. On ne pourrait pas l'alimenter avec les 4 CPU du job. Sur un MIG avec 1/7 des multiprocesseurs, le même entraînement ferait environ 4 251,3 / 7 ≈ 600 img/s, ce qui demande environ 2 à 3 workers : c'est pour ça que le sujet donne 4 CPU par MIG. Les 30 cœurs d'un nœud arcadia suffiraient donc pour une H100 entière : il en faudrait environ 11 avec `small` et 17 avec `raw`, processus principal compris.

### Question 6 : Les cinq compilations

La première compilation (`bf16-cl-compile-synthetic`) prend 34,3 s, les quatre suivantes seulement 3,4 à 4,3 s. À la première, Inductor génère et compile tous les noyaux Triton, d'où le message de gcc. Il les garde ensuite dans un cache sur le disque du nœud, et les compilations suivantes du même modèle les réutilisent. Il ne reste alors que la capture du graphe et le chargement des noyaux.

Sans compile, un pas prend 64 / 3 397,9 ≈ 18,8 ms. Avec compile, il prend 64 / 4 251,3 ≈ 15,1 ms. On gagne donc environ 3,8 ms par pas. Pour amortir une compilation à froid de 34,3 s, il faut 34,3 / 0,0038 ≈ 9 000 pas, soit environ 45 époques de 201 pas. Avec le cache (3,4 s), il faut 3,4 / 0,0038 ≈ 900 pas, soit environ 4,5 époques. Pour deux époques (2 × 201 = 402 pas), on gagnerait seulement 402 × 3,8 ms ≈ 1,5 s, ce qui ne rembourse même pas la compilation avec cache. En plus, avec de vraies images, le chargement limite et `compile` ne rapporte presque rien (question 4). Ce n'est donc pas rentable ici.

### Question 7 : Batch maximal en bf16

Le batch maximal passe de 1 128 en fp32 à 2 200 en bf16, soit un rapport de 2 200 / 1 128 ≈ 1,95. Le cours prédit environ 2, parce que la mémoire est surtout prise par les activations, et qu'en bf16 elles sont stockées sur 2 octets au lieu de 4. Le rapport n'est pas exactement 2, parce que tout ne passe pas en bf16 : avec autocast, les poids, les gradients et les états d'AdamW restent en fp32, et certaines opérations gardent des tenseurs en fp32. La recherche est aussi précise à 8 près seulement.

### Entraînement court avec la meilleure configuration

Dans `train.py`, `evaluate` passe le modèle en mode `eval()`, pour que la BatchNorm utilise ses statistiques courantes et pas celles du batch :

```python
@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, mf):
    model.eval()  # BatchNorm : statistiques courantes, pas celles du batch
    correct = total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True, memory_format=mf)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=amp_dtype is not None):
            pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / total
```

Dans `main`, on repasse en mode `train()` au début de chaque époque, puisque `evaluate` a mis le modèle en `eval()`. Pour la sauvegarde, j'enregistre `model.state_dict()` et pas celui de `fwd` : avec `torch.compile`, les clés de `fwd` commencent par `_orig_mod.` et ne se rechargeraient pas dans un ResNet normal à l'exercice 5 :

```python
def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_fp32_mode(tf32=(args.precision != "fp32"))
    mf = torch.channels_last if args.channels_last else torch.contiguous_format
    amp = torch.bfloat16 if args.precision == "bf16" else None

    model = build_model(args.arch, pretrained=not args.no_pretrained).to(device, memory_format=mf)
    fwd = torch.compile(model) if args.compile else model
    train_loader = make_loader(make_dataset(args.data, "train"), args.batch_size,
                               args.workers, seed=args.seed)
    val_loader = make_loader(make_dataset(args.data, "val"), 2 * args.batch_size,
                             args.workers, train=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_loader))
    step = make_train_step(fwd, opt, nn.CrossEntropyLoss(), amp)
    writer = SummaryWriter(f"runs/train-{args.tag}")

    best_acc, it = 0.0, 0
    for epoch in range(args.epochs):
        model.train()
        synchronize(device)
        t0 = time.perf_counter()
        for x, y in train_loader:
            loss = step(x.to(device, non_blocking=True, memory_format=mf),
                        y.to(device, non_blocking=True))
            sched.step()
            if it % 20 == 0:  # .item() force une synchronisation : on l'évite à chaque pas
                writer.add_scalar("Loss/Train", loss.item(), it)
            it += 1
        synchronize(device)
        epoch_s = time.perf_counter() - t0
        img_s = len(train_loader) * args.batch_size / epoch_s
        acc = evaluate(model, val_loader, device, amp, mf)
        writer.add_scalar("Accuracy/Validation", acc, epoch)
        writer.add_scalar("Speed/images_per_s", img_s, epoch)
        print(f"époque {epoch}: {epoch_s:.1f} s ({img_s:.0f} img/s), top-1 val = {acc:.3f}",
              flush=True)
        append_result({"tag": args.tag, "materiel": device_name(device), "epoque": epoch,
                       "precision": args.precision, "channels_last": args.channels_last,
                       "compile": args.compile, "donnees": args.data, "workers": args.workers,
                       "epoque_s": round(epoch_s, 1), "img_s": round(img_s, 1),
                       "top1_val": round(acc, 4)}, "results_train.csv")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), args.out)  # surtout pas fwd : clés « _orig_mod. »
    writer.close()
    print(f"Meilleur top-1 de validation : {best_acc:.3f} -> {args.out}")
```

Pour `train.sh`, j'ai adapté les options à ma meilleure configuration. J'ai gardé bf16 et `channels_last`, mais j'ai enlevé `--compile` : d'après les questions 4 et 6, il ne rapporte rien quand le chargement limite et ne s'amortit pas en 402 pas. Les données `small` et les 3 workers sont déjà les valeurs par défaut de `train.py`. J'ai seulement modifié la dernière ligne :

```bash
#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:20:00
#SBATCH -J tp6-train
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp6_env.sh
# Adaptez les options à VOTRE meilleure configuration de l'exercice 3
python -u train.py --tag best --precision bf16 --channels-last --epochs 2
```

![Sortie de train.sh](captures/train_best.png)

### Question 8 : Temps des époques et top-1

La première époque dure 12,7 s (1 010 img/s) et atteint 0,990 de top-1 en validation. La seconde dure 11,6 s (1 110 img/s), avec un top-1 de 0,994. Le meilleur modèle (0,994) est enregistré dans `best.pth`. Le modèle part de poids pré-entraînés sur ImageNet, qui contient déjà ces 10 classes, d'où une si bonne précision dès la première époque.

La première époque est plus lente parce qu'elle paie des coûts de démarrage. Les 3 workers sont créés au début de l'époque 0 et doivent remplir leur file de batchs avant que le GPU puisse travailler à plein. Avec `persistent_workers`, ils restent ensuite vivants pour l'époque 1. Les premiers pas sont aussi plus lents côté GPU : cuDNN choisit ses algorithmes de convolution et l'allocateur de PyTorch réserve sa mémoire.

Le débit réel de 1 110 img/s est bien sous l'estimation de l'exercice 2 pour 3 workers avec `small` (environ 1 290 img/s), et loin des 4 251,3 img/s du calcul seul. Ça confirme ce que j'expliquais à la question 4 : avec 3 workers, c'est le chargement qui limite, et les médianes de `bench.py` le cachaient.

Par rapport à `ref-raw` (18,4 s par époque en fp32 avec les JPEG d'origine), la seconde époque est 18,4 / 11,6 ≈ 1,6 fois plus rapide. C'est beaucoup moins que le facteur 5,8 obtenu en synthétique, parce qu'on est maintenant limité par le CPU qui prépare les images. Ce gain vient surtout de la copie `small`, plus rapide à décoder, et de bf16 + `channels_last`, qui rendent le GPU assez rapide pour que le chargement devienne le seul goulot.

## Exercice 4 : Entraînement multi-GPU avec DDP sous SLURM

### Test de la communication

Dans `check_dist.py`, chaque rang apporte son numéro et l'all-reduce fait la somme, qui doit valoir 0 + 1 + ... + (N - 1) = N(N - 1)/2, d'où `world * (world - 1) / 2`. Pour le débit par lien, j'ai utilisé le facteur du cours pour un all-reduce en anneau : chaque GPU envoie 2(N - 1)/N fois la taille du tenseur. Avec 2 processus, ce facteur vaut 1 :

```python
def main():
    use_cuda = torch.cuda.is_available()
    dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    name = torch.cuda.get_device_name(device) if use_cuda else "CPU"
    print(f"[rang {rank}/{world}] {socket.gethostname()} : {name}", flush=True)

    # 1) Correction : chaque rang apporte son numéro, la somme doit valoir 0 + 1 + ... + (N - 1)
    t = torch.tensor([float(rank)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    assert t.item() == world * (world - 1) / 2, "la communication est incorrecte"

    # 2) Débit : un tenseur de la taille des gradients de ResNet-50 en fp32 (≈ 102 Mo)
    buf = torch.ones(25_557_032, device=device)
    for _ in range(3):  # chauffe : établissement des connexions, allocation des tampons
        dist.all_reduce(buf)
    if use_cuda:
        torch.cuda.synchronize()
    reps = 10
    t0 = time.perf_counter()
    for _ in range(reps):
        dist.all_reduce(buf)
    if use_cuda:
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / reps
    size = buf.numel() * buf.element_size()
    algbw = size / dt                                # octets du tenseur / durée
    busbw = algbw * 2 * (world - 1) / world      # octets réellement envoyés par GPU / durée
    if rank == 0:
        print(f"all-reduce de {size / 1e6:.0f} Mo sur {world} processus : {dt * 1e3:.1f} ms ; "
              f"débit algorithmique {algbw / 1e9:.2f} Go/s ; débit par lien {busbw / 1e9:.2f} Go/s",
              flush=True)
    dist.destroy_process_group()
```

### Le benchmark DDP

Dans `setup_distributed`, le numéro du GPU sur la machine est dans la variable `LOCAL_RANK` fixée par torchrun, et le backend pour les GPU est `nccl` :

```python
def setup_distributed(device_type):
    """Initialise le groupe de processus à partir des variables fixées par torchrun."""
    local_rank = int(os.environ["LOCAL_RANK"])
    if device_type == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    backend = "nccl" if device_type == "cuda" else "gloo"
    # lit RANK, WORLD_SIZE, MASTER_ADDR et MASTER_PORT ; device_id lie le processus à son GPU
    dist.init_process_group(backend=backend, device_id=device if device_type == "cuda" else None)
    return device
```

Dans `make_ddp_step`, les micro-batchs qui ne sont pas les derniers passent sous `model.no_sync()`. Les gradients s'accumulent alors localement, et l'all-reduce n'a lieu qu'au dernier backward :

```python
def make_ddp_step(model, opt, criterion, amp_dtype, accum):
    """Un pas d'optimiseur sur `accum` micro-batchs ; seul le dernier backward communique."""
    def step(next_batch):
        for i in range(accum):
            last = i == accum - 1
            ctx = contextlib.nullcontext() if last else model.no_sync()
            with ctx:  # sous no_sync, DDP accumule les gradients localement, sans all-reduce
                x, y = next_batch()
                with torch.autocast(device_type=x.device.type, dtype=amp_dtype,
                                    enabled=amp_dtype is not None):
                    loss = criterion(model(x), y) / accum
                loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    return step
```

Dans `main`, `device_ids` reçoit le numéro du GPU du processus et le hook de compression est `default_hooks.bf16_compress_hook`. Pour la branche `small`, j'ai mis un `DistributedSampler` et `sampler.set_epoch(epoch)`. Le temps par pas est réduit avec `dist.ReduceOp.MAX`, et le débit global compte toutes les images traitées par tous les processus pendant un pas, soit `world * args.batch_size * args.accum / step_s` :

```python
def main():
    args = parse_args()
    device = setup_distributed(args.device)
    rank, world = dist.get_rank(), dist.get_world_size()
    seed_everything(args.seed)  # même initialisation partout (DDP diffuse de toute façon le rang 0)
    set_fp32_mode(tf32=True)
    mf = torch.channels_last if args.channels_last else torch.contiguous_format

    model = build_model(args.arch).to(device, memory_format=mf)
    model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    if args.bf16_hook:
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
        model.register_comm_hook(state=None, hook=default_hooks.bf16_compress_hook)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    amp = torch.bfloat16 if args.precision == "bf16" else None
    step = make_ddp_step(model, opt, nn.CrossEntropyLoss(), amp, args.accum)

    if args.data == "synthetic":  # données différentes sur chaque rang, déjà sur le device
        g = torch.Generator(device=device).manual_seed(args.seed + rank)
        x = torch.randn(args.batch_size, 3, args.image_size, args.image_size,
                        device=device, generator=g).contiguous(memory_format=mf)
        y = torch.randint(0, 10, (args.batch_size,), device=device, generator=g)

        def next_batch():
            return x, y
    else:
        train_set = make_dataset("small", "train")
        sampler = DistributedSampler(train_set, shuffle=True, seed=args.seed)
        loader = make_loader(train_set, args.batch_size, args.workers, sampler=sampler)

        def forever():
            epoch = 0
            while True:
                sampler.set_epoch(epoch)  # sinon : même ordre à chaque époque
                yield from loader
                epoch += 1

        it = forever()

        def next_batch():
            xb, yb = next(it)
            return (xb.to(device, non_blocking=True, memory_format=mf),
                    yb.to(device, non_blocking=True))

    dist.barrier()
    medians = []
    for r in range(args.repeat):
        times = benchmark(lambda: step(next_batch), device,
                          n_warmup=args.warmup if r == 0 else 2, n_iter=args.steps)
        medians.append(median(times))
    t = torch.tensor([median(medians)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)  # le processus le plus lent impose le rythme
    step_s = t.item()
    img_s = world * args.batch_size * args.accum / step_s  # débit global, tous processus confondus

    if rank == 0:
        row = {"tag": args.tag, "materiel": device_name(device), "processus": world,
               "noeuds": world // int(os.environ.get("LOCAL_WORLD_SIZE", 1)), "backend": dist.get_backend(),
               "precision": args.precision, "bf16_hook": args.bf16_hook, "donnees": args.data,
               "accumulation": args.accum, "batch_par_processus": args.batch_size,
               "batch_effectif": world * args.batch_size * args.accum,
               "pas_ms": round(1e3 * step_s, 1), "img_s": round(img_s, 1)}
        print(" | ".join(f"{k}={v}" for k, v in row.items()), flush=True)
        append_result(row, "results_ddp.csv")
    dist.destroy_process_group()
```

### Les mesures

J'ai soumis `ddp_l4.sh`. Le job a tourné sur `starfighter-slurm-node-06-1` et `starfighter-slurm-node-07-1` :

![Sortie de ddp_l4.sh](captures/ddp_out.png)

Puis j'ai regardé le journal NCCL du test de communication :

![Journal NCCL](captures/ddp_nccl.png)

### Question 1 : Transport NCCL et débit du réseau

Les lignes `NET/IB : No device found` et `Using network Socket` montrent qu'il n'y a pas d'InfiniBand entre les deux nœuds. NCCL passe donc par des sockets TCP sur l'interface Ethernet `ens18` (`via NET/Socket/0`).

L'all-reduce de 102 Mo prend 880,2 ms. Le débit algorithmique et le débit par lien valent tous les deux 0,12 Go/s, puisque le facteur 2(N - 1)/N vaut 1 pour 2 processus. En Gbit/s, ça fait 0,12 × 8 ≈ 0,93 Gbit/s. C'est un lien Ethernet à 1 Gbit/s, très lent comparé à NVLink ou InfiniBand.

### Question 2 : Tableau des six mesures

| Mesure | Processus | Accumulation | Batch effectif | Temps par pas (ms) | Débit global (img/s) | S = D2/D1 | E = S/2 |
|---|---|---|---|---|---|---|---|
| l4-x1 | 1 | 1 | 64 | 138,4 | 462,4 | | |
| l4-x2 | 2 | 1 | 128 | 865,8 | 147,8 | 0,32 | 0,16 |
| l4-x2-bf16hook | 2 | 1 | 128 | 463,1 | 276,4 | 0,60 | 0,30 |
| l4-x1-accum8 | 1 | 8 | 512 | 1 050,0 | 487,6 | | |
| l4-x2-accum8-bf16hook | 2 | 8 | 1 024 | 1 372,0 | 746,4 | 1,53 | 0,77 |

Les trois premières lignes de DDP sans accumulation sont comparées à `l4-x1`, et la dernière à `l4-x1-accum8`. Sans accumulation, deux GPU vont plus lentement qu'un seul : S = 147,8 / 462,4 ≈ 0,32. Il faut l'accumulation et la compression pour enfin dépasser un GPU (S = 746,4 / 487,6 ≈ 1,53).

### Question 3 : Estimation de la communication

Les gradients du modèle à 10 classes font environ 94 Mo. D'après la question 1, il faut 880,2 ms pour 102 Mo, donc t_c ≈ 880,2 × 94 / 102 ≈ 811 ms. Sur un GPU, t_1 = 138,4 ms. La communication prend donc presque 6 fois plus de temps que le calcul.

Sans aucun recouvrement, un pas sur deux nœuds prendrait t_1 + t_c = 138,4 + 811 ≈ 949 ms. Avec un recouvrement parfait, il prendrait max(t_1, t_c) = 811 ms. La mesure donne 865,8 ms, entre les deux. Le recouvrement a caché t_rec = 949 - 865,8 ≈ 84 ms de calcul, soit environ 60 % du calcul. C'est normal : DDP lance l'all-reduce d'un groupe de gradients dès qu'il est prêt pendant le backward, mais le forward et le début du backward ne peuvent pas être recouverts.

### Question 4 : Effet de --bf16-hook

Avec `--bf16-hook`, le pas passe de 865,8 à 463,1 ms, et le débit de 147,8 à 276,4 img/s, presque le double. Le hook convertit les gradients en bf16 avant l'all-reduce, puis les remet en fp32. On envoie 2 octets par gradient au lieu de 4, donc la communication est divisée par deux : environ 811 / 2 ≈ 405 ms. On retrouve la mesure avec le modèle de la question 3 : 138,4 + 405 - 84 ≈ 460 ms. Comme la communication est le goulot, la diviser par deux divise presque par deux le temps par pas.

Le risque est de perdre de la précision sur les gradients. Le bf16 n'a que 8 bits de mantisse : les petits gradients sont arrondis, et la somme entre les processus se fait sur des valeurs arrondies. Ça peut un peu ralentir ou dégrader la convergence, même si c'est en général acceptable.

### Question 5 : Pourquoi pas Amdahl, et prédiction pour accum8

La loi d'Amdahl suppose une quantité de travail fixe, dont une partie est parallélisable et une partie ne l'est pas. L'accélération ne peut alors jamais descendre sous 1. Ici, passer à deux GPU ajoute un travail qui n'existe pas sur un seul GPU, la communication, et ce travail ne diminue pas avec le nombre de GPU. On obtient donc S = 0,32, ce qu'Amdahl ne peut pas décrire. En plus, chaque processus garde son batch de 64 : on ne partage pas un travail fixe, on en fait deux fois plus.

Pour `l4-x2-accum8-bf16hook`, j'ai prédit le temps avec T_2 ≈ k t_1 + t_c - t_rec. Pour k t_1, je prends la mesure `l4-x1-accum8`, soit 1 050,0 ms pour 8 micro-batchs. Avec le hook bf16, t_c ≈ 405 ms, et t_rec ≈ 84 ms d'après la question 3. Ça donne T_2 ≈ 1 050 + 405 - 84 ≈ 1 371 ms. La mesure donne 1 372,0 ms, donc la prédiction est presque exacte. Avec l'accumulation, on ne communique qu'une fois pour 8 micro-batchs, donc les 405 ms de communication pèsent beaucoup moins par rapport au calcul.

### Question 6 : Quand le DDP multi-nœuds devient-il rentable ?

Pour que deux GPU aillent plus vite qu'un seul, il faut traiter 2 fois plus d'images dans un pas qui dure moins de 2 fois plus longtemps. Il faut donc que k t_1 + t_c - t_rec < 2 k t_1, c'est-à-dire que la communication non recouverte (t_c - t_rec) soit plus courte que le calcul d'un pas (k t_1). Sur ce réseau à 1 Gbit/s, t_c - t_rec ≈ 727 ms en fp32, contre t_1 = 138,4 ms : ce n'est pas rentable sans rien changer.

Le premier levier est l'accumulation de gradients : on communique une fois tous les k micro-batchs, et le calcul k t_1 devient grand devant t_c. Le prix est un batch effectif beaucoup plus grand (1 024 ici), qui oblige à changer le taux d'apprentissage et donne moins de mises à jour par époque. Le deuxième levier est la compression des gradients en bf16, qui divise la communication par deux. Le prix est une perte de précision sur les gradients. Un troisième levier serait un réseau plus rapide (InfiniBand ou Ethernet à 25 Gbit/s et plus), mais il coûte du matériel.

### Question 7 : Ajuster le taux d'apprentissage

Avec un batch effectif plus grand, le gradient est moins bruité et on fait moins de pas par époque, donc il faut augmenter le taux d'apprentissage. Pour AdamW, on utilise plutôt la règle de la racine carrée : lr × racine(B / B_0). En partant de lr = 1e-3 pour un batch de 64, ça donne environ 1e-3 × racine(2) ≈ 1,4e-3 pour 128, et 1e-3 × racine(16) = 4e-3 pour 1 024. Pour SGD, on utilise la règle linéaire : lr × B / B_0, soit 2 fois plus pour 128 et 16 fois plus pour 1 024. Dans les deux cas, il faut ajouter un warm-up au début de l'entraînement, pour que les premiers pas avec un grand taux d'apprentissage ne fassent pas diverger le modèle.

### Question 8 : Graine, données, set_epoch et no_sync

Tous les processus utilisent la même graine pour que les copies du modèle partent des mêmes poids. DDP diffuse de toute façon les poids du rang 0 à la création, mais c'est plus sûr. Ensuite, les gradients sont moyennés, donc toutes les copies restent identiques. Les données doivent en revanche être différentes (`seed + rank` en synthétique, `DistributedSampler` pour `small`). Sinon, chaque GPU calculerait le même gradient sur les mêmes images, et le deuxième GPU ne servirait à rien.

Si on oubliait `sampler.set_epoch(epoch)`, le `DistributedSampler` mélangerait les données de la même façon à chaque époque. Chaque processus verrait alors les mêmes images dans le même ordre à toutes les époques, ce qui enlève une partie de l'aléatoire utile à l'entraînement et peut moins bien généraliser.

Si on oubliait `model.no_sync()` dans `make_ddp_step`, chaque backward de micro-batch déclencherait un all-reduce. Le résultat resterait juste, parce que la moyenne des gradients est linéaire, mais on communiquerait 8 fois par pas au lieu d'une. Ici, ça ferait environ 8 × 405 ms de communication par pas, et l'accumulation ne servirait plus à rien.

## Exercice 5 : Quantification int8 sur CPU

### Le script de quantification

Dans `quantize_int8`, j'ai suivi les étapes de la PTQ statique avec torchao. On exporte d'abord le modèle en graphe avec `export`. On choisit ensuite la configuration par défaut du quantificateur x86 (`get_default_x86_inductor_quantization_config()`), puis `prepare_pt2e` insère les observateurs. Après la calibration, `convert_pt2e` remplace les opérations par leurs versions int8 :

```python
def quantize_int8(model, example, calib_set, n_calib):
    """PTQ statique : export, observateurs, calibration, conversion en int8."""
    # Graphe ATen figé pour un batch de 1. strict=True : sans lui, X86InductorQuantizer
    # échoue sur les blocs résiduels (constaté avec torch 2.14 et torchao 0.18).
    gm = export(model, example, strict=True).module()
    quantizer = xiq.X86InductorQuantizer()
    quantizer.set_global(xiq.get_default_x86_inductor_quantization_config())
    prepared = prepare_pt2e(gm, quantizer)  # replie les BatchNorm, insère des observateurs
    for i in spread(n_calib, len(calib_set)):
        prepared(calib_set[i][0].unsqueeze(0))  # calibration : les observateurs notent min et max
    return convert_pt2e(prepared)
```

Dans `main`, le nombre de threads vient de l'option `--threads`. L'accord avec le fp32 compare les prédictions de chaque variante à celles du modèle fp32 sans compilation, c'est-à-dire `ref.argmax(1)` :

```python
def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    seed_everything(0)
    model = build_model(args.arch)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()
    val_set = make_dataset("small", "val")
    calib_set = make_dataset("small", "train", augment=False)  # images d'entraînement, sans augmentation
    example = (torch.randn(1, 3, 224, 224),)
    idx = spread(args.n_val, len(val_set))
    labels = torch.tensor([val_set.samples[i][1] for i in idx])

    with torch.no_grad():
        ref = predict(model, val_set, idx)  # référence : fp32 sans compilation
        variants = {}
        wanted = args.variants.split(",")
        if "fp32-eager" in wanted:
            variants["fp32-eager"] = (model, model, torch.float32)
        if "fp32" in wanted:
            variants["fp32"] = (torch.compile(model), model, torch.float32)
        if "bf16" in wanted:
            m16 = copy.deepcopy(model).to(torch.bfloat16)
            variants["bf16"] = (torch.compile(m16), m16, torch.bfloat16)
        if "int8" in wanted:
            q = quantize_int8(model, example, calib_set, args.calib)
            variants["int8"] = (torch.compile(q), q, torch.float32)

        for name, (fn, module, dtype) in variants.items():
            x = example[0].to(dtype)
            size = weights_mb(module)
            t0 = time.perf_counter()
            fn(x)  # 1er appel : compilation éventuelle
            first_s = time.perf_counter() - t0
            lat = median(benchmark(lambda: fn(x), "cpu", n_warmup=10, n_iter=50))
            logits = predict(fn, val_set, idx, dtype)
            acc = (logits.argmax(1) == labels).float().mean().item()
            agree = (logits.argmax(1) == ref.argmax(1)).float().mean().item()
            gap = (logits - ref).abs().mean().item()  # écart moyen des logits avec le fp32
            row = {"tag": args.tag, "variante": name, "threads": args.threads,
                   "calibration": args.calib if name == "int8" else "",
                   "taille_mo": round(size, 1), "latence_ms": round(1e3 * lat, 2),
                   "premier_appel_s": round(first_s, 1), "top1_val": round(acc, 4),
                   "accord_fp32": round(agree, 4), "ecart_logits": round(gap, 4),
                   "n_val": len(idx)}
            print(" | ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            append_result(row, "results_quant.csv")
```

### Les mesures

J'ai soumis `ex5.sh`. Le fichier `best.pth` de l'exercice 3 existait, donc c'est mon modèle qui a été quantifié :

![Sortie de ex5.sh](captures/ex5_quant.png)

Les `UserWarning` de `mkldnn_lowerings.py` sont des avertissements internes d'Inductor pendant la compilation de la version int8, ils n'empêchent pas les mesures.

### Question 1 : Résultats de calib200

| Variante | Taille (Mo) | Latence (ms) | Premier appel (s) | Top-1 |
|---|---|---|---|---|
| fp32 sans compilation | 94,3 | 55,76 | 0,1 | 0,994 |
| fp32 compilé | 94,3 | 42,58 | 44,1 | 0,994 |
| bf16 compilé | 47,2 | 17,17 | 7,9 | 0,994 |
| int8 compilé | 23,9 | 10,23 | 5,2 | 0,994 |

### Question 2 : Rapport de taille fp32 / int8

Le rapport vaut 94,3 / 23,9 ≈ 3,95, donc pas exactement 4. Les poids des convolutions et de la couche finale passent bien de 4 octets à 1 octet, mais tout ne passe pas en int8. Chaque canal de sortie garde une échelle et un zéro (`scale`, `zero_point`), et les biais restent en fp32. En plus, les BatchNorm ont été repliées dans les convolutions, qui ont donc maintenant un biais. Tout ça fait un peu plus que le quart des 94,3 Mo.

`weights_mb` ne prend pas le `state_dict` du modèle converti parce que `convert_pt2e` y laisse aussi les poids fp32 d'origine, même s'ils ne servent plus. On compterait alors à la fois les poids fp32 et les poids int8, et la taille serait surestimée. La fonction ne compte donc que les tenseurs vraiment lus par le graphe (les nœuds `get_attr`).

### Question 3 : Latences

La compilation seule fait passer le fp32 de 55,76 à 42,58 ms (× 1,31). Le bf16 compilé descend à 17,17 ms et l'int8 compilé à 10,23 ms. L'int8 est donc 42,58 / 10,23 ≈ 4,2 fois plus rapide que le fp32 compilé.

Il faut comparer l'int8 au fp32 compilé, parce que l'int8 passe lui aussi par `torch.compile`. Une partie du gain par rapport au fp32 sans compilation (55,76 / 10,23 ≈ 5,5) vient seulement du compilateur (fusion, poids figés avec `TORCHINDUCTOR_FREEZING=1`), pas de la quantification. En comparant les deux versions compilées, on ne mesure que l'effet de l'int8.

Le gain est en rapport avec les drapeaux relevés à l'exercice 0. Le CPU a `avx512_vnni`, des instructions qui font les produits scalaires int8 directement, avec 4 fois plus de valeurs par instruction qu'en fp32. On lit aussi 4 fois moins de poids en mémoire. Ça correspond bien au facteur 4,2 mesuré. De même, `avx512_bf16` explique le gain du bf16 (42,58 / 17,17 ≈ 2,5). Par contre, le CPU n'a pas d'AMX (`amx_int8` et `amx_bf16` absents). Avec AMX, les produits matriciels int8 et bf16 seraient encore plus rapides.

### Question 4 : Perte de précision et rôle de la calibration

Sur cette tâche, l'int8 ne coûte rien en top-1 : 0,994, comme le fp32. L'accord avec le fp32 vaut 1,0, donc les 500 prédictions sont toutes identiques. Le top-1 ne suffit pourtant pas à juger la quantification. La tâche est très facile (99,4 %) et il n'y a que 500 images, donc une image vaut 0,2 %. Un modèle un peu dégradé pourrait garder le même top-1 tant que ses erreurs ne font pas changer la classe prédite. `ecart_logits` est plus sensible : il vaut 0,0905 pour l'int8 contre 0,0232 pour le bf16. L'int8 modifie donc 4 fois plus les sorties du modèle, même si ça ne change aucune prédiction ici.

La calibration sert à choisir l'échelle et le zéro de chaque activation. Les observateurs notent le min et le max des activations sur les images de calibration, et on en déduit comment ranger ces valeurs dans les 256 niveaux de l'int8. Ici, calib10 et calib200 donnent presque le même résultat : accord de 1,0 dans les deux cas, et écart des logits de 0,0896 contre 0,0905. Avec 10 images, prises régulièrement dans les 10 classes, les plages de valeurs sont déjà bien estimées pour cette tâche simple. Sur une tâche plus difficile ou avec des images peu représentatives, une calibration trop courte donnerait de mauvaises plages, et on couperait des valeurs ou on perdrait de la précision.

### Question 5 : 1 thread contre 4 threads

En passant de 1 à 4 threads, le fp32 compilé passe de 99,59 à 42,58 ms (× 2,3) et l'int8 de 28,73 à 10,23 ms (× 2,8). L'accélération n'est pas proportionnelle au nombre de threads (× 4 au mieux). Avec un batch de 1, chaque couche fait peu de calcul, et le découpage entre threads et leur synchronisation coûtent cher par rapport au travail. Les threads partagent aussi la bande passante mémoire, et les cœurs du nœud sont partagés avec d'autres jobs.

Pour le déploiement, ajouter des threads à une seule requête rapporte de moins en moins. Il vaut mieux servir plusieurs requêtes en parallèle avec 1 ou 2 threads chacune. L'int8 avec un seul thread (28,73 ms) est même plus rapide que le fp32 compilé avec 4 threads (42,58 ms) : la quantification permet d'utiliser moins de cœurs pour la même latence.

### Question 6 : Pourquoi une quantification dynamique serait presque sans effet

La quantification dynamique quantifie les poids à l'avance, mais les activations seulement pendant l'exécution, en calculant leur échelle à la volée. Dans PyTorch, elle ne s'applique qu'aux couches `nn.Linear` (et aux LSTM), pas aux convolutions. Or presque tout le calcul d'un ResNet-50 est dans les convolutions. La seule couche linéaire est la dernière (2 048 → 10), qui ne pèse presque rien. Une quantification dynamique laisserait donc presque tout le modèle en fp32, et le calcul des échelles à chaque appel coûterait en plus du temps.

## Rapport final

J'ai lancé `python summarize.py`, qui affiche tous mes fichiers `results_*.csv` sous forme de tableaux :

![summarize.py, première partie](captures/summarize_1.png)

![summarize.py, seconde partie](captures/summarize_2.png)

### Question 1 : Tableau comparatif

Pour les configurations avec de vraies images et 3 workers, je reprends le débit mesuré sur une époque complète par `train.py`, et pas la médiane de `bench.py`, qui le surestime (exercice 3, question 4). Pour l'inférence sur CPU, le débit est calculé à partir de la latence pour une image (1 000 / latence en ms), et je donne la taille des poids à la place du pic mémoire GPU.

| Configuration | Matériel | Données | Débit (img/s) | Pic mémoire (Go) | Époque (s) |
|---|---|---|---|---|---|
| Référence fp32 (ref-synth) | H100 NVL | synthétiques | 724,1 | 5,93 | |
| Référence fp32 (ref-raw) | H100 NVL | raw, 3 workers | 716,6 | 5,93 | 18,4 |
| fp32 (small-w3) | H100 NVL | small, 3 workers | 718,3 | 5,93 | |
| TF32 | H100 NVL | synthétiques | 1 661,4 | 5,92 | |
| bf16 | H100 NVL | synthétiques | 1 983,3 | 3,29 | |
| bf16 + channels_last | H100 NVL | synthétiques | 3 397,9 | 3,29 | |
| bf16 + channels_last + compile | H100 NVL | synthétiques | 4 251,3 | 3,18 | |
| Meilleure config. (train.py, époque 1) | H100 NVL | small, 3 workers | 1 109,7 | | 11,6 |
| DDP l4-x1 | 1 × L4 | synthétiques | 462,4 | | |
| DDP l4-x2 | 2 × L4 | synthétiques | 147,8 | | |
| DDP l4-x2-bf16hook | 2 × L4 | synthétiques | 276,4 | | |
| DDP l4-x1-accum8 | 1 × L4 | synthétiques | 487,6 | | |
| DDP l4-x2-accum8-bf16hook | 2 × L4 | synthétiques | 746,4 | | |
| Inférence fp32 compilé | CPU, 4 threads | small (val) | 23,5 (42,58 ms) | 94,3 Mo de poids | |
| Inférence bf16 compilé | CPU, 4 threads | small (val) | 58,2 (17,17 ms) | 47,2 Mo de poids | |
| Inférence int8 compilé | CPU, 4 threads | small (val) | 97,8 (10,23 ms) | 23,9 Mo de poids | |

Sur une H100, on passe de 724,1 img/s à 4 251,3 img/s en calcul seul (× 5,9), mais seulement de 18,4 s à 11,6 s par époque avec de vraies images (× 1,6), parce que les 4 CPU ne suivent plus.

### Question 2 : Écarts à l'accélération idéale en DDP

Avec deux GPU, l'idéal serait S = 2. J'ai mesuré S = 0,32 sans rien changer, 0,60 avec le hook bf16 et 1,53 avec l'accumulation de 8 micro-batchs et le hook.

La communication explique presque tout l'écart. Sans accumulation, un pas passe de 138,4 ms sur un GPU à 865,8 ms sur deux nœuds, soit 727 ms de plus. D'après la question 3 de l'exercice 4, l'all-reduce des gradients prend environ 811 ms, dont seulement 84 ms sont cachés derrière le calcul. Ces 727 ms sont donc de la communication non recouverte, soit environ 727 / 865,8 ≈ 84 % du pas. Avec l'accumulation et le hook, il reste 1 372,0 - 1 050,0 = 322 ms non recouverts, soit environ 23 % du pas. C'est encore ce qui nous éloigne de S = 2.

Le chargement des données ne compte pour rien dans ces mesures, puisque `ddp_l4.sh` utilise des données synthétiques déjà sur le GPU. C'était voulu, pour isoler le calcul et la communication. Avec de vraies images, une L4 à 462,4 img/s demanderait environ 2 workers en `raw` (462,4 / 263 ≈ 1,8), ce que les 8 CPU par nœud permettent.

La synchronisation entre processus est négligeable. Le temps par pas est le maximum des deux processus, donc un nœud plus lent ralentirait l'autre. Mais le modèle T_2 ≈ k t_1 + t_c - t_rec, qui ne contient aucun terme de déséquilibre, prédit 460 ms pour le hook bf16 (mesuré 463,1 ms) et 1 371 ms avec l'accumulation (mesuré 1 372,0 ms). Il reste donc au plus quelques millisecondes pour l'attente entre les deux L4, qui sont identiques et calculent sur des batchs de même taille.

### Question 3 : Recommandation

Pour entraîner ce modèle sur ce cluster, je choisirais un seul GPU H100, en bf16 avec `channels_last`, sur la copie redimensionnée `small`, avec 3 workers, `pin_memory` et des workers persistants. Le bf16 avec `channels_last` multiplie le débit de calcul par 4,7 par rapport au fp32 (3 397,9 contre 724,1 img/s), et divise presque par deux la mémoire. La copie `small` est la façon la plus simple d'aider le chargement, qui est le vrai goulot avec 4 CPU. Je n'utiliserais pas `torch.compile` pour un entraînement court comme celui-ci : il ne rapporte rien quand le chargement limite et il ne s'amortit qu'après environ 900 pas avec le cache, et 9 000 pas à froid. Il deviendrait intéressant pour un long entraînement avec assez de CPU pour nourrir le GPU. Je n'utiliserais pas non plus le DDP sur deux nœuds L4 : avec un réseau à 1 Gbit/s, même la meilleure version (746,4 img/s) reste en dessous d'une seule H100 avec de vraies images (1 109,7 img/s), et elle impose un batch effectif de 1 024. Le levier le plus utile serait plutôt d'avoir plus de CPU par GPU.

Pour déployer le modèle sur CPU, je choisirais la variante int8 compilée (PTQ statique). Elle est 4 fois plus petite (23,9 Mo) et 4,2 fois plus rapide que le fp32 compilé (10,23 contre 42,58 ms), sans aucune perte : 0,994 de top-1 et un accord de 1,0 avec le fp32. Le CPU a les instructions VNNI qui accélèrent l'int8. Comme l'accélération n'est pas proportionnelle au nombre de threads, je la ferais tourner avec 1 ou 2 threads par requête. Même avec 1 thread, elle répond plus vite (28,73 ms) que le fp32 compilé avec 4 threads.
