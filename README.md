# 3.6 — Natural Scene Classification

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NiceShot07/3.6-Natural-Scene-Classification/blob/main/Natural_Scene_Classification.ipynb)

Proiect Deep Learning 3.6, realizat într-un notebook Google Colab. Calculele și descărcarea datasetului se execută pe mașina Colab. Nu sunt necesare PyCharm, un mediu virtual sau TensorFlow instalat pe laptop.

## Deschidere și rulare

1. Apasă **Open in Colab** de mai sus pentru a deschide notebook-ul din repository.
2. Alternativ, în Google Colab alege **Upload / Încărcare** și selectează `Natural_Scene_Classification.ipynb` descărcat din repository.
3. Salvează notebook-ul în Google Drive, astfel încât să păstrezi modificările și rezultatele celulelor.
4. Din **Runtime / Tip de mediu de execuție**, alege un GPU disponibil. Nu folosi un runtime local.
5. Rulează celulele în ordine. Prima celulă de cod afișează dacă GPU-ul este disponibil.
6. La final, descarcă arhiva generată cu tabelele, figurile și raportul de integritate. Spațiul temporar Colab se poate pierde la încheierea sesiunii.

Notebook-ul solicită conectarea la Google Drive înaintea antrenării. Rezultatele sunt salvate în `MyDrive/3.6-Natural-Scene-Classification/runs`, într-un director distinct pentru fiecare execuție. Imaginile sunt descărcate în spațiul temporar Colab; laptopul nu execută antrenarea. Dacă Kaggle solicită autentificare, folosește `kagglehub.login()` într-o celulă separată și nu include tokenul în codul public.

## Conținutul notebook-ului

- configurarea bibliotecilor și înregistrarea mediului;
- descărcarea Intel Image Classification cu KaggleHub;
- inventarierea imaginilor și verificarea decodării;
- distribuția claselor, dimensiuni și exemple din antrenare;
- detectarea duplicatelor exacte, suprapunerilor train/test și etichetelor contradictorii;
- separarea train/validation, cu gruparea duplicatelor exacte;
- pipeline TensorFlow pentru imagini RGB de 150 × 150 și loturi de 32;
- CNN de referință antrenat de la zero, fără augmentare;
- salvarea checkpointurilor, configurației, istoricului și curbelor de învățare;
- evaluarea checkpointului ales pe validare și exportul experimentului într-o arhivă ZIP.
- experimentul E02 cu augmentare și comparația checkpointurilor E01/E02 pe aceeași validare.

## Experimentul E01 — CNN de referință

Validarea folosește aproximativ 20% din fiecare clasă a antrenării, cu seed 42. Duplicate exacte rămân în același subset; testul nu este folosit pentru alegerea modelului. Fișierele ilizibile opresc continuarea. Grupurile cu etichete contradictorii sunt excluse din ambele subseturi; pentru suprapunerile rămase sunt excluse copiile din antrenare, păstrând exemplarele din test. Fișierele originale nu sunt șterse. `excluded_images.csv` documentează excluderile; evaluarea finală folosește testul curățat, nu integral testul original.

Arhitectura include rescalare la [0, 1], două straturi Conv2D cu 32 și 64 de filtre, MaxPooling după fiecare convoluție, Flatten, Dropout(0.5) și șase ieșiri softmax. Optimizarea utilizează Adam, learning rate 0.001 și sparse categorical cross-entropy. Configurația inițială are 10 epoci, batch size 32 și seed 42.

Antrenarea este blocată dacă nu este detectat un GPU în Colab. Checkpointul se alege după minimum `val_loss`; testul nu este evaluat în această etapă. Rezultatele apar la rularea notebook-ului; versiunea sursă nu conține rezultate de execuție.

## Fișierele experimentului

| Fișier | Conținut |
| --- | --- |
| `data_audit/` | Inventarul, figurile explorării și manifestele train/validation/test |
| `config.json` | Hiperparametri, clase, dispozitive și amprentele manifestelor |
| `requirements-runtime.txt` | Versiunile instalate în sesiunea Colab |
| `architecture.txt` | Arhitectura și numărul de parametri |
| `best.keras` | Modelul cu minimum loss pe validare |
| `last.keras` | Modelul de la sfârșitul ultimei epoci salvate |
| `history.csv`, `history.json` | Evoluția loss și accuracy pe train/validation |
| `runtime.json` | Durata antrenării |
| `validation_summary.json` | Epoca selectată și metricile pe validare |
| `learning_curves.png` | Graficele antrenării |

Checkpointurile și CSV-ul sunt actualizate la sfârșitul epocilor. Salvarea în Drive păstrează artefactele între sesiuni; reluarea antrenării nu este automată. Reexecutarea într-un director deja utilizat este blocată pentru a evita suprascrierea rezultatelor.

## Experimentul E02 — CNN cu augmentare

Secțiunile 13–15 continuă după finalizarea E01 în aceeași sesiune Colab. Sunt păstrate arhitectura antrenabilă, manifestele și hiperparametrii. Rețeaua este inițializată din nou, fără continuarea modelului E01. Augmentarea folosește flip orizontal, rotație 0.05 și zoom 0.1 numai la antrenare. Validarea nu este augmentată.

E02 are director propriu în Drive, aceleași tipuri de checkpointuri și un tabel `comparison_E01_E02.csv`. Comparația folosește checkpointurile alese după minimum val_loss, nu accuracy maximă din istorice. Configurațiile și manifestele sunt verificate înainte de E02. Rezultatele E02 apar numai după rulare.

Transfer Learning, t-SNE și Streamlit fac parte din scopul proiectului complet și nu sunt incluse în această versiune.

## Surse

- [Intel Image Classification — Puneet Bansal](https://www.kaggle.com/datasets/puneet6060/intel-image-classification), datasetul recomandat la 3.6.
- [Intel Image Classification using CNNs and different Optimizers — Shanmuka Sadhu](https://medium.com/@shanmuka.sadhu/intel-image-classification-using-cnns-and-different-optimizers-8ba8b1ca514e), punctul de pornire pentru etapa CNN.
- Costin Bădică, *30 Practical Deep Learning Projects*, 12 noiembrie 2026, secțiunile 1 și 3.6.

## GitHub

Repository: [NiceShot07/3.6-Natural-Scene-Classification](https://github.com/NiceShot07/3.6-Natural-Scene-Classification). Notebook-ul și acest README sunt fișierele sursă ale versiunii curente. Datasetul și credențialele nu sunt publicate. Istoricul commiturilor documentează modificările succesive ale proiectului.
