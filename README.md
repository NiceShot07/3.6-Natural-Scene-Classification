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

## Conținutul notebook-ului

- configurarea bibliotecilor și înregistrarea mediului;
- descărcarea Intel Image Classification cu KaggleHub;
- inventarierea imaginilor și verificarea decodării;
- distribuția claselor, dimensiuni și exemple din antrenare;
- detectarea duplicatelor exacte, suprapunerilor train/test și etichetelor contradictorii;
- exportul rezultatelor într-o arhivă ZIP.

Aceasta este prima etapă executabilă. Notebook-ul nu conține încă antrenarea modelelor sau rezultate obținute pe datasetul Intel. Comparația CNN/Transfer Learning, t-SNE și aplicația Streamlit definesc scopul proiectului complet.

## Surse

- [Intel Image Classification — Puneet Bansal](https://www.kaggle.com/datasets/puneet6060/intel-image-classification), datasetul recomandat la 3.6.
- [Intel Image Classification using CNNs and different Optimizers — Shanmuka Sadhu](https://medium.com/@shanmuka.sadhu/intel-image-classification-using-cnns-and-different-optimizers-8ba8b1ca514e), punctul de pornire pentru etapa CNN.
- Costin Bădică, *30 Practical Deep Learning Projects*, 12 noiembrie 2026, secțiunile 1 și 3.6.

## GitHub

Repository: [NiceShot07/3.6-Natural-Scene-Classification](https://github.com/NiceShot07/3.6-Natural-Scene-Classification). Notebook-ul și acest README sunt fișierele sursă ale versiunii curente. Datasetul și credențialele nu sunt publicate. Istoricul commiturilor documentează modificările succesive ale proiectului.
