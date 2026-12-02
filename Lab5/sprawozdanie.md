# Sprawozdanie — Laboratorium 5: Rozpoznawanie odręcznie zapisanych cyfr

**Link do repozytorium:** https://github.com/Trerox/MIO  
**Aplikacja, model i poziom rozumowania:** Antigravity · Gemini 4 Neon · High  
**Zapisy sesji:** [sesje/sesja-1.jsonl](sesje/sesja-1.jsonl)  
**Kod i artefakty projektu:** [project/](project/) ([project/README.md](project/README.md))

---

## 1. Wybrane podejście, decyzje i uzasadnienie

Celem było zbudowanie działającego lokalnie na CPU prototypu rozpoznającego odręcznie zapisane cyfry `0`–`9` z pojedynczych, wyciętych obrazów PNG **8 × 8 pikseli** (8-bitowa skala szarości, ciemne tło ~0, jasny znak ~255).

### Ostateczne rozwiązanie
Wybrany klasyfikator to pojedynczy potok `sklearn.pipeline.Pipeline` ([project/src/models.py](project/src/models.py)) zapisany w [project/runs/final/model.joblib](project/runs/final/model.joblib):
1. **Walidacja wejścia (`src/data.py`):** wczytanie pliku PNG z kontrolą rozmiaru `8 × 8` i trybu `L` (1 kanał) do wektora 64 wartości `float64`.
2. **Skalowanie (`PixelIntensityScaler`):** liniowe dzielenie pikseli przez `255.0` do przedziału `[0, 1]`.
3. **Klasyfikator:** `SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)`, uczony **wyłącznie na `data/train.csv`** (600 obrazów, 359 wektorów nośnych).

### Porównanie z rozważanymi alternatywami (wyłącznie `train` + `validation`)
Przed dotknięciem `test.csv` porównano **3 różne rodziny modeli** (15 konfiguracji łącznie, z 5-krotną stratyfikowaną walidacją krzyżową na `train.csv` i oceną na `validation.csv`; pełne wyniki w [project/runs/model_selection/candidate_comparison.csv](project/runs/model_selection/candidate_comparison.csv) i [candidate_results.json](project/runs/model_selection/candidate_results.json)):

| Kandydat | Rodzina | Skalowanie | 5-fold CV (`train`) | Train Acc | Val Acc (`validation`) | Błędy na val (/200) | Val Macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|
| **`svm_rbf_intensity_C10.0`** | **SVM (RBF)** | `/ 255.0` | `0.9683 ± 0.0238` | `1.0000` | **`0.9750`** | **5** | **`0.9753`** |
| `knn_intensity_k3_dist` | k-NN | `/ 255.0` | `0.9700 ± 0.0100` | `1.0000` | `0.9650` | 7 | `0.9652` |
| `svm_rbf_standard_C3.0` | SVM (RBF) | `StandardScaler` | `0.9550 ± 0.0163` | `0.9983` | `0.9650` | 7 | `0.9655` |
| `svm_rbf_intensity_C1.0` | SVM (RBF) | `/ 255.0` | `0.9700 ± 0.0245` | `0.9883` | `0.9600` | 8 | `0.9602` |
| `knn_intensity_k5_dist` | k-NN | `/ 255.0` | `0.9700 ± 0.0135` | `1.0000` | `0.9600` | 8 | `0.9606` |
| `logreg_intensity_C10.0` | LogisticRegression | `/ 255.0` | `0.9350 ± 0.0244` | `1.0000` | `0.9550` | 9 | `0.9552` |
| `logreg_intensity_C1.0` | LogisticRegression | `/ 255.0` | `0.9417 ± 0.0247` | `0.9767` | `0.9450` | 11 | `0.9454` |
| `knn_standard_k5_dist` | k-NN | `StandardScaler` | `0.9450 ± 0.0113` | `1.0000` | `0.9250` | 15 | `0.9247` |

**Co przemówiło za `SVC (RBF, C=10.0) + PixelIntensityScaler` względem alternatyw:**
- **Względem liniowej regresji logistycznej (`LogisticRegression`):** regresja logistyczna jest prostym punktem odniesienia, ale osiąga zauważalnie niższe wyniki zarówno w 5-fold CV (`93.5%–94.2%`), jak i na `validation.csv` (`94.5%–95.5%`, 9–11 błędów wobec 5 błędów SVM). Granice między kształtami cyfr w 64-wymiarowej przestrzeni pikseli są nieliniowe, co jądro RBF modeluje znacznie skuteczniej.
- **Względem `k-NN` (`k=3, weights="distance"`):** `k-NN` osiągnął bardzo zbliżoną walidację krzyżową (`97.0%`), ale miał więcej pomyłek na `validation.csv` (7 vs 5). Ponadto SVM uczy uogólnione granice maksymalnego marginesu oparte na wektorach nośnych (359 wektorów) zamiast przechowywać i przeszukiwać surowo cały zbiór treningowy.
- **Skalowanie `/ 255.0` zamiast `StandardScaler`:** wszystkie 64 cechy to piksele wyrażone w tej samej fizycznej skali jasności. Jednolite dzielenie przez `255.0` poprawiło wyniki w każdej rodzinie modeli (najmocniej w `k-NN k=5`: spadek błędów z 15 do 8), ponieważ nie wzmacnia sporadycznych zakłóceń na pikselach brzegowych.
- **Trening końcowy wyłącznie na `train.csv` (600 obrazów):** zachowano ścisły rozdział ról podziałów (`train` = uczenie, `validation` = dobór, `test` = ocena końcowa), dzięki czemu zapisany model jest w pełni spójny z raportowaną oceną walidacyjną.

---

## 2. Organizacja współpracy z agentem

Pracę podzielono na 5 etapów z wyraźną bramką decyzyjną po etapie walidacji (przed implementacją końcowego przebiegu i jednorazowym dotknięciem `test.csv`):
1. Rozpoznanie zadania, danych i ustalenie struktury projektu (`Lab5/project/`).
2. Audyt integralności danych i porównanie 3 rodzin modeli wyłącznie na `train` + `validation`.
3. Świadome zatwierdzenie modelu docelowego i zbioru uczącego przed zamrożeniem rozwiązania.
4. Implementacja CLI (`train.py`, `predict.py`, `evaluate.py`, `check_run.py`) oraz testów `pytest` przed użyciem `test.csv`.
5. Jednorazowa końcowa ocena na `test.csv`, analiza pomyłek i dokumentacja.

### Przykład zlecenia przekazanego agentowi i uzasadnienie zakresu
Na początku pracy przekazano zlecenie:
> *„W katalogu Lab5 znajduje się zadanie do rozwiązania. Zapoznaj się z zadaniem oraz z projektem, wytłumacz co jest do zrobienia i zaproponuj działania.”*

**Uzasadnienie zakresu:** zamiast od razu zlecać wygenerowanie gotowego kodu i uruchomienie oceny na `test.csv`, pierwsze zlecenie ograniczono do analizy wymagań, sprawdzenia środowiska i zaplanowania etapów. Pozwoliło to najpierw zweryfikować ważny szczegół z `data/README.md` (wspólni autorzy w `train` i `validation`, osobni autorzy w `test`), ustalić spójną z poprzednimi laboratoriami strukturę katalogu oraz świadomie dobrać liczbę kandydatów (3 rodziny zamiast nadmiernego przeszukiwania pod mały zbiór walidacyjny).

### Moment, w którym wynik sprawdzenia wpłynął na dalsze działanie
1. **Audyt wariancji pikseli w `train.csv`:** w Etapie 1 sprawdzenie rozkładu cech ujawniło 4 piksele narożne/brzegowe (`0, 31, 39, 56`) o **zerowej wariancji** oraz 7 kolejnych pikseli krawędziowych o bardzo niskiej wariancji (`std < 5`). Ten wynik bezpośrednio wpłynął na decyzję, aby obok standardowego `StandardScaler` przetestować liniowe skalowanie `PixelIntensityScaler (/ 255.0)`. Eksperyment w Etapie 2 potwierdził tę hipotezę we wszystkich 3 rodzinach modeli (np. w `k-NN k=5` liczba błędów walidacyjnych spadła z 15 do 8, a w `SVC C=1.0` CV5 wzrosło z 95.0% do 97.0%), co przesądziło o wyborze `/ 255.0` w modelu docelowym.
2. **Ostrzeżenie z uruchomienia eksperymentu (`scikit-learn 1.9.0`):** pierwsze uruchomienie `compare_candidates.py` wygenerowało `FutureWarning` informujące o deprecacji `SVC(probability=True)`. Po sprawdzeniu usunięto ten parametr (klasyfikator nie używa wewnętrznej kalibracji Platta przy predykcji, działa szybciej, deterministycznie i bez ostrzeżeń, a do diagnostyki pewności użyto bezpośrednio `decision_function`).

---

## 3. Wyniki oceny i omówienie pomyłek

Końcową ocenę na `data/test.csv` wykonano jednorazowo po zamrożeniu modelu i przejściu testów. Spójność wszystkich artefaktów i hashy SHA-256 zweryfikowano skryptem [project/check_run.py](project/check_run.py) (wynik zapisany w [project/runs/final/audit_report.json](project/runs/final/audit_report.json): `"ok": true`, 0 błędów) oraz pakietem 8 testów automatycznych (`python -m pytest -v`: `8 passed`).

### Zestawienie metryk
| Zbiór | Plik metryk | Liczba obrazów | Poprawne | Pomyłki | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| `validation.csv` | [validation_metrics.json](project/runs/final/validation_metrics.json) | 200 | 195 | 5 | `0.9750` | `0.9753` |
| **`test.csv`** | **[test_metrics.json](project/runs/final/test_metrics.json)** | **200** | **198** | **2** | **`0.9900`** | **`0.9900`** |

Przewidywania dla wszystkich 200 obrazów testowych zapisano w [project/runs/final/test_predictions.csv](project/runs/final/test_predictions.csv), macierz pomyłek w [test_confusion_matrix.csv](project/runs/final/test_confusion_matrix.csv) i [test_confusion_matrix.png](project/runs/final/test_confusion_matrix.png), a wizualizację i opis błędów w [test_misclassified_grid.png](project/runs/final/test_misclassified_grid.png) oraz [test_error_analysis.txt](project/runs/final/test_error_analysis.txt).

### Najczęściej mylone cyfry
- Na zbiorze **`test.csv`** **8 z 10 klas** (`0, 1, 4, 5, 6, 8` oraz recall dla `2` i `9`) osiągnięto bez ani jednego błędu. Wystąpiły wyłącznie **2 pojedyncze pomyłki** (po 1 przypadku, brak dominującej pary na samym teście):
  - `3 → 2` (1 błąd),
  - `7 → 9` (1 błąd).
- Rozpatrując szerzej pomyłki na **`validation.csv`** ([validation_error_analysis.txt](project/runs/final/validation_error_analysis.txt): `1 → 9`, `2 → 9`, `5 → 9`, `2 → 6`, `4 → 6`) razem z `test.csv`, widać wyraźny wzorzec: **najczęstszą błędną predykcją modelu jest cyfra `9`** (4 z 7 wszystkich pomyłek łącznie na obu zbiorach), a drugą jest `6` (2 z 7). Dzieje się tak, gdy w niskiej rozdzielczości 8 × 8 górna część innej cyfry tworzy półzamkniętą pętlę przypominającą główkę dziewiątki albo dolna część przypomina brzuszek szóstki.

### Omówienie błędnie rozpoznanych obrazów testowych
1. **`digit-4c5c0534e4b8`** (`images/digit-4c5c0534e4b8.png`, `true = 3`, `pred = 2`, `runner_up = 9`, `decision_margin = 0.9837`):
   - Na powiększeniu w [test_misclassified_grid.png](project/runs/final/test_misclassified_grid.png) widać szeroko rozciągniętą, płaską poziomą podstawę u dołu oraz wyraźną przerwę po lewej stronie w połowie wysokości. W rastrze 8 × 8 środkowe załamanie trójki zlewa się w ukośną kreskę prowadzącą do płaskiej podstawy — obraz jest wizualnie bardzo zbliżony do cyfry `2` i niejednoznaczny również dla człowieka.
2. **`digit-09e2a05d6bd2`** (`images/digit-09e2a05d6bd2.png`, `true = 7`, `pred = 9`, `runner_up = 7`, `decision_margin = 1.034`):
   - Autor zapisał siódemkę z wyjątkowo długim pionowym „haczykiem” po lewej stronie górnej belki. Przy rozdzielczości 8 × 8 ten lewy pionowy fragment wraz z górną belką i prawym trzonem niemal domyka górną pętlę charakterystyczną dla cyfry `9`. Warto zauważyć, że prawdziwa etykieta `7` zajęła u modelu 2. miejsce (`runner_up = 7`).

*(Dodatkowo na `validation.csv` — [validation_misclassified_grid.png](project/runs/final/validation_misclassified_grid.png) — podobny mechanizm widać w `digit-8f06f1bfc4f7` (`true = 5`, `pred = 9`, `runner_up = 5`), gdzie otwarty górny łuk piątki przy 8 × 8 niemal domyka się w kształt dziewiątki.)*

---

## 4. Ocena przyjęcia prototypu, ograniczenia i dalsza praca

### Czy rozwiązanie można przyjąć jako prototyp?
**Tak — rozwiązanie można przyjąć jako lokalny prototyp w ściśle ustalonym zakresie zadania** (klasyfikacja pojedynczych, wyciętych i znormalizowanych obrazów cyfr PNG 8 × 8 px w skali szarości, uruchamiana z terminala na CPU bez zewnętrznych usług).

Podstawy decyzji:
- Wysoka skuteczność na nieoglądanych wcześniej obrazach nowych autorów pisma: **198/200 (99.00%)** na `test.csv` (spójna z `97.50%` na `validation.csv` i `96.83%` w 5-fold CV na `train.csv`).
- Pełna odtwarzalność i czystość metodyczna: niezmodyfikowane dane zweryfikowane przez `manifest.json`, brak wycieku `validation`/`test` do treningu, inferencja działająca na pojedynczym PNG bez etykiet i bez ponownego uczenia, zaliczony audyt `check_run.py` oraz 8/8 testów `pytest`.
- Obie pomyłki testowe są w pełni wytłumaczalne wizualną niejednoznacznością znaków w rozdzielczości 8 × 8 px, a nie błędem implementacji.

### Istotne ograniczenia
1. **Wąski kontrakt wejścia:** model zakłada wycięty, wycentrowany znak 8 × 8 px w skali szarości (jasny znak na ciemnym tle). Nie obsługuje całych formularzy, segmentacji pól, zdjęć z telefonu, innego rozmiaru obrazu ani odwróconych kolorów (czarny długopis na białej kartce wymagałby osobnego etapu przygotowania i inwersji).
2. **Brak niezmienniczości geometrycznej:** klasyfikator `SVC` na 64 surowych pikselach jest wrażliwy na przesunięcia, pochylenie i skalę znaku.
3. **Brak opcji „nie wiem” / odrzucenia:** model zawsze przypisze obraz do jednej z 10 klas `0`–`9` (nawet pusty lub zabrudzony wycinek formularza).
4. **Wielkość i charakter próby testowej:** 200 obrazów (po 20 na cyfrę) z historycznego zbioru UCI (1998) oznacza zauważalną niepewność statystyczną (dla 198/200 95% przedział ufności wynosi ok. 96.4%–99.9%) oraz nie potwierdza bezpośrednio skuteczności na współczesnych formularzach z innego skanera.
5. **Wspólni autorzy w `train` i `validation`:** zgodnie z `data/README.md` podział `train`/`validation` nie rozdzielał autorów, więc różnice rzędu 1–2 błędów na walidacji nie były podstawą do agresywnego strojenia hiperparametrów.

### Niewykonane sprawdzenia i ewentualna pozostała praca przed wdrożeniem
- **Walidacja na rzeczywistych wycinkach z formularzy zespołu** (po zbudowaniu potoku wycinania, skalowania do 8 × 8 i inwersji jasności).
- **Testy odporności (stress tests):** wpływ przesunięć o 1 piksel, szumu skanera, rozmycia i zmian kontrastu na spadek skuteczności.
- **Próg odrzucania niepewnych przypadków:** wykorzystanie skalibrowanych prawdopodobieństw lub progu na `decision_margin`, aby niejednoznaczne znaki (takie jak `digit-4c5c0534e4b8` czy `digit-09e2a05d6bd2`) kierować do ręcznej weryfikacji człowieka.
- **Rozszerzenie danych i modelu:** w przypadku wdrożenia produkcyjnego na większej liczbie formularzy — zebranie własnych etykietowanych wycinków i sprawdzenie modelu z augmentacją drobnych przesunięć (np. małej sieci konwolucyjnej) lub wyższej rozdzielczości (np. 28 × 28 px).
