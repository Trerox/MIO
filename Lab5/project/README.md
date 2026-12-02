# Prototyp rozpoznawania odręcznie zapisanych cyfr — Laboratorium 5

Lokalny, działający offline (CPU) prototyp klasyfikujący pojedyncze, wycięte z formularzy obrazy odręcznie zapisanych cyfr (`0`–`9`) w formacie PNG **8 × 8 pikseli** (8-bitowa skala szarości, ciemne tło, jasny znak).

## Architektura rozwiązania

- **Dane wejściowe (`data/`):** oryginalne, niemodyfikowane pliki z podzbioru *UCI Optical Recognition of Handwritten Digits* (1000 obrazów PNG w `data/images/`):
  - `data/train.csv` — 600 obrazów (po 60 na cyfrę), używanych wyłącznie do uczenia modelu,
  - `data/validation.csv` — 200 obrazów (po 20 na cyfrę), używanych do porównania kandydatów i wyboru ustawień,
  - `data/test.csv` — 200 obrazów (po 20 na cyfrę, inni autorzy pisma z `optdigits.tes`), użytych jednorazowo do końcowej oceny,
  - `data/manifest.json` — źródła oraz sumy kontrolne SHA-256 wszystkich CSV i 1000 PNG.
- **Wczytywanie i walidacja obrazów (`src/data.py`):** sprawdza format PNG (`8 × 8`, tryb `L` — 1 kanał szarości) i zamienia obraz na wektor 64 wartości `float64` w zakresie `[0, 255]`. Przy inferencji kolumna `label` nie jest w ogóle odczytywana.
- **Potok klasyfikacji (`src/models.py`, `train.py`):** jeden obiekt `sklearn.pipeline.Pipeline` zapisywany w `model.joblib`:
  1. `PixelIntensityScaler(max_value=255.0)` — liniowe przeskalowanie jasności pikseli do `[0, 1]` (zachowuje wspólną skalę fizyczną pikseli i nie wzmacnia szumu na pikselach brzegowych o minimalnej wariancji),
  2. `SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)`.

## Przygotowanie środowiska

Rozwiązanie zostało zweryfikowane na **Python 3.12.10** (Windows, CPU). Polecenia uruchamiaj z katalogu `Lab5/project/`:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jeśli zależności z `requirements.txt` (`scikit-learn`, `numpy`, `pillow`, `joblib`, `matplotlib`, `pytest`) są już dostępne w globalnym środowisku Pythona, możesz używać bezpośrednio `python`.

## Odtworzenie całego przebiegu

```powershell
# 1. Audyt integralności danych (sumy SHA-256 z data/manifest.json, podziały, format PNG)
python audit_data.py --data-dir data --out-json runs/data_audit.json

# 2. Porównanie 3 rodzin modeli (LogisticRegression, SVC RBF, k-NN) wyłącznie na train + validation
python compare_candidates.py --data-dir data --out-dir runs/model_selection

# 3. Uczenie wybranego modelu wyłącznie na train.csv i zapis artefaktów (model.joblib + metadane)
python train.py --train-csv data/train.csv --data-dir data --out-dir runs/final

# 4. Predykcja i ocena na zbiorze walidacyjnym (odtworzenie wyniku z etapu wyboru modelu)
python predict.py --model runs/final/model.joblib --input-csv data/validation.csv --data-dir data --out-csv runs/final/validation_predictions.csv
python evaluate.py --predictions-csv runs/final/validation_predictions.csv --labels-csv data/validation.csv --data-dir data --out-dir runs/final --split-name validation

# 5. Końcowa predykcja i ocena na zbiorze testowym (200 obrazów, bez użycia etykiet podczas predykcji)
python predict.py --model runs/final/model.joblib --input-csv data/test.csv --data-dir data --out-csv runs/final/test_predictions.csv
python evaluate.py --predictions-csv runs/final/test_predictions.csv --labels-csv data/test.csv --data-dir data --out-dir runs/final --split-name test

# 6. Audyt spójności hashy SHA-256, braku wycieku danych i zgodności predykcji pojedynczych obrazów
python check_run.py --run-dir runs/final --data-dir data
```

## Rozpoznawanie pojedynczego obrazu PNG bez ponownego uczenia

Zapisany plik `runs/final/model.joblib` zawiera zarówno skaler, jak i dopasowany klasyfikator. Aby rozpoznać pojedynczy obraz 8 × 8 px bez etykiety i bez uczenia:

```powershell
# Wynik tekstowy
python predict.py --model runs/final/model.joblib --image data/images/digit-003b4933c847.png

# Wynik w formacie JSON (z przewidywaną cyfrą, drugą klasą i marginesem decyzyjnym)
python predict.py --model runs/final/model.joblib --image data/images/digit-003b4933c847.png --json
```

## Testy automatyczne

```powershell
python -m pytest -v
```

Testy (`tests/test_data.py`, `tests/test_pipeline.py`, `tests/test_audit.py`) weryfikują:
- zgodność 1000 obrazów PNG i 3 plików CSV z `data/manifest.json`,
- walidację rozmiaru (`8 × 8`) i trybu (`L`) obrazów wejściowych,
- brak dostępu do kolumny `label` przy inferencji,
- działanie zapisanego modelu na pojedynczym pliku PNG (w tym syntetycznym obrazie spoza zbioru),
- poprawność wyliczania metryk i artefaktów ewaluacji,
- przejście audytu `check_run.py` oraz wykrywanie modyfikacji pliku predykcji.

## Zapisane artefakty

| Ścieżka | Zawartość |
|---|---|
| `runs/data_audit.json` | Raport weryfikacji `data/manifest.json` (SHA-256 CSV/PNG, balans klas, zakres pikseli). |
| `runs/model_selection/candidate_comparison.csv` | Porównanie 15 konfiguracji z 3 rodzin modeli na `train.csv` (5-fold CV) i `validation.csv`. |
| `runs/model_selection/candidate_results.json` | Szczegółowe wyniki i metadane etapu wyboru modelu (`test_used: false`). |
| `runs/final/model.joblib` | Zapisany potok (`PixelIntensityScaler` + `SVC(RBF, C=10.0)`) gotowy do inferencji. |
| `runs/final/config.json` | Zamrożona konfiguracja modelu i ziarno losowości. |
| `runs/final/train_metadata.json` | Metadane treningu, wersje środowiska i hashe SHA-256 (`validation_used_for_fit: false`, `test_used_for_fit: false`). |
| `runs/final/test_predictions.csv` | Przewidywania dla wszystkich 200 obrazów z `test.csv` (`image_id`, `image_path`, `predicted_label`, `runner_up_label`, `decision_margin`). |
| `runs/final/test_predictions_metadata.json` | Metadane etapu predykcji z sumami SHA-256 (`labels_read: false`). |
| `runs/final/test_metrics.json` | Metryki końcowe na `test.csv` (poprawne, pomyłki, accuracy, macro-F1, metryki per klasa, macierz pomyłek, lista błędów). |
| `runs/final/test_confusion_matrix.csv` / `.png` | Macierz pomyłek 10 × 10 (tabela CSV i wykres PNG). |
| `runs/final/test_misclassified_grid.png` | Powiększony podgląd wszystkich błędnie rozpoznanych obrazów testowych. |
| `runs/final/test_error_analysis.txt` | Zestawienie pomyłek z podglądem ASCII 8 × 8 i marginesami decyzyjnymi. |
| `runs/final/audit_report.json` | Wynik audytu końcowego `check_run.py`. |
