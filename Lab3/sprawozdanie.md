# Sprawozdanie — Laboratorium 3: Od planu do działającej implementacji

**Aplikacja, model i poziom rozumowania:** Antigravity · Gemini 4 Neon · High  
**Link do repozytorium:** https://github.com/Trerox/MIO  
**Katalog pracy w repozytorium:** `Lab3/` (projekt: `Lab3/project/`)

---

## 1. Delegacja

Poniżej znajduje się główne zlecenie przekazane agentowi przed rozpoczęciem implementacji:

> **Główne zlecenie — implementacja prototypu klasyfikatora spamu (Lab 3)**
>
> **Cel i rezultat:**
> Zaimplementuj w katalogu `Lab3/project/` działający lokalnie, odtwarzalny prototyp klasyfikatora spamu zgodny z planem z Laboratorium 2 (`sprawozdanie_lab2.md`) oraz referencyjnymi definicjami 6 cech z `lab2-github-project/data/README.md`. Prototyp działa wyłącznie offline (bez łączenia ze skrzynką i bez usuwania wiadomości) i realizuje pełny przebieg: ekstrakcja 6 cech liczbowych z surowego tekstu → dopasowanie `StandardScaler` + trening `LogisticRegression(C=0.01, L2)` na `train.csv` → zapis modelu z elementami reprezentacji tekstu → ponowne wczytanie zapisanego modelu i predykcja na `validation.csv` bez dostępu do kolumny `label` → ewaluacja z wyliczeniem macierzy pomyłek (`TP`, `TN`, `FP`, `FN`, `errors`), `Precision` i `Recall` → audyt spójności i braku wycieku danych (`check_run.py`).
>
> **Kontekst i ograniczenia:**
> - Punktem wyjścia są oryginalne, 3-kolumnowe pliki danych (`message_id`, `text`, `label`) z `Lab3/lab-2-project/project/data/` (`train.csv` — 180 wierszy, `validation.csv` — 60 wierszy, `manifest.json`, `README.md`). Skopiuj je bez jakichkolwiek modyfikacji do `Lab3/project/data/`; oryginalny folder `Lab3/lab-2-project/` pozostaw nienaruszony.
> - Zaimplementuj 6 cech zgodnie z definicjami z Labu 2: `free_rate`, `money_rate`, `remove_rate` (liczba wystąpień pełnego słowa ASCII bez rozróżniania wielkości liter / liczba słów ASCII `[A-Za-z]+`, `0.0` gdy brak słów), `exclamation_rate`, `dollar_rate` (liczba `!` lub `$` / `len(text)`, `0.0` gdy pusty tekst), `capital_run_mean` (średnia długość ciągów wielkich liter `[A-Z]+`, `0.0` gdy brak).
> - Model to `sklearn.pipeline.Pipeline` łączący ekstraktor 6 cech, `StandardScaler` i `LogisticRegression(C=0.01, solver="lbfgs", max_iter=2000, random_state=2026)`, zapisany jako jeden plik `model.joblib` (próg decyzyjny `p_spam >= 0.5`).
> - Środowisko: lokalny Python 3.12 (`scikit-learn`, `pandas`, `numpy`, `joblib`, `pytest`). Dodaj `requirements.txt` oraz `.gitattributes` chroniące `*.csv` przed zmianą końców linii na Windows.
>
> **Podział pracy na 3 etapy (zależności i rezultaty):**
> 1. **Część 1 — Reprezentacja tekstu i trening:** skopiowanie niemodyfikowanych danych do `Lab3/project/data/`, moduł ekstrakcji 6 cech (`src/features.py`), wspólne narzędzia walidacji danych/artefaktów (`src/components.py`), skrypt `train.py`. Rezultat: działający trening generujący w `runs/baseline/` pliki `model.joblib`, `config.json`, `metadata.json` (z SHA-256) i kopię źródeł `source/`.
> 2. **Część 2 — Predykcja z zapisanego modelu i ewaluacja (zależy od Części 1):** skrypty `predict.py` i `evaluate.py`. Rezultat: wczytanie `model.joblib` bez powtarzania uczenia, wygenerowanie `predictions.csv`, `prediction-metadata.json`, `metrics.json` (zawierającego `n`, `tp`, `tn`, `fp`, `fn`, `errors`, `precision`, `recall`) oraz `evaluation-metadata.json`.
> 3. **Część 3 — Audyt, testy zachowania i dokumentacja (zależy od Części 1 i 2):** skrypt `check_run.py`, testy w `tests/` (`pytest`), aktualne `README.md` (zależności, dokładne komendy uruchomienia od zera, opis wyników), `requirements.txt` i `.gitattributes`. Rezultat: przejście wszystkich testów oraz pełny przebieg end-to-end zakończony statusem `PASS` z `check_run.py`.
>
> **Źródła feedbacku i oczekiwane wyniki:**
> - *Testy jednostkowe i zachowania (`pytest -v`):*
>   - poprawność wyliczania 6 cech na przykładach kontrolowanych (w tym pusty tekst, brak wielkich liter, rozróżnianie pełnego słowa `free` od `freedom`) oraz zgodność numeryczna z referencyjnymi kolumnami z Labu 2 (oczekiwany błąd `< 1e-12`),
>   - brak wpływu kolumn `label` i `message_id` na wejście modelu oraz łączenie predykcji z etykietami wyłącznie po `message_id`,
>   - **test ponownego użycia modelu:** zapisany `model.joblib` wczytany w osobnym uruchomieniu potrafi przewidywać dla surowych wiadomości tekstowych bez ponownego wywoływania `fit` i daje identyczne prawdopodobieństwa `p_spam`,
>   - weryfikacja metryk (`TP`, `TN`, `FP`, `FN`, `Precision`, `Recall`) na znanym małym przykładzie oraz odrzucenie zmodyfikowanych danych CSV (niezgodny SHA-256).
> - *Audyt przebiegu (`python check_run.py --run runs/baseline`):* status `PASS` potwierdzający zgodność sum SHA-256 danych, źródeł i modelu, rozłączność `message_id` między `train` i `validation`, odtworzenie prawdopodobieństw `p_spam` z zapisanego modelu oraz zgodność wszystkich metryk w `metrics.json`.
> - *Uruchomienie zgodnie z `README.md`:* czysta reprodukcja całego potoku (`train.py` → `predict.py` → `evaluate.py` → `check_run.py`) bez błędów i bez ostrzeżeń o braku zbieżności.
>
> **Zakres samodzielności agenta:**
> - **Poprawiasz samodzielnie:** błędy składniowe, ścieżek, importów, ostrzeżenia biblioteczne (np. deprecacje w `scikit-learn 1.9`), nieprzechodzące testy jednostkowe oraz błędy formatowania JSON/CSV — o ile nie zmieniają założeń planu z Labu 2.
> - **Konsultujesz z użytkownikiem przed zmianą:** jakąkolwiek zmianę hiperparametrów (`C=0.01`, próg `0.5`), zmianę zestawu 6 cech lub ich definicji, zmianę podziału danych albo odstępstwo od struktury artefaktów z planu.
>
> **Lokalizacja plików, podsumowanie i kryterium zakończenia:**
> - Cały kod, testy, dane i wyniki (`runs/baseline/`) zapisujesz w `Lab3/project/`.
> - Na bieżąco aktualizujesz `Lab3/sprawozdanie.md` o faktyczny postęp, zaobserwowany wynik feedbacku i końcowe rezultaty.
> - Zlecenie jest zakończone, gdy: (1) cały przebieg wykona się od zera zgodnie z `Lab3/project/README.md`, (2) w `Lab3/project/runs/baseline/` zapisane są `model.joblib`, `predictions.csv`, `metrics.json` i metadane, (3) `pytest -v` przechodzi w 100%, (4) `check_run.py` zwraca `PASS`, (5) potwierdzono predykcję z ponownie wczytanego modelu bez uczenia. Po każdym etapie przedstaw krótkie podsumowanie wyników sprawdzeń.

*(Korekty delegacji w trakcie prac: brak — uzupełnimy, jeśli pojawią się w trakcie realizacji).*

---

## 2. Uzasadnienie organizacji pracy

### Dlaczego podział na 3 etapy?
Zamiast realizować cały projekt w jednym niepodzielnym kroku, pracę podzielono na 3 etapy o jasno rozdzielonych odpowiedzialnościach i artefaktach:
1. **Część 1 (ekstrakcja cech i trening)** zamyka najwrażliwszy metodologicznie etap — konwersję surowego tekstu na 6 cech oraz dopasowanie skalera i modelu wyłącznie na `train.csv`. Pozwala od razu zweryfikować poprawność definicji cech i brak wycieku danych, zanim powstaną kolejne skrypty.
2. **Część 2 (predykcja i ewaluacja)** wymusza rzeczywiste rozdzielenie treningu od wnioskowania: `predict.py` ładuje wyłącznie zapisany wcześniej plik `model.joblib` i nie przekazuje etykiet do modelu, a `evaluate.py` liczy `Precision`, `Recall` i macierz pomyłek dopiero po złączeniu po `message_id`.
3. **Część 3 (audyt, testy zachowania i README)** spina wszystkie komponenty w jeden odtwarzalny proces, sprawdzając ich współdziałanie end-to-end.

Taki podział jest na tyle drobny, że każdy błąd można szybko zlokalizować i naprawić na właściwym etapie, a jednocześnie na tyle zwarty, by nie tworzyć sztucznego narzutu organizacyjnego.

### Dlaczego wybrano takie źródła feedbacku?
- **Testy zachowania w `pytest`** weryfikują nie tylko poprawność składniową, ale kluczowe wymagania merytoryczne: matematyczną poprawność ekstrakcji 6 cech (w tym przypadki brzegowe i zgodność z referencją z Labu 2), ignorowanie `label`/`message_id`, poprawność wyliczania `Precision`/`Recall` oraz możliwość ponownego wczytania `model.joblib` i wykonania predykcji bez powtarzania uczenia.
- **Skrypt audytowy `check_run.py`** stanowi niezależną kontrolę integralności całego uruchomienia (sumy kontrolne SHA-256 oryginalnych danych i źródeł, rozłączność zbiorów `train` i `validation`, ponowne przeliczenie prawdopodobieństw z zapisanego modelu i zgodność `metrics.json`).
- **Odtworzenie pełnego przebiegu według `README.md`** sprawdza warunek zaliczenia z punktu widzenia osoby trzeciej uruchamiającej prototyp od zera.

---

## 3. Jeden moment wykorzystania feedbacku

Kluczowym momentem wykorzystania feedbacku było uruchomienie sprawdzeń kończących **Część 2** (`pytest -v`, `predict.py`, `evaluate.py`), które jednocześnie weryfikowały:
1. poprawność implementacji 6 cech na surowych plikach 3-kolumnowych względem referencji z Labu 2,
2. zachowanie rozwiązania po ponownym wczytaniu zapisanego pliku `model.joblib` w osobnym procesie Pythona bez ponownego uczenia,
3. wartości końcowych metryk na odłożonym zbiorze `validation.csv`.

**Konkretny wynik sprawdzenia:**
```text
tests/test_part1_features_and_train.py::test_extract_features_matches_lab2_reference_if_present PASSED [ 30%]
...
tests/test_part2_predict_and_evaluate.py::test_cold_reload_prediction_in_separate_process_without_refitting PASSED [100%]
============================= 10 passed in 5.78s ==============================
Saved 60 predictions to runs\baseline. No model fitting or quality evaluation performed.
{
  "n": 60,
  "tp": 6,
  "tn": 40,
  "fp": 0,
  "fn": 14,
  "errors": 14,
  "precision": 1.0,
  "recall": 0.3
}
```

**Jakie dalsze działanie z tego wynikało:**
- Test `test_extract_features_matches_lab2_reference_if_present` potwierdził, że ekstraktor `SpamFeatureExtractor` wylicza z surowego `text` dokładnie te same 6 cech co referencyjny zbiór z Labu 2 (błąd `< 1e-12`).
- Test `test_cold_reload_prediction_in_separate_process_without_refitting` wykazał, że plik `model.joblib` wczytany w świeżym procesie Pythona nie zmienia swojej sumy SHA-256 i poprawnie przewiduje zarówno dla `validation.csv`, jak i dla zupełnie nowych tekstów bez kolumny `label`.
- Wyliczone metryki (`TP=6, TN=40, FP=0, FN=14`, `Precision=1.0`, `Recall=0.3`) dokładnie odtworzyły wynik próby pilotażowej z Labu 2 i zachowały priorytet `FP = 0`.
- **Decyzja:** ponieważ wszystkie założenia planu zostały potwierdzone bez odchyleń, nie było potrzeby korygowania definicji cech ani parametrów modelu — agent przeszedł bezpośrednio do **Części 3** (napisania skryptu audytowego `check_run.py`, testów negatywnych wykrywających wyciek danych i modyfikację artefaktów oraz odtworzenia całego potoku według `README.md`, zakończonego `14/14` testów `PASSED` i statusem `PASS`).

---

## 4. Rezultat i ograniczenia

### Linki do projektu, README i wyników
- **Katalog projektu:** [project/](project/)
- **Dokumentacja uruchomienia i zależności:** [project/README.md](project/README.md) oraz [project/requirements.txt](project/requirements.txt)
- **Zapisany model z elementami reprezentacji tekstu (`Pipeline`):** [project/runs/baseline/model.joblib](project/runs/baseline/model.joblib) (+ [config.json](project/runs/baseline/config.json), [metadata.json](project/runs/baseline/metadata.json))
- **Przewidywania na zbiorze walidacyjnym (`validation.csv`):** [project/runs/baseline/predictions.csv](project/runs/baseline/predictions.csv) (+ [prediction-metadata.json](project/runs/baseline/prediction-metadata.json))
- **Wyliczone miary oceny:** [project/runs/baseline/metrics.json](project/runs/baseline/metrics.json) (+ [evaluation-metadata.json](project/runs/baseline/evaluation-metadata.json))
- **Skrypty i testy:** [src/features.py](project/src/features.py), [src/components.py](project/src/components.py), [train.py](project/train.py), [predict.py](project/predict.py), [evaluate.py](project/evaluate.py), [check_run.py](project/check_run.py), [tests/](project/tests/)
- **Zapis sesji:** [sesje/sesja-1.jsonl](sesje/sesja-1.jsonl)

### Podsumowanie wyników (`runs/baseline`)
- Zbiór walidacyjny (`validation.csv`): `n = 60` (`40 ham`, `20 spam`).
- Macierz pomyłek: `TP = 6`, `TN = 40`, `FP = 0`, `FN = 14`, `errors = 14`.
- Miary z planu: **`Precision = 1.00` (100%)**, **`Recall = 0.30` (30%)**.
- Weryfikacja ponownego użycia modelu bez uczenia (`predict_raw_texts` na dwóch nowych wiadomościach tekstowych): `p_spam = 0.2089` (`ham`) dla neutralnego maila oraz `p_spam = 1.0000` (`spam`) dla wiadomości ze słowami kluczowymi, wykrzyknikami, `$` i wielkimi literami.
- Audyt `python check_run.py --run runs/baseline`: **`PASS`** (oraz ponowne pełne odtworzenie od zera zgodnie z `README.md` również zakończone `PASS`; `pytest -v`: `14 passed`).

### Najważniejsze odstępstwa i doprecyzowania względem planu z Labu 2
1. **Ekstrakcja 6 cech wpięta w `Pipeline`:** W oryginalnych danych startowych do Labu 3 pliki CSV zawierały tylko 3 kolumny (`message_id`, `text`, `label`). Zaimplementowano bezstanowy transformer `SpamFeatureExtractor` (zgodnie z definicjami cech z Labu 2) i wpięto go na początek `Pipeline` zapisywanego w `model.joblib`, dzięki czemu jeden plik modelu wystarcza do predykcji z surowego tekstu bez zewnętrznego etapu przygotowania cech.
2. **Rozszerzenie `metrics.json` o `precision` i `recall`:** Zgodnie z sekcją 4 planu z Labu 2 (a w przeciwieństwie do bazowego `evaluate.py` z Labu 2) `metrics.json` zapisuje oprócz liczebności macierzy pomyłek także jawne wartości `precision` i `recall`.
3. **Ochrona końców linii CSV w Git (`.gitattributes`):** Podczas weryfikacji sum SHA-256 po klonowaniu z GitHuba na Windowsie ustawienie `core.autocrlf=true` zamieniało `LF` na `CRLF` w plikach CSV. Dodano plik `project/.gitattributes` (`*.csv -text`), aby nie naruszać sum kontrolnych z `manifest.json`.

### Ograniczenia — czego nie ukończono lub nie sprawdzono
- **Nie sprawdzono skuteczności na współczesnej poczcie ani na zewnętrznym zbiorze testowym** — prototyp został oceniony wyłącznie na historycznym, 60-elementowym podzbiorze `validation.csv` z Apache SpamAssassin (2003).
- **Nie dostrajano hiperparametrów ani reprezentacji tekstu** — zgodnie z planem pozostano przy 6 prostych cechach, `C = 0.01` i progu `0.5`, co utrzymuje `FP = 0`, ale wiąże się z wysokim odsetkiem przeoczeń spamu (`FN = 14`, `Recall = 30%`).
- **Brak integracji ze skrzynką pocztową i brak testów obciążeniowych / bezpieczeństwa parsowania nietypowych załączników MIME** — prototyp działa wyłącznie lokalnie na zdekodowanym tekście (`text`).
- **Nie sprawdzono uruchomienia na innych systemach operacyjnych (Linux/macOS) ani na innych wersjach Pythona niż 3.12.10** (weryfikacja odbyła się lokalnie na Windows 11, Python 3.12.10, `scikit-learn 1.9.0`).
