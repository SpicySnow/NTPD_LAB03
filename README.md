# Laboratorium 03 - API do serwowania modelu ML

## 1. Cel cwiczenia
Celem cwiczenia bylo przygotowanie prostego API do serwowania modelu ML, dodanie endpointu predykcji, walidacja danych wejsciowych oraz przetestowanie endpointow za pomoca `curl`.

W rozwiazaniu wykorzystano:
- Python
- uv
- FastAPI
- Uvicorn
- scikit-learn
- model **LogisticRegression**
- sztucznie przygotowane dane z dwiema cechami

---

## 2. Przygotowanie srodowiska

Projekt ma wlasny plik `pyproject.toml`, dlatego po sklonowaniu repozytorium mozna uruchomic go osobno:

```bash
git clone <adres_repozytorium> NTPD_LAB03
cd NTPD_LAB03
uv sync
```

---

## 3. Uruchomienie aplikacji

Aplikacje mozna uruchomic lokalnie za pomoca Uvicorn:

```bash
uv run uvicorn app:app --reload
```

Po uruchomieniu API jest dostepne pod adresem:

```text
http://127.0.0.1:8000
```

FastAPI udostepnia automatyczna dokumentacje:

```text
http://127.0.0.1:8000/docs
```

Uruchomienie w trybie bardziej zblizonym do produkcyjnego:

```bash
uv run uvicorn app:app --host 0.0.0.0 --port 8000 --workers 2
```

---

## 4. Model ML

W aplikacji wykorzystano model **LogisticRegression** z biblioteki scikit-learn.

Dane treningowe:
- sa sztucznie przygotowane w kodzie,
- maja 2 cechy: `feature_1` i `feature_2`,
- opisuja dwie klasy: `low_value` oraz `high_value`.

Model jest trenowany podczas startu aplikacji. W endpointcie `/info` mozna sprawdzic podstawowe informacje o modelu.

---

## 5. Endpointy API

### 5.1. Endpoint glowny `/`

Endpoint zwraca podstawowa wiadomosc oraz linki do pozostalych endpointow.

Test:

```bash
curl http://127.0.0.1:8000/
```

Odpowiedz:

```json
{
  "message": "API do serwowania modelu ML jest uruchomione.",
  "docs": "/docs",
  "health": "/health",
  "predict": "/predict"
}
```

### 5.2. Endpoint `/health`

Endpoint informuje, czy serwer dziala poprawnie.

Test:

```bash
curl http://127.0.0.1:8000/health
```

Odpowiedz:

```json
{
  "status": "ok"
}
```

### 5.3. Endpoint `/info`

Endpoint zwraca informacje o modelu.

Test:

```bash
curl http://127.0.0.1:8000/info
```

Odpowiedz:

```json
{
  "model_type": "LogisticRegression",
  "feature_count": 2,
  "features": [
    "feature_1",
    "feature_2"
  ],
  "classes": {
    "0": "low_value",
    "1": "high_value"
  },
  "training_samples": 12,
  "test_accuracy": 1.0
}
```

### 5.4. Endpoint `/predict`

Endpoint przyjmuje dane w formacie JSON i zwraca predykcje modelu.

Test dla danych z wysokimi wartosciami:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"feature_1": 4.0, "feature_2": 3.8}'
```

Odpowiedz:

```json
{
  "prediction": 1,
  "prediction_label": "high_value",
  "probabilities": {
    "low_value": 0.0871,
    "high_value": 0.9129
  }
}
```

Test dla danych z niskimi wartosciami:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"feature_1": 1.2, "feature_2": 1.1}'
```

Odpowiedz:

```json
{
  "prediction": 0,
  "prediction_label": "low_value",
  "probabilities": {
    "low_value": 0.9395,
    "high_value": 0.0605
  }
}
```

---

## 6. Walidacja danych

Do walidacji danych wykorzystano modele Pydantic. Endpoint `/predict` wymaga dwoch wartosci:
- `feature_1`
- `feature_2`

Jesli brakuje jednej z cech, API zwraca blad w formacie JSON.

Test:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"feature_1": 4.0}'
```

Odpowiedz:

```json
{
  "error": "invalid_input",
  "details": [
    {
      "field": "feature_2",
      "message": "Field required"
    }
  ]
}
```

---

## 7. Wnioski

- FastAPI pozwala szybko przygotowac API zwracajace dane w formacie JSON.
- Pydantic automatycznie sprawdza poprawnosc danych wejsciowych.
- Endpoint `/predict` moze serwowac predykcje modelu scikit-learn.
- Testowanie przez `curl` pozwala latwo sprawdzic dzialanie endpointow bez dodatkowych narzedzi.
- Uvicorn umozliwia uruchomienie aplikacji lokalnie oraz w trybie bardziej zblizonym do produkcyjnego.
