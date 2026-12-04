# Orbit Watch — Clasificación y monitorización de objetos espaciales

Aplicación end-to-end para validar el catálogo SATCAT de Space-Track, entrenar un clasificador scikit-learn y predecir el tipo de objetos cuyo catálogo no lo especifica. El backend expone una API y el dashboard Flask/Jinja la consume por HTTP. Un cliente de IA opcional puede redactar una explicación en español mediante Groq o Hugging Face; nunca decide la clase. El modo `mock` permite ejecutar las pruebas y el pipeline sin llamadas externas.

La demo se puede ejecutar localmente con dos servicios, empaquetar con Docker Compose o desplegar en Render mediante el Blueprint de la raíz del repositorio.

## Dominio, datos y motivación

El dominio es la clasificación de objetos espaciales en `PAYLOAD`, `ROCKET BODY` o `DEBRIS`. El modelo se entrena con objetos de tipo conocido y se aplica a los registros `UNKNOWN`, `TBA` u otros tipos fuera de esas tres clases. La motivación es automatizar una primera clasificación de los registros incompletos del catálogo y facilitar su revisión con explicaciones legibles.

- **Origen:** catálogo SATCAT de [Space-Track](https://www.space-track.org/basicspacedata/query/class/satcat/CURRENT/Y/orderby/NORAD_CAT_ID%20asc/format/csv). La descarga del catálogo actual requiere cuenta y credenciales de Space-Track.
- **Muestra incluida:** [`data/satellites/muestra_satellites.csv`](data/satellites/muestra_satellites.csv), una muestra pequeña para explorar el formato. El entrenamiento requiere al menos 10.000 filas válidas.
- **Licencia y condiciones:** El acceso y el uso se rigen por los [términos de Space-Track](https://www.space-track.org/).

## Instalación y configuración

Se requiere Python 3.12 o posterior y Docker Compose opcionalmente.

```bash
cd proyecto
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

El pipeline descarga los datos por defecto. Para ello, rellena en `.env` las credenciales `SPACETRACK_USER` y `SPACETRACK_PASS`. La IA usa `AI_PROVIDER=mock` por defecto y no necesita token. Para una clave emitida por Groq, configura `AI_PROVIDER=groq`, `GROQ_API_KEY` y `GROQ_MODEL=openai/gpt-oss-120b`; ese cliente llama directamente a la API de Groq. Usa `AI_PROVIDER=hf` y `HF_TOKEN` solo si quieres autenticarte mediante Hugging Face Inference Providers. No pongas una clave Groq en `HF_TOKEN`. Consulta [AI_USAGE.md](AI_USAGE.md) para más detalles. Las pruebas usan clientes simulados y no realizan llamadas reales.

## Ejecutar el pipeline

Desde este directorio:

```bash
python -m satellites.cli \
  --input data/satellites/satellites.csv \
  --output-dir output/run
```

La ejecución descarga el SATCAT actual, carga y valida las filas, comprueba el umbral de calidad, entrena y evalúa el clasificador, y predice los registros no clasificados. El modelo explica hasta tres predicciones con mayor probabilidad usando el cliente configurado. Para procesar un CSV ya descargado, añade `--no-download`. La ruta de entrada debe existir y contener datos suficientes para entrenar.

El comando `satellites.cli` ejecuta el pipeline completo y vuelve a entrenar el modelo. Para inferir con un modelo existente sin entrenar, utiliza `predict`:

```bash
python -m satellites.cli predict \
  --model-dir output/run \
  --input data/satellites/objetos_a_clasificar.csv \
  --output output/predicciones_nuevas.csv
```

El CSV de entrada debe incluir `LAUNCH`, `DECAY`, `PERIOD`, `INCLINATION`, `APOGEE`, `PERIGEE`, `COUNTRY`, `SITE`, `ORBIT_CLASS` y `RCS_SIZE`. La salida conserva las columnas de entrada y añade `PREDICTED_TYPE` y `PROBABILITY`. También se puede invocar directamente como `python -m satellites.predict` con los mismos argumentos.

Opciones disponibles:

- `--max-error-rate`: proporción máxima de filas inválidas (por defecto `0.1`).
- `--min-f1`: F1 mínimo para superar el control del modelo (por defecto `0.5`).
- `--explain-top`: máximo de predicciones a explicar (por defecto `3`, `0` desactiva las explicaciones).
- `--no-download`: utiliza el CSV local en vez de descargarlo.

El directorio de salida contiene `clean_satellites.csv`, `invalid_satellites.csv`, `model.joblib`, `metadata.json`, `predictions.csv`, `metrics.json` y `run.log`. Los modelos (`*.joblib`) no se versionan por su tamaño; se regeneran ejecutando el pipeline completo con una fuente de datos válida y los gates configurados. `output/metrics.json` sí se versiona para conservar evidencia de la última ejecución.

## Modelo scikit-learn

`SatellitesTrainer` entrena un `RandomForestClassifier` de 100 árboles con ponderación balanceada. Se descartan del entrenamiento las clases distintas de `PAYLOAD`, `ROCKET BODY` y `DEBRIS`. Las variables incluyen datos orbitales, fecha y lugar de lanzamiento, clase orbital y tamaño radar. El preprocesamiento (imputación, escalado y codificación one-hot) está integrado en el `Pipeline` de scikit-learn para guardar y reutilizar el mismo proceso en inferencia.

La evaluación utiliza una partición agrupada y estratificada por evento de lanzamiento (`LAUNCH` + `SITE`) para reducir la fuga de información entre fragmentos de un mismo evento. Se informan accuracy, F1, métricas por clase, matriz de confusión y una línea base `DummyClassifier`. El pipeline detiene la ejecución si no se supera el umbral de F1.

Como referencia, la ejecución registrada en `output/metrics.json` el 02-12-2026 procesó 71.478 filas, validó 69.369 (tasa de error del 2,95 %) y obtuvo accuracy `0.9074` y F1 `0.8624`, frente a `0.2210` de F1 para la línea base. Predijo 524 objetos y generó tres explicaciones. Estas métricas dependen de la versión y del contenido del catálogo y no son una garantía para ejecuciones futuras.

## Proveedores de IA y explicación

El borde de IA está definido en [`satellites/ai/client.py`](satellites/ai/client.py): `MockClient`, `HFClient` y `GroqClient` comparten el contrato `complete(prompt) -> str`. `GroqClient` usa la API compatible con OpenAI de Groq y la variable `GROQ_API_KEY`; `HFClient` usa `huggingface_hub.InferenceClient` y las credenciales de Hugging Face. El cliente HF reintenta errores transitorios (timeouts, errores de red y HTTP 429/5xx) con backoff exponencial, hasta tres reintentos; los errores no transitorios se devuelven inmediatamente. Para activar Groq en local, configura en `.env`:

```dotenv
AI_PROVIDER=groq
GROQ_API_KEY=<tu clave de Groq>
GROQ_MODEL=openai/gpt-oss-120b
```

Si tu clave Groq estaba guardada como `HF_TOKEN`, mueve su valor localmente a `GROQ_API_KEY` y no lo compartas. `AI_PROVIDER=mock` sigue siendo el valor inicial y no activa servicios externos. El prompt de [`satellites/ai/explain.py`](satellites/ai/explain.py) solicita una explicación breve a partir de los datos orbitales y las probabilidades del clasificador.

La IA generativa no decide la clase ni modifica la predicción, esa decisión pertenece al modelo local de scikit-learn. Las explicaciones son informativas y no se validan automáticamente. En la ejecución del 12-11-2026, [`output/run.log`](output/run.log) registra tres respuestas HTTP 200 del endpoint de chat de Groq y [`output/predictions.csv`](output/predictions.csv) conserva las tres explicaciones. Las pruebas sustituyen el cliente de red por dobles o usan `MockClient`, no necesitan un token ni hacen llamadas a proveedores.

## Pruebas y automatización

```bash
python -m pytest -q
python -m pytest -q -m integration
python -m pytest --cov=satellites --cov-report=term-missing
```

La suite incluye pruebas unitarias de carga, validación, construcción de características, entrenamiento, carga e inferencia del modelo, cliente de IA y CLI, además de pruebas de integración del pipeline con datos y clientes controlados.

En local, las pruebas de integración del pipeline usan `mock` y las pruebas de los clientes HF y Groq simulan sus respuestas; no se necesita red ni credenciales de IA.

## Dashboard web y API

El backend HTTP se limita al transporte y delega los casos de uso en `DashboardService`; los artefactos se leen mediante `FileArtifactRepository`. El dashboard usa Flask y plantillas Jinja, con estilos y comportamiento separados en assets. Su servidor actúa como adaptador HTTP del navegador al backend y no sirve datos estáticos de ejemplo: consulta salud, métricas, predicciones, logs, opciones y predicciones interactivas.

La interfaz ofrece resumen operacional, exploración por nombre/NORAD ID, clase predicha, tipo de catálogo, confianza mínima y disponibilidad de explicación, y exportación CSV de resultados filtrados. Las seis columnas de la tabla son ordenables alternando descendente/ascendente. También permite predicción bajo demanda. País y lugar de lanzamiento se obtienen del vocabulario aprendido; el backend vuelve a validarlos. El cliente tiene timeout, errores de usuario comprensibles y evita mostrar detalles técnicos de errores 5xx. El dashboard consulta la API al abrirse, reintenta cada 30 segundos si no está disponible y pasa a actualizarse cada cinco minutos cuando se recupera; no permite lanzar ejecuciones del pipeline.

```bash
# Terminal 1: generar/actualizar el modelo y los artefactos
python -m satellites.cli --input data/satellites/satellites.csv --output-dir output --no-download

# Terminal 2: API
python -m satellites.web --output-dir output

# Terminal 3: dashboard Flask
python -m satellites.dashboard.server --port 8501
```

Abre el dashboard en <http://127.0.0.1:8501>. El backend escucha en <http://127.0.0.1:8000>; `GET /` describe sus rutas y `GET /api/health` informa de la salud. Para cambiar el URL del backend configura `SATELLITES_API_URL`. El navegador habla con el dashboard Flask, que consulta la API real sin requerir CORS ni exponer sus detalles internos.

La API ofrece `GET /api/health`, `/api/metrics`, `/api/options`, `/api/predictions`, `/api/logs` y `POST /api/predict`. El endpoint de predicción valida el esquema de entrada, fechas, datos orbitales y vocabulario categórico; deriva año y clase orbital, carga el modelo una vez y no reentrena por consulta. Los fallos de IA se registran en el servidor; la clasificación se devuelve aunque no haya explicación.

Para ejecutar API y dashboard bajo un único puerto (como en Render), usa:

```bash
python -m satellites.presentation.combined_server --host 0.0.0.0 --data-dir /tmp/orbit-watch-data
```

En este modo el API interno solo escucha en `localhost`; el dashboard consume ese backend real y publica también sus rutas `/api/*` en el mismo origen.

## Despliegue en Render

El archivo [`../render.yaml`](../render.yaml) define **un único Web Service gratuito** en Frankfurt. API y dashboard se inician desde el mismo proceso: la API escucha solo en una interfaz local y el servidor web publica el dashboard en `/` y el API en `/api/*`, ambos bajo una misma URL. El dashboard sigue consumiendo el backend real por HTTP; no usa datos simulados. `AI_PROVIDER=groq` queda configurado para las explicaciones, con el secreto fuera del repositorio.

El servicio abre el puerto público inmediatamente y ejecuta el pipeline inicial en segundo plano si no encuentra artefactos válidos; mientras está activo, vuelve a ejecutarlo cada día a las **03:00 UTC**. Se reutiliza `satellites.cli`; cada ejecución escribe en un directorio versionado de `/tmp/orbit-watch-data/runs`, publica el resultado solo si las métricas indican `status: ok` y los gates pasan, y cambia `current` de forma atómica. Si falla una ejecución, la versión anterior sigue disponible durante la vida de esa instancia. Tras publicar una nueva versión se invalida la caché del modelo.

El plan gratuito tiene 0,1 CPU y 512 MB de RAM, no admite discos persistentes y detiene el servicio tras 15 minutos sin tráfico. Al detenerse, se pierden los artefactos locales. Por eso el workflow [`wake-render-pipeline.yml`](../.github/workflows/wake-render-pipeline.yml) solicita `/api/health` diariamente a las 03:05 UTC para despertarlo; si la instancia estaba detenida, el arranque vuelve a ejecutar el pipeline. GitHub puede retrasar las tareas programadas y Render puede reiniciar el servicio, así que esta es una automatización **best effort**, no una garantía de ejecución ni de disponibilidad continua. El entrenamiento de 100 árboles con el catálogo completo puede ser lento o superar los recursos gratuitos.


### Ejecutar con Docker Compose

Primero genera los artefactos localmente en `proyecto/output/` como en el primer comando de arriba. Después, desde `proyecto/`:

```bash
docker compose up --build
```

La UI queda en <http://127.0.0.1:8501> y la API en <http://127.0.0.1:8000>. Compose monta los artefactos en solo lectura y expone ambos servicios solo en localhost. Para usar otro directorio de artefactos, configura `ORBIT_OUTPUT_DIR`. Las claves de IA se pasan al proceso API con variables de entorno; no se copian al frontend ni a la imagen.

Ejemplo de predicción sin explicación externa:

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"LAUNCH":"2020-05-01","APOGEE":550,"PERIGEE":540,"PERIOD":95,"INCLINATION":53,"COUNTRY":"US","SITE":"AFETR","RCS_SIZE":"SMALL"}'
```

## Arquitectura y estructura

```text
proyecto/
├── satellites/
│   ├── application/        # Casos de uso, puertos y orquestación del dashboard
│   │   └── pipeline.py     # Orquestación de ingesta, gates y entrenamiento
│   ├── dashboard/          # Flask/Jinja, cliente API y puerto de dashboard
│   │   ├── templates/      # Interfaz web
│   │   └── assets/         # CSS y JavaScript del navegador
│   ├── infrastructure/     # Artefactos versionados y scheduler
│   ├── presentation/       # Servidores API y combinado API + dashboard
│   ├── ai/                 # Clientes mock/HF/Groq y explicación
│   ├── pipeline.py         # Compatibilidad con la ruta de importación anterior
│   ├── train.py            # Entrenamiento y evaluación sklearn
│   ├── predict.py          # Inferencia con el modelo guardado
│   ├── validator.py        # Validación de datos de dominio
│   └── web.py              # Entry point compatible para arrancar la API
├── tests/satellites/       # Unit, integración y prueba frontend→API real
├── data/satellites/        # Muestra y datos locales
├── output/                 # Artefactos locales de ejecución
├── Dockerfile              # Imagen de servicios
├── docker-compose.yml      # API + Flask dashboard
├── pyproject.toml          # Paquete, dependencias y configuración de tests
└── AI_USAGE.md             # Registro de uso de IA
```

**Dirección de dependencias:** el dashboard recibe un puerto HTTP, y Flask adapta las interacciones del navegador a ese cliente; la API traduce HTTP a casos de uso. El pipeline de aplicación recibe fábricas para repositorio, validador y predictor, además de interfaces para entrenamiento y explicación. La CLI y los servidores componen las implementaciones concretas. CLI, API y dashboard son puntos de entrada separados.

**SOLID aplicado:** responsabilidades separadas (orquestación, validación, entrenamiento, inferencia, persistencia, transporte y UI); extensibilidad mediante protocolos e inyección de dependencias; sustitución de repositorios, validadores, predictores y clientes con dobles en pruebas; e interfaces pequeñas. Las capas de aplicación no dependen de Flask ni del servidor HTTP.

**CI:** GitHub Actions ejecuta la suite con cobertura en cada push y pull request hacia `main`, `feature/proyecto-ii` y `proyecto-iii`. El workflow instala el proyecto desde `pyproject.toml` y exige al menos un 60 % de cobertura.

## Uso de IA

El uso de IA en el producto y como asistente de desarrollo, las comprobaciones realizadas y las limitaciones conocidas se documentan en [AI_USAGE.md](AI_USAGE.md).
