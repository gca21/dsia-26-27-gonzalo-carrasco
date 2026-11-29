# Uso de inteligencia artificial

Este documento distingue la IA integrada en el pipeline de la IA utilizada como ayuda durante el desarrollo. La ejecución registrada en `output/run.log` y `output/predictions.csv` aporta evidencia de llamadas reales al proveedor Groq.

## 1. IA integrada en el pipeline

| Aspecto | Estado |
|---|---|
| Borde de cliente | `ModelClient`, con implementaciones `MockClient`, `HFClient` y `GroqClient` en [`satellites/ai/client.py`](satellites/ai/client.py) |
| Proveedores disponibles | Hugging Face Inference Providers (`HFClient`) o API directa de Groq (`GroqClient`) |
| Tarea | Chat completion |
| Modelo Groq por defecto | `openai/gpt-oss-120b` |
| Estado por defecto | `AI_PROVIDER=mock`; no activa proveedores ni requiere claves |
| Uso | Redactar una explicación breve de predicciones locales y, si el usuario la solicita, de una predicción bajo demanda |
| Evidencia de uso real | Ejecución del 12-11-2026: tres solicitudes `POST` a Groq con respuesta HTTP 200. Se guardaron tres explicaciones en `output/predictions.csv` |

### Papel y límites

El clasificador `RandomForestClassifier` de scikit-learn determina siempre el tipo de objeto y sus probabilidades. El modelo generativo solo redacta una explicación para las predicciones más seguras (tres por defecto); no reemplaza ni modifica la clasificación.

El prompt de [`satellites/ai/explain.py`](satellites/ai/explain.py) solicita dos o tres frases y prohíbe inventar datos o cambiar la predicción. Incluye la clase predicha, las probabilidades y, cuando existen, periodo, inclinación, apogeo, perigeo, clase orbital, año de lanzamiento, país, tamaño radar y fecha de reentrada. No incluye el nombre del satélite ni su identificador NORAD. Las explicaciones se guardan en `predictions.csv`.

En el dashboard, la predicción interactiva se realiza con el modelo local; la explicación está desactivada por defecto y solo se solicita al marcar la opción correspondiente. Con `AI_PROVIDER=mock` no hay llamada externa. Si se configura `AI_PROVIDER=groq` o `AI_PROVIDER=hf`, los campos orbitales seleccionados para el prompt se envían al proveedor configurado. Si la explicación falla, la interfaz conserva la clasificación y muestra un mensaje genérico; el detalle técnico se queda en los logs del servidor.

### Configuración

Las variables se leen del entorno o de `.env` (plantilla en [`.env.example`](.env.example)):

```dotenv
AI_PROVIDER=groq
GROQ_API_KEY=<clave emitida por Groq>
GROQ_MODEL=openai/gpt-oss-120b
```

Usa `AI_PROVIDER=groq` con `GROQ_API_KEY` para llamar directamente a Groq. Si la clave ya estaba guardada como `HF_TOKEN`, mueve su valor a `GROQ_API_KEY` localmente; no compartas ni publiques la clave. Para usar Hugging Face en su lugar, configura `AI_PROVIDER=hf`, `HF_TOKEN` y `HF_MODEL`. `HF_INFERENCE_PROVIDER` solo aplica al cliente HF. `mock` es el valor predeterminado: no usa la red y devuelve una respuesta fija.

Si la llamada falla o devuelve texto vacío, el pipeline registra un warning y omite la explicación. Si falta una clave requerida para el proveedor seleccionado, el CLI informa el error de configuración y termina con código `2`.

### Pruebas, acceso y coste

- Las pruebas de integración del pipeline usan `MockClient`; las pruebas de ambos clientes simulan HTTP y las pruebas de la API sustituyen el modelo y cliente por dobles. Por tanto, las pruebas no envían datos a Groq ni a Hugging Face.
- La ejecución real del 12-11-2026 queda reflejada en `output/run.log`: se enviaron tres solicitudes a `https://api.groq.com/openai/v1/chat/completions`, todas con respuesta HTTP 200. `output/predictions.csv` contiene las tres explicaciones generadas, y `output/metrics.json` informa `explained: 3`. Esa ejecución histórica se hizo a través del cliente disponible entonces; `GroqClient` permite ahora llamar directamente a la misma API.
- `.env.example` mantiene `AI_PROVIDER=mock` y las claves vacías para que la configuración por defecto y las pruebas no hagan llamadas de red. La ejecución real se hizo con una configuración local que no se versiona. El coste y las condiciones de uso dependen de la cuenta y el plan de Groq.

### Datos y privacidad

En la ejecución real se enviaron al proveedor el prompt con la clase predicha, sus probabilidades y los campos orbitales seleccionados descritos arriba. En una predicción interactiva, dichos campos proceden del formulario y solo se envían si el usuario marca la casilla de explicación y el proveedor configurado es real. No se incluyen nombre ni identificador NORAD. No son datos personales conocidos por este proyecto. El token se usa para autenticar la solicitud y no forma parte del prompt. El catálogo está sujeto a los términos de Space-Track.

## 2. IA como asistente de desarrollo

Se ha usado inteligencia artificial generativa como apoyo en tareas de diseño y depuración de código, así como en la redacción de documentación, recayendo siempre la implementación final y el entendimiento de la misma en el alumno.

Para el Proyecto III, se utilizó GitHub Copilot como asistente de IA generativa para diseñar e implementar la interfaz de monitorización, la predicción bajo demanda, sus pruebas y documentación. La interfaz se verificó contra los artefactos reales del pipeline y la suite automatizada del proyecto.
